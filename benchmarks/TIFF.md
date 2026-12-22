# TIFF and BigTIFF adapter measurements

See [one directory publication per series](tiff/SERIES.md) for the direct
writer with host-owned cleanup, and [uncompressed StackProcessing copies](tiff/RAW_COPY.md) for per-file
costs of strip writes, TIFF finalization and publishing the completed file.
See [the updated portable and libdeflate comparison](tiff/DEFLATE.md)
for the current page-local encoder, memory costs and backend selection.
The following results describe the original fork revision.

Apple M1, macOS arm64, one application thread, release builds, 21 December
2026. [Versions and source revisions](../tiff/README.md). These are direct
binding tests. No production qim3d or StackProcessing route was switched.
One host, shared filesystem cache, no forced sync or cache purge. Treat
close timings and small differences as machine and run dependent.

The [Deflate investigation and fork handover](../docs/GEOTIFF_RUST_DEFLATE.md)
isolates codec cost and tests selectable levels. The original matrix
below uses default compression. It predates the explicit level option.

## Results

512 × 512 UInt16 pages, eight 64-row strips, BigTIFF, X-fastest ramp
`(linearIndex + 17*z) mod 65536`. A seven-plane group exercises the
one-page or four-page final tail. Resident runs use depth planes. All
numbers below are median milliseconds including open and finish. The
first call and one warm-up precede three measured traversals. Each
Python backend and each .NET configuration ran in a separate process.

| Depth | Group | Compression | Adapter | Read | Write | Copy | Threshold chain | Peak RSS MiB |
| ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 64 | 7 | None | Python native | 3.20 | 17.57 | 21.20 | 11.68 | 110.6 |
| 64 | 7 | None | tifffile | 5.49 | 27.84 | 28.32 | 21.38 | 111.4 |
| 64 | 7 | None | .NET native | 3.00 | 9.87 | 12.24 | 11.44 | 55.6 |
| 64 | 64 | None | Python native | 6.16 | 19.24 | 16.59 | 14.55 | 136.7 |
| 64 | 64 | None | tifffile | 8.15 | 10.75 | 18.33 | 15.77 | 136.1 |
| 64 | 64 | None | .NET native | 5.80 | 12.90 | 21.92 | 14.54 | 98.3 |
| 256 | 7 | None | Python native | 13.99 | 83.46 | 47.96 | 44.77 | 110.3 |
| 256 | 7 | None | tifffile | 20.05 | 40.25 | 83.22 | 66.81 | 110.6 |
| 256 | 7 | None | .NET native | 10.76 | 38.06 | 47.76 | 39.72 | 56.3 |
| 256 | 256 | None | Python native | 24.59 | 40.58 | 61.45 | 59.42 | 233.0 |
| 256 | 256 | None | tifffile | 30.57 | 43.93 | 72.54 | 63.98 | 233.1 |
| 256 | 256 | None | .NET native | 23.25 | 36.83 | 63.06 | 52.72 | 244.0 |
| 64 | 7 | Deflate | Python native | 109.57 | 411.77 | 529.22 | 120.04 | 110.5 |
| 64 | 7 | Deflate | tifffile | 78.59 | 207.83 | 286.48 | 103.57 | 111.2 |
| 64 | 7 | Deflate | .NET native | 112.22 | 442.73 | 577.18 | 134.55 | 57.0 |
| 64 | 64 | Deflate | Python native | 109.71 | 411.65 | 524.68 | 119.80 | 137.0 |
| 64 | 64 | Deflate | tifffile | 78.69 | 207.12 | 383.26 | 106.89 | 137.5 |
| 64 | 64 | Deflate | .NET native | 114.30 | 412.79 | 527.75 | 123.20 | 99.8 |

Write-only cycles a prefilled group. Copy writes every read page. The
chain reads, thresholds and writes byte masks. Both Python paths use
the same Rust threshold `> 32767`, .NET uses the equivalent `>= 32768`.
No timed input generation or explicit pixel copies in the adapters.
Outputs and read traversals are checked in full outside timing. Python
uses tifffile for independent output verification. The managed driver
checks every sample against the formula. Its Deflate input comes from
the Rust encoder while Python reads a common tifffile input. Encoders
use their own default levels. The comparison covers real defaults, not
matched compressed bytes. TIFF page reads from tifffile use one worker.
Python opens one TiffFile and obtains its directory count. Some parsing
can be deferred into its page calls.

### Time breakdown

Selected Python native cases at group seven, milliseconds. Stage medians
are independent. MiB/s counts logical input bytes once, including for
copy and threshold. Read opening includes inspecting the first IFD.

| Case | First | Warm-up | Open | Body | Close | Total | MiB/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 raw read | 7.30 | 3.60 | 0.29 | 2.90 | 0.04 | 3.20 | 10016 |
| 64 raw write | 25.30 | 22.52 | 0.10 | 16.24 | 1.18 | 17.57 | 1821 |
| 64 raw copy | 27.05 | 18.90 | 0.38 | 19.57 | 1.18 | 21.20 | 1510 |
| 64 raw chain | 18.23 | 12.20 | 0.35 | 10.04 | 1.25 | 11.68 | 2741 |
| 256 raw read | 16.22 | 12.65 | 0.91 | 12.99 | 0.09 | 13.99 | 9149 |
| 256 raw write | 36.96 | 61.54 | 0.13 | 80.25 | 2.96 | 83.46 | 1534 |
| 64 Deflate read | 110.69 | 110.59 | 0.28 | 109.25 | 0.05 | 109.57 | 292 |
| 64 Deflate write | 416.52 | 411.85 | 0.12 | 409.55 | 2.43 | 411.77 | 78 |

The [unbuffered trial](results/m1-tiff-unbuffered.jsonl) spent 24.71 ms
finalizing 256 raw pages in the seven-plane write case. A 4 KiB
BufWriter coalesces small metadata writes while larger strips bypass it.
Close fell to 2.96 ms. Standalone write speed varied significantly. In
particular, the 256-page Python write was slower than the entire copy in
this run. Recheck on target storage before selecting a default. Deflate
consistently lagged tifffile with imagecodecs. No compressed speedup claim.

### Real stack and existing evidence

Two [separate runs](results/m1-tiff-stack.jsonl) read all 1,024 files in
StackProcessing's `Float32_1024x1024x1024` benchmark. The seven-plane
group occupies 28 MiB for a 4 GiB payload. Each file was opened, decoded
and closed. Each sample was also checked bitwise against tifffile on
separate traversals. Paths were sorted outside timing. Native ran first.
The latest native first, second and median times were 3.326, 3.270 and
3.171 s (1,292 MiB/s), versus 2.900, 3.068 and 3.143 s for tifffile.
Peak process RSS was 131.75 MiB including Python and verification. The
first trial's initial native traversal took 8.536 s. Storage and cache
effects dominate here. This scale was tested for streaming reads only.

StackProcessing's working `benchmarks/TiffPathBench/READ_INTO.md`
reports the same fork at 2.91 and 11.22 ms for 64 and 256 pages versus
10.16 and 53.82 ms with BitMiracle. It reports 2.918 s for its large
Float32 stack, 2.876 s reversed. Those timings include discovery, chunk
pooling, scheduling and teardown. The synthetic multipage input also
differs. These numbers provide context only. No cross-driver speedup
is inferred.

## Memory

A 512² UInt16 plane occupies 524,288 bytes. Seven input planes and
seven output masks use 5.25 MiB. At 256 resident planes they use 192 MiB.
Peak RSS includes the runtime, buffer pages touched, validation and
some filesystem effects. Fixed groups kept RSS nearly flat as depth
quadrupled. There is still linear file metadata growth.

[Native allocator probe](results/m1-tiff-heap.csv), additional bytes
above each call's baseline, excluding preallocated source and destination.
System allocator instrumented in a standalone serial executable. Counts
include small metadata requests. Default realloc instrumentation counts
a new allocation and a free.

| Pages | Reader retained at open | Writer retained by page calls | Peak added during finish | Peak added during raw read |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1,229 | 1,088 | 1,556 | 82 |
| 64 | 43,799 | 26,624 | 64,430 | 82 |
| 256 | 173,975 | 106,496 | 256,046 | 82 |

A direct raw read made six requests totaling 164 bytes with zero retained.
A Deflate read made 56 requests totaling 2,167,450 bytes, peak 271,198
bytes and zero retained. The first Deflate write peaked at 512,128
additional bytes, 34 requests totaling 4,089,408 bytes. Codec memory
can dwarf a 64 KiB strip. Tiles allocate an extra page and were excluded
from timings. Python traced peak for a warmed page read was 848–944
bytes for this adapter, excluding the native allocator. All warmed .NET
processing loops measured zero managed bytes on the calling thread.
The scope excludes handle creation, metadata strings and finalization.

## Reproduction

Follow [source setup](../tiff/README.md) and [numerical setup](../docs/API.md#build-from-source).
Set both native library variables. From the repository root on macOS run

```sh
python -B benchmarks/tiff/measure.py
python -B benchmarks/tiff/measure.py --stack ../stackProcessing/tmp/benchmarks/input/Float32_1024x1024x1024
cargo run --release --locked --manifest-path tiff/Cargo.toml --example heap
dotnet build benchmarks/tiff/net/TiffBench.csproj -c Release --artifacts-path build/tiff-net
dir=build/tiff-net/bin/TiffBench/release
cp "$CHUNKPROCESSING_LIB" "$CHUNKPROCESSING_TIFF_LIB" "$dir/"
for depth in 64 256; do
  for group in 7 "$depth"; do
    python -B benchmarks/tiff/net/run.py "$dir/TiffBench.dll" "$depth" "$group" 1
  done
done
for group in 7 64; do
  python -B benchmarks/tiff/net/run.py "$dir/TiffBench.dll" 64 "$group" 8
done
```

The stack command is optional and requires the existing benchmark input.
RSS helpers use Unix resource counters. [Python measurements](results/m1-tiff-python.jsonl)
and [.NET samples](results/m1-tiff-net.jsonl) retain first-call, warm-up,
phase timings and process peaks. No timing is part of ordinary CI.
