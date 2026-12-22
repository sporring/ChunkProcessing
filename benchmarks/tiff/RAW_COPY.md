# Uncompressed TIFF copies in StackProcessing

The [follow-up series benchmark](SERIES.md) uses the new production
direct-exclusive API and an F# directory owner. This earlier experiment
measured the original file-staged writer and temporary controls.

On this Apple M1, most of the extra time came from installing **one
completed file per slice**. For 64 UInt16 pages of 512 × 512 pixels,
the production copy took 51.30 ms against BitMiracle's 33.30 ms.
A diagnostic ChunkProcessing build writing directly to an exclusive new
file took 27.42 ms. This control exposes an incomplete file during writing.
Staged writing remains the default.

[Driver](raw_copy.py) · [Raw observations](raw-m1.jsonl) ·
[Writer](../../tiff/src/writer.rs) · [File contract](../../spec/operations/tiff.md)

## What the timer includes

The StackProcessing `TiffPathBench` copy probe removes previous outputs
**before** starting the timer (`benchmarks/TiffPathBench/Readers.fs`).
It then reads the source, runs the pipeline and writes one file per
slice. In `src/StackProcessing.Core/StackIO.fs` BitMiracle opens the final
name, writes one raw strip and writes its directory. ChunkProcessing
rejects an existing target. For each file it performs these steps.

1. Create a temporary file exclusively in the output directory.
2. Write borrowed native-order strips. The default targets 256 KiB.
3. Finish the TIFF directory and patch the header. Flush the 4 KiB
   user-space buffer, obtain the file position and close the handle.
4. Create a hard link at the final path. This fails if another writer
   has claimed it. Remove the temporary name. Both names refer to the
   same data. There is no second pixel copy, forced durability sync or
   deletion of an old destination.

## Results

Warm median **ms for 64 single-page files**, including reads. The stock
column uses the unmodified release library. The other three ChunkProcessing
columns use an instrumented temporary build with the same reader,
strip size, TIFF encoder, explicit flush and close. Only publication varies.

| UInt16 XY | Payload | BitMiracle | Stock | Timed hard link + unlink | Exclusive rename | Direct create |
|---|---:|---:|---:|---:|---:|---:|
| 256² | 8 MiB | 24.46 | 44.30 | 45.82 | 37.27 | 20.20 |
| 512² | 32 MiB | 33.30 | 51.30 | 50.08 | 43.55 | 27.42 |
| 1024² | 128 MiB | 69.04 | 87.29 | 82.25 | 84.07 | 62.79 |

Median accumulated **writer phase ms per 64 files**, instrumented hard-link
path. Phase medians need not sum to the median total. Open includes
checking for existing files and reserving the header. Page includes the
return to .NET and entry into Finish. The explicit flush column includes
the position query. Earlier seeks can also flush buffered writes during
TIFF finalization. Close is timed separately.

| XY | Open | Page | TIFF directory and header | Final flush | Close | Hard link | Unlink |
|---|---:|---:|---:|---:|---:|---:|---:|
| 256² | 5.01 | 2.50 | 1.25 | 0.02 | 2.35 | 23.72 | 3.58 |
| 512² | 4.93 | 5.59 | 1.23 | 0.02 | 3.17 | 22.97 | 3.55 |
| 1024² | 5.69 | 19.08 | 1.39 | 0.02 | 6.05 | 24.11 | 3.74 |

The link and unlink together cost roughly 0.42 ms per file. This explains
why the gap is especially visible on small slices. The 256² case already
uses one strip in both writers. Forcing a single strip on every page
gave 45.81, 64.36 and 83.15 ms with staged publication and 17.24, 27.79
and 66.57 ms with direct creation. No consistent end-to-end benefit
justifies changing the strip default.

Darwin `renamex_np(RENAME_EXCL)` preserved no-replace behavior in the
competing-creator test. It reduced publication costs on small slices,
but was still slower than direct creation. Ordinary overwrite-capable
rename would violate the API. For a numbered series, the follow-up approach
is to let the host supply a private, fresh directory, create each file
exclusively inside it, then publish the whole directory once. That needs
an explicit contract for visibility, cancellation and ownership. Where
the required format already permits multipage TIFF, the existing writer
can amortize publication across pages.

## Method and limitations

Measured 22 December 2026 on macOS arm64, local temporary storage,
ChunkProcessing `14bc49a`, geotiff-rust `39e1615`, rustc 1.100.1 release,
.NET SDK 10.0.203, BitMiracle 2.4.660. The prebuilt StackProcessing probe
was available under `tmp/fft/bin/TiffPathBench/release` in the checkout
at `89e269d1`. Its build predates that HEAD. The executable assembly's
SHA-256 was `dbd1f778986a05e76b0471d55713af223a313d3c1d6222cefdf7e387681b3a10`.
The driver copies the host binaries into temporary storage and substitutes
only the native TIFF library. The temporary instrumented sources come
from the same production writer. The current driver uses the new direct code path in its temporary build.
The recorded direct control also performed a target existence check and
generated a temporary name before choosing the final path. Those steps
are unnecessary for production direct creation. Phase counters and the
per-file rename experiment remain isolated from production.

Each launch takes the first 64 sorted files via temporary input symlinks.
One cold pass precedes seven warm copies. Pool the warm samples from
forward and reverse orders, 14 per variant and shape. For 1024² we
repeated both orders after large stalls, retaining all 28 samples.
One exclusive-rename sweep there had a 290 ms median. The machine was
shared, with no cache purge or control over background I/O. Absolute
times and filesystem metadata costs can differ on other hosts, filesystems
and outside this development sandbox.

All 64 launches reported one live page at peak, 64 rentals and a matching
SHA-256 digest of the final complete output stream against independent
tifffile reads. The probe verifies the last output per launch. For 512²
the median reported managed allocation was 25.63 MiB for BitMiracle and
0.59 MiB for stock ChunkProcessing. Native heap is outside that counter.
The rename build passed TIFF round trips and incomplete-file tests
including a racing destination. The optional sparse large-file test was
outside this experiment.

## Reproduce

Use the [TIFF build prerequisites](../../tiff/README.md), Python with
tifffile, .NET 10 and a prebuilt StackProcessing TiffPathBench with the
binding-enabled probe. Run from the ChunkProcessing root. The full matrix
uses macOS. Linux skips the Darwin-only rename experiment.

```sh
probe=../stackProcessing/tmp/fft/bin/TiffPathBench/release/TiffPathBench.dll
inputs=../stackProcessing/tmp/benchmarks/input
python -B benchmarks/tiff/raw_copy.py "$probe" \
  "$inputs/UInt16_512x512x64" "$inputs/UInt16_256x256x256" \
  "$inputs/UInt16_1024x1024x1024" > raw.jsonl
python -B benchmarks/tiff/raw_copy.py "$probe" --start 2 \
  "$inputs/UInt16_1024x1024x1024" >> raw.jsonl
```

Group by `shape` and `variant`. Use the median of concatenated `warm_ms`
arrays. For each phase discard the first entry of each `phases_ns` array,
concatenate the remaining entries and divide median nanoseconds by 10⁶.
`staged` denotes instrumented hard-link publication. `-one` forces one
strip. Build and timing logs go to stderr.
