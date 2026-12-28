# Typed span measurements

Apple M1, macOS arm64, Rust 1.100.1 release, .NET SDK 10.0.203, one worker. Compared [typed spans](../spec/operations/typed-spans.md) in the working tree based on ChunkProcessing `68f9e20` with StackProcessing `37b8a8a7`. Two independent FSI processes used the same deterministic inputs. [First run](results/m1-typed.csv) and [repeat](results/m1-typed-repeat.csv) include a warm-up batch and all ten timed batches for both 257 and 262,144 active samples. The [driver](typed.fsx) alternates route order and checks all results after each batch, outside timing.

## 262,144 samples

Times are milliseconds per call. Warm-up is the first batch average, including any first-use costs. It is not a cold process start. Both timing columns show the first process. The speedup range covers both processes' medians. Last column measures managed bytes allocated per baseline call on the worker thread, rounded down. All typed routes measured zero managed bytes per warmed call.

| Operation | Baseline warm | Typed warm | Baseline median | Typed median | Speedup | Baseline bytes |
|---|---:|---:|---:|---:|---:|---:|
| UInt8 statistics | 0.0656 | 0.0396 | 0.0586 | 0.0391 | 1.50–1.52× | 400 |
| UInt16 statistics | 0.1159 | 0.0368 | 0.1158 | 0.0365 | 3.16–3.17× | 336 |
| UInt8 to Float32 | 0.1520 | 0.0340 | 0.1270 | 0.0267 | 4.59–4.76× | 1,310,720 |
| UInt16 square projection | 0.2028 | 0.0303 | 0.2010 | 0.0301 | 6.68–6.69× | 0 |
| UInt16 histogram, 16 bins | 7.9403 | 0.6835 | 7.8742 | 0.6710 | 11.57–11.74× | 336 |
| UInt16 histogram, 4,096 bins | 21.4803 | 2.6801 | 21.2179 | 2.6852 | 7.90–8.00× | 65,616 |
| UInt16 stretch | 0.1639 | 0.0859 | 0.1019 | 0.0871 | 1.16–1.17× | 358 |

## What was measured

* Statistics and widening call the host's actual SIMD helpers in Chunk.Core. The byte widening helper allocates inside the measured path, so this comparison includes that cost. Scalar typed integer statistics use exact block sums for 8/16-bit samples and center each block before merging. The statistics comparison requires exact counts, extrema and sum, then checks mean, standard deviation and variance within the contract.
* Histograms compare the host's per-chunk left-edge helper plus merge into an existing histogram with one native update of the same counters. For 257 samples with 4,096 edges, a typed call still costs about 5.4 µs compared with 0.68 µs for 16 edges. Validation and search costs depend on the bin count. Group contiguous samples where possible without copying.
* Projection uses an equivalent local Float64 square and Float32 accumulation loop as the baseline. Stretch compares three matched Rust calls (cast, Float32 stretch, cast back) with one typed call, including two pooled Float32 rentals in the baseline. The fused call avoids 2 MiB of live intermediate pixel storage at this size. Managed allocations exclude reused pool capacity. The initial typed version widened the final Float32 value to Float64 before rounding. That scalarized M1 integer stores and took 0.175 ms. Rounding directly from Float32 retained the results and reduced the time to 0.087 ms.
* Timings cover synchronous calls with resident buffers. They exclude I/O, full stage scheduling and peak process RSS. Test those separately when integrating. The [Rust allocation test](../crates/chunkprocessing/tests/window_allocations.rs) and [F# probe](../bindings/dotnet/typed.fsx) check hot loops separately. No speedup is assumed on other processors.

## Reproduce

Use the [matched release host](../bindings/README.md#reproduce) and run from the repository root. Disable tiered compilation for consistent optimized code on small chunks.

```sh
DOTNET_TieredCompilation=0 dotnet fsi --optimize+ --lib:"$host" --exec benchmarks/typed.fsx > "$out/typed.csv"
```

## Mixed-type stretch

Apple M1, macOS arm64, AC power, rustc 1.100.1, default target, one worker.
The [Rust driver](stretch.rs) compares the source at `a916f28` with the new
[stretch implementation](../crates/chunkprocessing/src/intensity/transform.rs).
Each call processes 262,144 resident pixels. Values below are microseconds
per call, taking the median of three process medians. Each process alternates
the routes for 15 measured batches of 16 calls after one warm-up batch.
[Raw observations](results/m1-stretch.csv) include warm-up at round zero.
All outputs were checked after every batch against independent ramps or
integer arithmetic outside the timed interval.

| Operation | Previous (µs) | Current (µs) | Previous / current |
|---|---:|---:|---:|
| UInt8 reversal | 112.54 | 71.76 | 1.57× |
| Int8 reversal | 111.98 | 71.65 | 1.56× |
| UInt16 reversal | 87.52 | 50.12 | 1.75× |
| Int16 reversal | 87.42 | 47.57 | 1.84× |
| Float32 reversal | 57.97 | 58.05 | 1.00× |
| UInt32 reversal | 74.45 | 96.18 | 0.77× |
| Int32 reversal | 74.60 | 96.24 | 0.78× |
| Float64 reversal | 138.47 | 116.77 | 1.19× |
| UInt16 to UInt8 stretch | 95.32 | 65.86 | 1.45× |
| Float64 to UInt32 cast alone | 80.53 | 33.51 | 2.40× |
| Float64 to Int32 cast alone | 80.48 | 33.51 | 2.40× |

The reversal uses a nonnegative ramp with slope −1 up to 65,535 or the
type's maximum, whichever is smaller. A second mapping from [0, 65535] to
[100, 0] gave 1.75× for UInt16 and 0.77× for both 32-bit integers. The
rounded affine expression at the upper bound leaves a small positive
residual in this case. Checking its final integer value once permits the
same loop as the reversal. Ranges where that check fails use explicit
endpoint comparisons and these timings do not characterize them.

The 32-bit integer stretches cost about 29% more time on this M1. The
previous code lost low bits outside the test ramp. The new code computes
in Float64 and uses a saturating Int64 conversion before narrowing on
AArch64. Standalone casts exercise that same store. The [precision
tests](../crates/chunkprocessing/tests/typed_spans.rs) cover values where
the two revisions disagree. Repeat on other targets before extrapolating.

The mixed route maps [0, 65536] to [0, 256] with nearest-even rounding
and byte saturation. Its baseline uses two preallocated Float32 buffers
for cast, stretch and cast back. The fused call eliminates 2 MiB of
intermediate pixels at this size. All current routes use constant local
state and zero heap allocations in the kernel. These measurements exclude
allocation, bindings, scheduling and I/O.

### Reproduce the Rust comparison

Run from the repository root with the baseline commit available locally.

```sh
out=target/stretch
mkdir -p "$out/base"
git archive a916f28 crates/chunkprocessing/src | tar -xf - -C "$out/base"
rustc --edition=2021 -O --crate-name baseline --crate-type rlib \
  "$out/base/crates/chunkprocessing/src/lib.rs" --out-dir "$out"
rustc --edition=2021 -O --crate-name chunkprocessing --crate-type rlib \
  crates/chunkprocessing/src/lib.rs --out-dir "$out"
rustc --edition=2021 -O benchmarks/stretch.rs --extern baseline="$out/libbaseline.rlib" \
  --extern chunkprocessing="$out/libchunkprocessing.rlib" -o "$out/run"
for i in 1 2 3; do
  "$out/run" > "$out/$i.csv" || exit 1
  awk -v n="$i" 'NR==1 {if(n==1) print "launch," $0; next} {print n "," $0}' "$out/$i.csv"
done > "$out/stretch.csv"
```
