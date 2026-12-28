# Mixed stretch and two-field cross products

One worker on Apple M1, development source based on 9f1ff53, AC power,
Low Power Mode off. See [host and binary hashes](m1/host.txt) and
[all methods, milliseconds per call, Mpixel/s, allocations and bytes](m1/summary.csv).
This measures borrowed spans through the Release .NET binding. Scheduling,
file I/O, image allocation and chunk construction are outside the comparison.

## Results

Each cell gives the warm median time of the new call in **ms** and its
speedup over the pooled two-call path or the corresponding scalar F# loop.

| Operation | 256² | 512² | 1024² | 2048² |
|---|---:|---:|---:|---:|
| Float32 → UInt8 | 0.008 / 2.39× | 0.030 / 2.42× | 0.125 / 2.38× | 0.501 / 2.50× |
| Float32 → UInt16 | 0.007 / 2.66× | 0.027 / 2.63× | 0.111 / 2.61× | 0.461 / 2.84× |
| UInt16 → UInt8 | 0.010 / 1.44× | 0.040 / 1.43× | 0.161 / 1.45× | 0.658 / 1.53× |
| Float64 → UInt16 | 0.027 / 1.79× | 0.105 / 1.80× | 0.433 / 1.81× | 1.725 / 1.82× |
| Float32 A × B | 0.038 / 2.58× | 0.177 / 2.85× | 0.857 / 2.33× | 4.224 / 1.91× |
| Float64 A × B | 0.094 / 1.40× | 0.340 / 1.64× | 2.036 / 1.10× | 7.992 / 1.25× |

The same-type controls compare the original 9f1ff53 native library
(`old`) with this build (`bench`) using the same managed call site.
Paired old/current time ratios were 0.98–1.05 for Float32 and 0.98–1.00
for UInt16. These samples show no consistent slowdown. They cannot establish
a speed guarantee on other CPUs or for arbitrary range parameters.

All timed warm batches allocated zero managed bytes on the calling thread.
The [Rust tests](../../crates/chunkprocessing/tests/fields.rs) check native
allocation separately. Both new kernels need zero scratch and no temporary
pixels. For source and destination sizes S and D bytes, estimated logical
traffic per pixel is S+D directly and 3S+D via a temporary of S bytes/pixel.
At 2048², Float32 → UInt8 drops from 52 to 20 MiB and avoids a 16 MiB
temporary. Reuse and a warm ArrayPool can avoid new GC allocations while
still requiring this storage. Cross reads six components and writes three,
36 or 72 bytes per vector. Traffic excludes cache effects, write allocation
and metadata. These are logical bytes, distinct from RSS and pool capacity.

## Controls and accuracy

* Stretch uses uniformly sampled integers from 0 through 4096, mapped
  onto the entire unsigned output range. The independent dyadic oracle
  applies the agreed precision and nearest-even rounding. Both controls
  run same-type stretch then saturating cast. One reuses a temporary,
  the other rents and returns it on every call. The direct full-range
  kernel lets integer saturation handle clipping after checking the high
  endpoint. Narrower ranges can take a different path. See
  [fusion conditions and counterexamples](../../spec/operations/typed-spans.md#fusion-conditions).
* The Float64 reference reproduces the span loop in StackProcessing
  [vectorCross3D at 52315878](https://github.com/sporring/stackProcessing/blob/52315878/src/Chunk/Chunk.fs#L585).
  The Float32 loop uses the same expressions. All three components of
  both fields vary independently in steps of 1/1024 over [−1,1].
  These products and differences are exact in both precisions.
* Separate untimed cancellation checks use (1+e)(1−e)−1. For e = 2⁻¹³
  in Float32 or 2⁻²⁷ in Float64 the native and scalar results are zero.
  The Float32 control using Float64 intermediates and the Float64
  compensated two-FMA control recover −2⁻²⁶ and −2⁻⁵⁴ respectively.
  The F# controls took 2.07–3.22× and 1.36–2.04× the corresponding native
  times on the timed data. This comparison includes differences in code
  generation. It does not isolate a precision cost within Rust. Neither
  control supplies a general correctly rounded determinant.

## Reproduce

From the repository root on macOS with Git history containing 9f1ff53,
Rust, .NET SDK 10 and Python 3, run `bash benchmarks/fields/run.sh`.
Use a fresh output directory as the optional first argument (default
`target/fields/results`). Leave Cargo's target directory at its default.
The driver builds both native revisions and uses one managed build.
Tiered compilation is disabled. Initial JIT and pool costs remain visible
in the raw warm-ups. The earlier library only receives same-type calls.

Each of three fresh main processes rotates the methods in each round.
Rounds 0 and 1 warm up. Each of the next nine batches calls the kernel
max(1, 2097152 / pixels) times. Destination poisoning and full bitwise
verification surround every batch. Each launch is followed by two separate
same-type processes, alternating old/current order. Raw files in [m1](m1/)
include the round, position, elapsed ticks, timer frequency, batch size,
managed byte delta and verification. Each method's summary uses the median
of three launch medians and their range. Ratios divide each method's launch
median by the first method's launch median, then take the median across
launches. Regenerate with `python3 benchmarks/fields/summarize.py benchmarks/fields/m1`.
