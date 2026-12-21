# Batched symmetric matrices and prepared histogram replay

Release builds on Apple M1, macOS arm64, one worker, Rust 1.100.1,
.NET 10.0.7 with tiered compilation disabled, Python 3.12 and NumPy 2.5.5.
StackProcessing working tree at 2786511c, 21 December 2026.
[Full results](results.csv) include first and two warm-up times, median of
seven timed blocks, throughput and calling-thread managed allocation.
Times in the CSV are microseconds per application. The first call is a
single invocation and may include JIT, loader and initialization costs.
The first call of each later size reuses the loaded process.

These are isolated numerical loops over already allocated independent
planes. No stage scheduling, output rentals, I/O or verification is timed.
The .NET routes include pinning and P/Invoke. Execution order rotates
between blocks. Use these measurements to choose candidates for the
consumer pipeline. No performance guarantee is implied on other hosts.

## Symmetric eigenproblems

Median milliseconds. Throughput is millions of matrices per second for
the native binding. Speedup uses the current F# loop. The selected vector
is index 1. The earlier Rust scalar solver only computes the full system.

| Size | Output | F# | F# typed sort | Rust eigen3 | New .NET | Speedup | M/s |
|---|---|---:|---:|---:|---:|---:|---:|
| 64² | values | 1.315 | 0.271 | — | 0.105 | 12.48× | 38.87 |
| 64² | vector | 1.405 | 0.599 | — | 0.244 | 5.76× | 16.78 |
| 64² | system | 1.433 | 0.625 | 2.022 | 0.409 | 3.50× | 10.01 |
| 256² | values | 18.839 | 4.481 | — | 1.488 | 12.66× | 44.05 |
| 256² | vector | 22.715 | 9.737 | — | 5.158 | 4.40× | 12.70 |
| 256² | system | 24.054 | 10.609 | 32.074 | 6.971 | 3.45× | 9.40 |
| 512² | values | 79.164 | 18.818 | — | 6.305 | 12.56× | 41.58 |
| 512² | vector | 94.591 | 40.469 | — | 19.006 | 4.98× | 13.79 |
| 512² | system | 96.376 | 43.855 | 130.501 | 29.164 | 3.30× | 8.99 |
| 1024² | values | 306.709 | 73.978 | — | 24.838 | 12.35× | 42.22 |
| 1024² | vector | 383.351 | 160.983 | — | 82.176 | 4.66× | 12.76 |
| 1024² | system | 379.888 | 170.875 | 523.826 | 114.228 | 3.33× | 9.18 |

The source adapter extracts the actual numerical helpers and loop bodies
from StackChunk.fs. It substitutes caller storage for Chunk.span. The
original generic sort incurred 144 managed bytes per matrix in each loop
(144 MiB for 1024²). Changing just its three arguments to Float64 removed
those bytes and gave identical outputs. This isolates a substantial boxing
cost. Against that control the new 1024² calls still ran 2.98×, 1.96× and
1.50× faster respectively. The old Rust column times the public Jacobi
solver in a native loop with Float32 loads and stores, without interop.

The new solver uses a centered cubic with a fixed three-step Newton solve
for separated roots. It computes a single adjugate column per requested
direction. Jacobi resolves close roots. On M1 the release assembly contained
scalar Float64 FMAs, square roots and divisions in the solver. No explicit
SIMD dispatch or packing was needed. An inter-matrix SIMD experiment would
need to handle lane-specific fallback, signs and tails without changing the
results. These timings use uniform random signed components. Expect
different throughput on diagonal or rank-deficient fields.

The new routes recorded zero managed bytes in warmed blocks. The first
4096-matrix calls reported 64 managed bytes each. The native
[allocation regression](../../crates/chunkprocessing/tests/window_allocations.rs)
observed zero Rust heap allocations in the new kernels, including fallback.
There is no caller scratch. Each matrix reads 24 bytes and writes 12 bytes
for either small result or 48 bytes for the full result. The binding stack
tables hold nine or eighteen pointers. The C boundary checks all output
ranges and retains no references. Native allocation counts come from
the kernel test, separate from managed timing. No process-wide allocator
or peak RSS instrumentation was used.

### Numerical verification

All timed matrices were checked against NumPy Float64 LAPACK in blocks
of at most 65,536. The separate values and selected vectors were compared
with the corresponding full results. See the [acceptance criteria](../../spec/operations/batched-eigen.md)
for sign and projector tests. The following maxima are per matrix, then
maximized over the dataset. Value, residual and reconstruction errors
are divided by the matrix's largest absolute entry. Orthogonality uses
the largest absolute entry of QQᵀ−I.

| Data and method | Value | Residual | Orthogonality | Reconstruction |
|---|---:|---:|---:|---:|
| 1024² random, current F#, new or previous Rust | 1.60e−7 | 1.68e−7 | 1.02e−7 | 1.86e−7 |
| Additional stress cases, new | 1.20e−7 | 1.26e−7 | 9.51e−8 | 1.48e−7 |
| Additional stress cases, current F# | 1.20e−7 | 2.824 | 1.000 | 2.824 |

Stress cases are outside timing. The relative summary omits zero and
subnormal-scale matrices, which are checked separately using the absolute
floor. For example, on 10⁻²⁰ times the outer product of (1,2,3) the host
returned XYZ. The new leading vector is (1,2,3)/√14. The other two
vectors span its orthogonal complement. Do not use the historical basis
as an oracle for repeated roots.

## Prepared dense replay

The single shared preparation call over 65,536 bins took 59.83 µs warm.
Its first invocation took 343.66 ms including native loading and startup.
The two warm-ups took 61.88 and 59.83 µs. Neither application route
includes preparation in its time. The prefix uses 524,296 bytes and
each enumeration uses 524,288 bytes of ranks. Counts may be released
after preparation. The kernel uses constant locals.

Median times below are µs per span. F# uses the actual shortDense16
loop with an already allocated destination. At 8,192 and above it is a
diagnostic control, since the current host switches to the fully checked
binding there. All calls preserve the advancing rank state across repeated
applications. The CSV includes all six routes, both warm-ups and block
sizes, including 255 consecutive 257-sample applications per timed block.

| Samples | UInt16 F# | Checked | Prepared | vs F# | vs checked | Int16 F# | Checked | Prepared | vs F# | vs checked |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.0062 | 29.6724 | 0.0174 | 0.35× | 1704.33× | 0.0075 | 29.1362 | 0.0207 | 0.36× | 1409.59× |
| 16 | 0.0519 | 29.4694 | 0.0420 | 1.24× | 701.82× | 0.0514 | 28.9915 | 0.0498 | 1.03× | 582.16× |
| 64 | 0.1432 | 29.2645 | 0.1131 | 1.27× | 258.70× | 0.1772 | 29.3810 | 0.1473 | 1.20× | 199.46× |
| 257 | 0.6539 | 29.6044 | 0.4196 | 1.56× | 70.55× | 0.7082 | 29.7667 | 0.5211 | 1.36× | 57.12× |
| 1024 | 4.1139 | 31.7806 | 2.2806 | 1.80× | 13.94× | 3.8268 | 31.8548 | 2.7559 | 1.39× | 11.56× |
| 4096 | 20.8802 | 42.6953 | 10.4817 | 1.99× | 4.07× | 20.0834 | 42.4244 | 12.2865 | 1.63× | 3.45× |
| 8191 | 41.5261 | 55.5625 | 20.2188 | 2.05× | 2.75× | 42.1615 | 56.5104 | 25.2605 | 1.67× | 2.24× |
| 8192 | 42.7396 | 56.2136 | 20.9062 | 2.04× | 2.69× | 42.4948 | 56.5938 | 25.1510 | 1.69× | 2.25× |
| 8193 | 42.2619 | 55.7976 | 20.5536 | 2.06× | 2.71× | 43.3571 | 56.1487 | 24.4464 | 1.77× | 2.30× |
| 65536 | 339.0830 | 267.9170 | 184.4170 | 1.84× | 1.45× | 352.7910 | 270.2090 | 220.7090 | 1.60× | 1.22× |
| 262144 | 1376.6250 | 980.8330 | 796.8330 | 1.73× | 1.23× | 1375.2500 | 1000.2920 | 920.9580 | 1.49× | 1.09× |
| 1048576 | 6190.4580 | 4504.8750 | 3538.6670 | 1.75× | 1.27× | 5668.2090 | 3961.9590 | 3666.7920 | 1.55× | 1.08× |

For one sample, interop cost outweighed the benefit. At 257 samples the
prepared calls processed 612 and 493 million samples/s respectively.
The host can remove the 8,192-sample rule on this workload. Check real
histogram locality and target CPUs before making that a pipeline guarantee.

The source is a deterministic sequence of UInt16 bit patterns, also
interpreted as Int16. Bin i has count i mod 13. After timing, all three
destinations and all ranks must agree exactly. Four additional ordered
applications repeat the comparison after each call. The warmed calls
allocated zero managed bytes. The [Rust tests](../../crates/chunkprocessing/tests/prepared.rs)
also exercise UInt64 extremes, arbitrary splits and invalid state.

## Reproduce

Run explicitly from the repository root with the StackProcessing checkout
beside it. Use the [matching release build](../../docs/API.md#build-from-source)
and set CHUNKPROCESSING_LIB. Provide Python with NumPy and .NET 10.
The temporary directory needs room for the generated host project,
six input arrays and complete reference outputs. No timings are part
of routine conformance tests.

```sh
cargo build --locked --release -p chunkprocessing-ffi
cargo build --locked --release --manifest-path benchmarks/Cargo.toml --bin cp-eigen-reference
work=$(mktemp -d)
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python -B benchmarks/batched/run.py "$work" \
    --scalar "${CARGO_TARGET_DIR:-benchmarks/target}/release/cp-eigen-reference"
```

The runner writes raw.csv and copies it to verified.csv only after the
checks succeed. Omit --scalar to skip the old Rust baseline. Keep the
host revision with results. Source extraction intentionally fails if
the relevant host functions are removed or renamed.
