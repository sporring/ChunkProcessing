# Int64 and UInt64 measurements

Single worker, Apple M1, macOS arm64, Rust 1.100.1 release, .NET SDK
10.0.203, Python 3.12.16, NumPy 2.5.5 and SciPy 1.18.1. Caller-owned
outputs throughout. [Array data](results/m1-integer64.csv) and
[managed replay data](results/m1-integer64-replay.csv) give the first
call, one warm-up and the median of seven further calls per case.
Later cases reuse the loaded process. Both drivers check complete output
before and after timing. These measurements exclude allocation of the
images, model setup, storage and host scheduling. Repeat on other CPUs
before changing defaults.

## Slices and thresholds

The [Python driver](integer64.py) samples a 4×N×N Int64 ramp at N²
random 3D points in bounds. Exact multiples of 2⁻²⁴ let the check compute
the answer independently with integer arithmetic. Both backends use
linear interpolation, constant zero exterior and the same output layout.
The offset run adds 2⁵³ to every source value and verifies every low bit.
SciPy is timed only on the ordinary ramp.

| Output | Rust via Python, ms | SciPy, ms | Speedup | Rust with offset, ms |
|---|---:|---:|---:|---:|
| 64² | 0.100 | 0.171 | 1.71× | 0.099 |
| 255² | 1.399 | 2.712 | 1.94× | 1.463 |
| 256² | 1.628 | 2.798 | 1.72× | 1.446 |
| 512² | 9.522 | 15.887 | 1.67× | 9.943 |
| 1024² | 97.967 | 143.746 | 1.47× | 92.626 |

The [rounding test](../spec/operations/integer64.md#2-point-sampling)
keeps the common integer offset intact. For the 1024² ramp, 66 of
1,048,576 positions fall within 2⁻¹⁵ of a half tie and require exact
arithmetic. This count follows from the generated integer numerator
modulo 2²⁴. Inputs spanning the full UInt64 range can take the exact path
at every point. A separate 3×4×5 random UInt64 image with 1,024 random
points repeated 64 times took 3.68 ms per 65,536 outputs. Its reference
uses exact fractions. The two workloads have different cache behavior.

For threshold, use strict `> 500` over 4×N×N signed samples, reusing
Boolean storage. At N=256 the binding took 31.92 µs and NumPy took
26.33 µs. At N=1024 these times were 0.687 and 0.624 ms. Keep NumPy
available for this workload. These timings do not resolve the general
Python threshold investigation.

## Ordered sparse replay

The [managed driver](integer64_replay.py) reads the F# numerical loop
at StackProcessing `2d6d11a5` from the neighboring checkout and uses
preallocated spans. Run with optimized F# Interactive and tiered
compilation disabled. The two-key model has a mixture of exact hits
and missing keys. The 4,096-key model permutes exact hits. Every count
is one, so occurrence ranks wrap on every hit. These inputs deliberately
give both implementations the same independently checked output.

| Samples | Keys | F# ms | .NET binding ms | Speedup | F# managed bytes per call |
|---:|---:|---:|---:|---:|---:|
| 257 | 2 | 0.0215 | 0.0027 | 7.96× | 9,864 |
| 65,536 | 2 | 5.555 | 0.686 | 8.09× | 2,516,568 |
| 1,048,576 | 2 | 84.609 | 11.266 | 7.51× | 40,265,304 |
| 257 | 4,096 | 0.0182 | 0.0087 | 2.09× | 6,168 |
| 65,536 | 4,096 | 4.938 | 1.487 | 3.32× | 1,572,864 |
| 1,048,576 | 4,096 | 78.412 | 23.995 | 3.27× | 25,165,826 |

The .NET binding allocated zero managed bytes on the calling thread
during the warmed blocks. F# Interactive and the deployed host may
optimize generic boxing differently. Test actual host distributions
before switching. The native call fully validates the sparse model
on each span. Very short spans over many keys can incur substantial
model cost.

The array driver also exercises the private sparse ABI on two keys
with 60% interpolated samples. At 262,144 samples a gap of 4,096
above 2⁵³ took 2.82 ms. A gap of 2⁶⁴−1 took 21.44 ms because some
intermediate products need more than 128 bits. The ordered API remains
in Rust and .NET. The Python driver only measures the private ABI.

## Memory

[Allocation regression tests](../crates/chunkprocessing/tests/window_allocations.rs)
include subnormal coordinates and overflowing UInt128 products. The
kernels require no heap allocation. Sparse keys, counts, prefix and ranks
use 32 bytes per key plus eight bytes. No image-sized scratch is needed
for sampling or replay.

On the measured arm64 build, disassembly shows a 656-byte sampling frame.
The exact helper adds 224, 432 or 5,616 bytes including saved registers
and temporaries. The largest two frames together use 6,272 bytes.
This excludes the FFI wrapper, runtime and system routines. The largest
case handles extremely small coordinate fractions. These compiler-specific
frame sizes are independent of volume size.

## Reproduce

Follow the [binding setup](../bindings/README.md#reproduce) for the
matching release build, `CHUNKPROCESSING_LIB` and `managed` directory.
The optional reference flag imports SciPy. Omit it for native timings
only. The second driver requires the specified StackProcessing source.

```sh
PYTHONPATH=bindings/python python -B benchmarks/integer64.py --references
python -B benchmarks/integer64_replay.py "$managed/ChunkProcessing.dll"
```

## qim3d dispatch trial

The [test-only driver](../reference/qim3d/integer64.py) runs the 101-test
selection from qim3d `54d080c`. Use an environment with the host's test
dependencies and matching package metadata. It reads the neighboring
source directly, disables bytecode and pytest cache writes when invoked
as below, and restores the original eligibility and import functions.

```sh
QIM3D_BACKEND=auto python -B reference/qim3d/integer64.py
QIM3D_BACKEND=auto python -B reference/qim3d/integer64.py --trial
QIM3D_BACKEND=require python -B reference/qim3d/integer64.py --trial
```

All three runs passed 101 tests. The unchanged auto run requested SciPy
nine times from `qim3d._spatial`. Allowing dense Int64 and UInt64 only
for labeling, EDT and order 0/1 coordinate sampling in memory selected
eight Int64 slice calls and one Int64 labeling call. Neither trial run
recorded a direct SciPy import from a qim3d module. These checks cover
this selection only. The host still needs its own dispatch change.
