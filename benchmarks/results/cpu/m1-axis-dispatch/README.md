# Short X passes on Apple M1

[Raw visits](paired.csv) from 2026-12-26. Apple M1, macOS 26.7.4 arm64,
AC power, Low Power Mode off, rustc 1.100.1, LLVM 23.1.5. One worker.
These are warm kernel timings from a development tree based on 9333211.
Both builds used the [same probe](../../../cpu/main.rs). Compile the
original core from 9333211 and the updated core with rustc --edition=2021
-O as rlibs. Enable the cpu-dispatch feature only for the updated core.
Link the probe against each rlib with the same compiler options. On arm64
neither executable includes the x86-64 helper.

Run the full probe six times per build, original first on odd launches
and updated first on even launches. Each process runs all 32 cases.
The file retains the four matched X cases, including first and warm-up
batches. Each output was checked against a scalar fused oracle. For each
launch take the median of the seven sample elapsed_ns/calls values.
The two time columns are medians across launches. The last column uses
the median of paired updated/original ratios, expressed as a change.

| Plane | Taps | Original µs | Updated µs | Time change |
|---|---:|---:|---:|---:|
| 32 × 257 | 3 | 1.109 | 1.102 | +0.2% |
| 32 × 257 | 5 | 1.712 | 1.716 | +0.7% |
| 256 × 512 | 3 | 20.042 | 19.878 | −0.5% |
| 256 × 512 | 5 | 26.020 | 25.510 | −1.4% |

Launch ranges overlapped in all four comparisons. Both binaries used
zero heap allocations in each measured call and no caller scratch. In
the arm64 probe the Float32 axis function reserved the same 1,040-byte
stack frame in both builds (112-byte save area plus 928 local bytes).
This comparison does not measure process RSS.

A separate `--sweep` run verified 96 cases across the portable, shipping
and native configurations. All 10,368 batches had zero kernel allocations.
The median shipping speedup across cases was 1.00×.

## x86-64 checks

Compiled the optimized probe for Windows MSVC, Linux GNU and Intel macOS.
The default build on each emitted packed YMM and scalar fused instructions
in the guarded function and no calls to fmaf there. The baseline retained
software calls. The Intel macOS binary under Rosetta reported AVX and FMA
absent and passed the fallback checks. These are code generation and
correctness checks. The [earlier Ryzen results](../windows-4800hs-20aa80f/README.md)
measure alternative compiler targets. Rerun the shipping probe on native
x86-64 hardware to measure dispatch performance.
