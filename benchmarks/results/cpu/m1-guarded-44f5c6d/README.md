# M1 comparison of guarded FMA changes

On 31 December 2026, compare the pre-change core at `092ab2d` with
`44f5c6d` on Apple M1, macOS 26.7.4, rustc 1.101.0 and LLVM 23.1.8.
The core trees at `092ab2d` and `93baeee` are identical. AC power and
Low Power Mode off were checked before the first run and after the
second. These checks were not logged continuously. The comparison uses
one worker, a generic release build, matched addresses and balanced
ordering. It excludes binding, I/O and peak-RSS measurements.

The [first](first/summary.csv) and [repeat](repeat/summary.csv) runs
each contain six fresh processes and 54 cases, with one first call, one
warm-up and seven measured batches per profile and process. The raw
visits retain timing, order, fingerprints, workspace and allocation
counts. The harness checks every output bit against independent
references. Caller workspace and allocations match between profiles.
The order audit passed for both runs.

The primary comparison is shipping divided by guarded. Across 54 cases,
the first run ranged from 0.9527 to 1.0321, with median 0.99995.
The 9×64×129 Sobel case measured 0.9527 and 0.9535 in the repeat.
Its six launch ratios were 0.9475–0.9568 and 0.9458–0.9538. The result
indicates an approximately 5% slowdown for this case on M1. The planar
512² Sobel and unsmoothed tensor were near parity.

Restricting the new Sobel helper's forced inlining to x86 and restoring
the previous M1 traversal body in separate temporary experiments did not
remove the slowdown. Neither experiment was retained. It remains unclear
whether the cause is code generation, binary layout or another shared
change. The benchmark links multiple core versions into one executable.
Confirm with a standalone end-to-end application before attributing the
change or deciding whether the cost is acceptable. Keep the Intel x86
implementation unchanged pending AMD testing.

The locked Rust workspace passed 562 tests including doctests. The five
independent guarded-run tests passed for each measured release core.
Python passed 164 tests against the newly built native library, and the
.NET binding built with no warnings. These checks do not replace consumer
integration or Windows validation. Rlib archives were approximately
6 MiB each; archive sizes are not measurements of deployed binary size.

From the repository root, run `python3 -B benchmarks/cpu/intel_guarded/build.py`,
then `caffeinate -i python3 -B benchmarks/cpu/intel_guarded/run.py OUT`
with a fresh directory. Check `python3 -B
benchmarks/cpu/intel_guarded/verify.py OUT --no-assembly` and run
`python3 -B benchmarks/cpu/intel_guarded/check.py OUT` before rebuilding.
See the [protocol](../../../cpu/intel_guarded/README.md) for the cases.
