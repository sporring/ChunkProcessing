# Windows CPU measurements at 20aa80f

Windows 11 x64, Ryzen 7 4800HS, Balanced, Rust 1.101.0 MSVC, one worker.
GetLogicalProcessorInformationEx reported 64-byte lines, 32 KiB L1 data and
512 KiB L2 per core, two 4 MiB L3 groups with eight logical processors each.
No affinity or frequency lock. These are warm microbenchmarks on one machine.
See benchmarks/cpu/README.md for the batching and correctness protocol.

## Findings

* 20261226T180431602802Z is the unmodified full probe. Paired portable time
  divided by native time was 41.15x for the 256 by 512 five-tap Float32 X
  pass and 3.92x for 512 by 1024 UInt16 to UInt8 stretch. Consider a
  feature-checked fused path for axis.rs interior first. Keep tap order,
  clipped edges, exact fused rounding and the baseline on older processors.
* avx2-fma-control uses the same driver with AVX2 in both builds. Here
  portable means FMA disabled and native means FMA enabled. See host.json.
  The same two ratios were 45.13x and 2.38x. The emitted cp_cpu.s spatial
  function contains calls to fmaf without FMA and packed YMM vfmadd
  instructions with FMA. This function also includes verification code.
* Next investigate UInt8 statistics (2.48x) and byte threshold plus count
  (2.25x) at 512 by 1024 and UInt16 maximum (1.77x dense, 1.69x separate
  planes at 5 by 256 by 512). FMA alone barely changed these. Isolate
  integer vector width and population count before selecting instructions.
  Float32 median at width 257 regressed to 0.86x. Avoid global native flags.
* sizes varies the number of rows at width 1024. The native X pass reached
  4.23, 2.97 and 2.01 billion samples/s for 1, 4 and 6 MiB of active input
  plus output respectively. These are repeated calls on the same buffers.
  Verification and inactive storage are excluded from active bytes.
  At roughly 32K samples, widths 1023/1024/1025/1028 gave 4.00/3.96/4.10/4.26
  billion samples/s. Width 1028 leaves 1024 interior outputs after borders.
  This test varies stride and tail together. It does not justify padding.
* native-strips holds a 4096 by 1024 image fixed and processes every row
  once per call in successive strips. The single-profile driver labels
  columns portable here but the only executable used -Ctarget-cpu=native.
  Full height took 2.27 ms (2.19 to 2.41), 32 rows took 2.16 ms (2.09 to
  2.29). Overlap and fixed case order preclude picking a winner. Retain
  contiguous rows. Test reuse across successive passes before changing
  chunk sizes. This X-only experiment needs no vertical halo.

## Reproduction

Run the standard full probe first at the indicated revision with a working
Python 3.10+ and Rust toolchain. From the repository root run the included
control.py, sweep.py and strips.py with Python -B and --out followed by
a fresh directory for each. Add --portable-only for strips.py to use the
single profile described above. These exploratory scripts derive drivers
from this revision and use the standard run's release libraries. Use a
fresh target directory tree and an AVX2 and FMA capable Windows x64 host.
The control builds emit assembly under target/cpu-probe/avx2-control.
