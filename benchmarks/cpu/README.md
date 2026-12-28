# CPU probe

Run from the repository root on the computer being measured. Use a native
shell, a stable Rust toolchain with Cargo, the system linker and Python 3.10+
(standard library only). Windows Rust MSVC needs the C++ build tools.
Use the same revision, Rust version and options across machines. Connect
power, disable energy saving if practical and close competing jobs.

| Host | Command |
|---|---|
| macOS | `bash benchmarks/cpu/macos.sh` |
| Linux | `bash benchmarks/cpu/linux.sh` |
| Windows PowerShell | `./benchmarks/cpu/windows.ps1` |

For the focused Ryzen and Intel Mac convolution check, use
[`--axis-placement`](NATIVE.md#axis-placement-experiment) with the
previous native libraries still in the build cache. See the
[placement results](../results/cpu/x86-bf45051.md).

For the full x86-64 native comparison use
[`--native-bindings`](NATIVE.md#commands). It times the actual shared
library exports, including argument validation and dispatch. See the
[three-host comparison](../results/cpu/x86-3fc118f.md).

The default measures three independent release builds of the numerical
core including FFTs. Storage and interop are outside the probe.

| Profile | Configuration | Question |
|---|---|---|
| portable | Default compiler target, dispatch disabled | What does LLVM generate on the baseline? |
| shipping | Same target, normal Cargo features | What does a locally built generic library deliver? |
| native | Dispatch disabled, `-Ctarget-cpu=native` | How much does whole-machine tuning change? |

These three profiles time Rust calls directly. In the ordinary probe,
shipping uses the [current target defaults](../../docs/CPU.md#default-image-kernels-by-build-target).
The isolation and native comparisons preserve their historical baselines.
Keep the executables on their build machine. Run natively, especially
on Apple Silicon.

- `--fft-only` selects the [FFT cases](#fft-protocol) on all three platforms.
- `--quick` checks the setup with one launch per build.
- `--portable-only` runs only the baseline with dispatch disabled.
- `--isolate-images --sweep` runs the [independent x86-64 trials](ISOLATION.md)
  and repeats the key comparisons with shared buffers. This is the
  follow-up to the [combined trial results](../results/cpu/x86-aea0c1d.md).
- `--image-trials` adds [the combined x86-64 trial](#x86-64-image-trials)
  to the ordinary profiles and checks the public FFT plans in the same run.
- `--fma-control` adds two local builds holding AVX2 enabled, with FMA
  explicitly disabled and enabled respectively. The portable executable
  must detect AVX, AVX2 and FMA before building and running them. This is
  a diagnostic for capable x86-64 machines. The shipping build checks
  optional instructions per kernel. This pair does not isolate POPCNT.
- `--sweep` adds five-tap X passes at widths near 128, 256, 512 and 1024
  with about 32K pixels. It also varies height from 2 to 4096 at width
  1024, with UInt16 copy and threshold controls. Input plus output for
  the Float32 pass occupies `8 * height * width` bytes. Each batch reuses
  the same buffers. Width changes both stride and tail. The quick sweep
  adds one X pass and the 65-point FFT control. The full sweep also
  tests FFT lengths, tails and the change in batch width.

For the Ryzen 7 4800HS run `./benchmarks/cpu/windows.ps1 --sweep --fma-control`.
For the EPYC 7643 run `bash benchmarks/cpu/linux.sh --sweep --fma-control`.
On a machine with unknown capabilities start with the ordinary command.

If PowerShell prevents script execution, use
`py -3 -B benchmarks/cpu/probe.py` from the repository root.
Run `python3 -B benchmarks/cpu/test_probe.py` to test the analysis alone.
The first build may need Cargo registry access. No NumPy, .NET or
installed ChunkProcessing package is required.

## Saving results on the checked-out branch

Run `git status --short --branch` first. Use a clean checkout for measurements
you intend to share. Add `--store` followed by a short CPU label to save
the three result files under `benchmarks/results/cpu/`.

| Host | Command from the repository root |
|---|---|
| Apple M1 | `bash benchmarks/cpu/macos.sh --sweep --store m1` |
| Intel Mac Core i5-5287U | `bash benchmarks/cpu/macos.sh --sweep --fma-control --store i5-5287u` |
| Linux EPYC 7643 | `bash benchmarks/cpu/linux.sh --sweep --fma-control --store epyc7643` |
| Windows Ryzen 7 4800HS | `./benchmarks/cpu/windows.ps1 --sweep --fma-control --store 4800hs` |

Use letters, digits and hyphens in the label. Each run creates
`<os>-<label>-<short-revision>/<UTC timestamp>/`. The branch, full
revision and working tree status for the measured sources are recorded
in `host.json`. Prior results under `benchmarks/results/` do not make
the measured sources dirty. The revision identifies the code even after a
subsequent results commit. Use `--out` instead for a custom destination.

On macOS, a plain `bash benchmarks/cpu/macos.sh` keeps results under
`target/cpu-probe/results` and prints optional commands to copy the three
verified files into `benchmarks/results/cpu` before sharing. Use `--store`
to choose the CPU label and write there directly, or `--out` for a custom
directory without sharing instructions.

After verification on a clean branch the default macOS run and all
`--store` runs print optional Git commands
to stage and commit just this run. Review `host.json` for identifying
details and check that `dirty` is false. Inspect the staged changes before
committing. The commands use
`git push origin HEAD` to push the currently checked-out branch to the
same branch on origin. Check the branch and any other outgoing commits
before pushing. A detached HEAD has no current branch. In that case the
probe still saves the data and omits the Git commands. The probe itself
never stages, commits or pushes files.

## Protocol

Build all profiles before measurement, with separate target directories.
Use one computational thread and preallocate storage. Check a deterministic
oracle for every output before and after timing each case. Require zero
heap allocations inside the measured Rust calls. Record one first visit
(including first writes), one warm-up and seven measured batches per case.
Repeat in four fresh processes per build, reversing the order in each
pair and rotating between pairs. The quick check uses three measured batches.
Reject differing case sets before summarizing. Require identical fingerprints
across builds for the image kernels. FFT results follow the numerical and
within-build checks below.
Report the median of process medians, their range, millions of output
samples per second and the median of per-launch time ratios.
`speedup` keeps the original portable/native comparison.
`shipping_speedup` is portable/shipping and `shipping_over_native` is
shipping/native. A value above one means the denominator was faster.
`fma_speedup` is AVX2 without FMA divided by AVX2 with FMA.
Compilation, setup, oracle checks and file writes are outside timing.
The release builds retain symbols for inspection. Host detection is
reported by the portable executable. A native executable may report
compile-time features as present without querying the CPU.

The quick check uses 32 rows of width 257. The full run adds a 512 × 1024
plane, a 2048 × 4096 plane for the bandwidth cases, five 256 × 512
planes for maximum, three- and five-tap X passes and a 128² median plane.
The original `axis_fma_f32` still means five taps. `axis3_fma_f32` uses
the middle three coefficients. Both use a scalar fused oracle including
clipped edges. There are 38 image cases and 20 FFT cases by default. The full sweep
includes 102 image cases and 60 FFT cases.
The output shape in the CSV counts samples processed per call. Both 5³
medians read five independent planes and produce one. The inputs use
the same random integer intensities, exactly representable in Float32.
The zero-padded full-sort reference checks both paths. Packed and byte
threshold plus count include the reusable mask in scratch bytes.
The six additional cases since the [EPYC study](../results/cpu/linux-epyc7643-20e3c88/summary.csv)
measure `byte_count` and `packed_count` at three sizes on previously
validated views. They exclude thresholding, packing and padding checks.
Compare them separately from the combined operations.
The allocation counter covers allocation requests through Rust's global
allocator on the calling thread.

Results go in a fresh directory under `target/cpu-probe/results` or the
new directory given with `--out PATH`. Share the small results directory
after inspecting host metadata. Keep `host.json`, `raw.csv` and
`summary.csv` together. Missing optional system information is recorded
as unavailable. Allocations cover the calling thread during kernel
execution. Scratch counts explicit caller buffers. Process RSS, verifier
arrays, instruction counters and binding overhead are outside this probe.

## x86-64 image trials

See [the isolated commands](ISOLATION.md#commands) and the
[three-host results at ae04e2a](../results/cpu/x86-ae04e2a.md).
The following protocol retains the combined comparison.

The [native results at afa8734](../results/cpu/x86-afa8734.md) include
the public FFT comparison and a five-tap convolution regression in the trial.
Both the EPYC and Intel Mac measurements used a smaller five-tap loop
in the trial build. The new trial specifies groups of 32 interior outputs
in safe Rust. See the [repeat protocol](../results/cpu/axis-173ddfb.md)
and [native results at aea0c1d](../results/cpu/x86-aea0c1d.md).

Run on the same clean revision with AVX, AVX2, FMA and POPCNT. Use the usual
M1 sweep without the trial flag. These runs include all 60 FFT cases.

| Host | Command from the repository root |
|---|---|
| EPYC | `bash benchmarks/cpu/linux.sh --sweep --image-trials --store epyc7643` |
| Intel Mac | `bash benchmarks/cpu/macos.sh --sweep --image-trials --store i5-5287u` |
| Ryzen | `./benchmarks/cpu/windows.ps1 --sweep --image-trials --store 4800hs` |

The driver checks CPU features in the baseline build and runs the release
unit, axis, operator, binary, FFT and allocation tests before timing. The extra
`image_trial` build adds only the `chunkprocessing/x86-image-trials`
Cargo feature to shipping. Both builds now use AVX2 for packed counts of
16 words or more. The trial forces AVX2 full-width 3D UInt16 maximum
and groups the five-tap Float32 X pass on FMA-capable targets regardless
of width. Some of these paths are now selected by default.
Check all 34 five-tap shapes,
both three-tap controls, both maximum layouts, standalone counts and
threshold plus count. Compare the other rows for
unintended changes. The trial must match every shipping fingerprint and
scratch size, including FFTs.

The probe automatically inspects the shipping and trial executables
before timing. It checks each binary digest and records the inferred
pixels per iteration under `profiles.<profile>.axis_pixels_per_iteration`
in `host.json`, with keys `3` and `5`. The two widths `[16, 32]` indicate
both ordinary and grouped five-tap loops. It counts AVX stores and fused
operations at backward branches. This diagnostic needs `objdump` with
symbols and AT&T syntax, plus `nm` on macOS. Missing tools, stripped
symbols (common on Windows), timeouts and ambiguous loops produce
`axis_inspection_error` and allow timings to proceed. A binary digest
change stops the run. The standalone `inspect_fma.py` command is only for
the archived `afa8734` binaries.

The full trial sweep has 165 cases. The three extra `packed_count4` cases
use four independent sums over the same validated words as `packed_count`.
Use the shipping profile for this POPCNT control. Its raw slice call
excludes mask dispatch. Whole-machine targeting can vectorize this loop.
`count4_speedup` on each packed count row compares shipping count time
with this control in the same process. `image_speedup` compares shipping
time with trial time in separate processes, so addresses can vary.
Both report medians and ranges of paired launch ratios. A value above
one favours the candidate. Evaluate each kernel separately.

## Evidence

The [four-machine comparison](../results/cpu/fft-fbcd91e.md) covers
the full image and FFT sweeps on EPYC, Ryzen, Intel Mac and Apple M1.
The [Intel Mac handover to M1](INTEL_MAC_HANDOVER.md) reports individual
process timings and proposes follow-up experiments for the i5-5287U.
The [Windows follow-up](WINDOWS_HANDOVER.md) isolates the effect of
transfer group size at a fixed FFT length on Ryzen.

### Fixed-length portable FFT comparison

See the [joint CPU review](CPU_REVIEW.md) for the measured trade-offs
on EPYC, Ryzen, Intel Mac and M1.

Use the [same Rust driver](z_groups.rs) on each host to compare the
default transfer with forced groups of 4, 8 and 16. The ordinary probe
sweeps lengths and widths without controlling the group at fixed length.
Method 0 follows the current selector. At 512 points on x86-64 it now
selects eight. The archived experiments used 16 as their default.
Run on AC power, from a clean checkout at the repository root.

| Host | Command |
|---|---|
| EPYC | `python3 -B benchmarks/cpu/z_groups.py --store epyc7643` |
| Intel Mac | `python3 -B benchmarks/cpu/z_groups.py --store i5-5287u` |
| Windows Ryzen | `py -3 -B benchmarks/cpu/z_groups.py --store 4800hs` |
| Apple M1 | `python3 -B benchmarks/cpu/z_groups.py --store m1` |

Use shipping libraries on x86. On Apple Silicon use the portable build
for this experiment so the 3D reference plan and forced Z passes both
use RustFFT. Check the shipping NEON implementation separately with
`macos.sh --fft-only --sweep`. On Linux record the governor, permitted
CPUs and available cgroup quota information. A server may lack a mains
sensor. Record an unavailable reading explicitly.

The runner saves a fresh directory under `benchmarks/results/cpu`.
Keep the four launches, original order rotation and full matrix from the
[Ryzen study](../results/cpu/windows-4800hs-groups-d516d7a/20261228T151119Z/README.md).
Check all 8,928 visits before accepting the summary. Compare full forward
and inverse calls on dense and separate planes at fixed length. Use the
transfer and pre-gathered controls to interpret those times. The composed
XYZ case measures an XY plan plus a variable Z pass. Confirm any candidate
in the public plan before adoption.

See the paired M1 checks for [short X passes](../results/cpu/m1-axis-dispatch/README.md)
and [stretch and byte reductions](../results/cpu/m1-byte-dispatch/README.md).
Host metadata includes executable hashes, compiler
flags and Cargo feature overrides.

### Earlier two-profile runs

On an Apple M1 with macOS arm64 and Rust 1.100.1, the full run verified
30 cases across eight launches. All 2,160 timed batches including first
and warm-up visits reported zero allocations. Both builds reported the
same Rust target features. The median of the 30 paired speedups was
1.00× (individual cases 0.93–1.04×). This run gives no reason to require
a host-tuned M1 build.

On [Windows 11 with a Ryzen 7 4800HS](../results/cpu/windows-4800hs-20aa80f/README.md),
the native build ran the 256 × 512 Float32 X convolution 41.15× faster.
The linked measurements include an FMA comparison with AVX2 held constant,
a working-set sweep and a fixed-image strip test. The [Linux EPYC 7643
results](../results/cpu/linux-epyc7643-20e3c88/summary.csv) cover the
earlier 96-case sweep.

## How to read the first results

* Compare the detected CPU features with the features enabled by each
  build. On Intel and AMD, inspect FMA, AVX2, AVX-512 and POPCNT. On Arm,
  check NEON and dot product. A CPU feature alone does not establish that
  a loop used it. Inspect generated assembly before choosing intrinsics.
* Look for a portable penalty in Float32 convolution and intensity
  stretching. A software fused operation can be expensive. Preserve fused
  rounding in any specialization. Compare saturation and threshold times
  with the copy control on the same host to spot bandwidth limits.
* Compare packed threshold plus count with byte threshold plus count.
  Both end with a scalar. Include packing cost and watch the last partial
  word. Compare UInt8 statistics for widening and dot-product behavior.
* Compare the same UInt16 maximum over dense and independently allocated
  planes. Watch widths just past a vector or word boundary and the larger
  working set. A different layout is independent of CPU targeting.
* Compare the UInt16 rolling histogram with Float32 selection as two
  independent workloads. Check the effect of cache capacity and of the
  chosen workspace. The ratio between different dtypes cannot establish
  a speedup for an individual algorithm.
* On Windows record the CPU model and power plan. On Linux check governor,
  CPU quotas and virtualized feature flags. On macOS check for Rosetta
  translation and whether the system is on AC power. If the machine hides
  its model, supply it with the results. Avoid sharing host identifiers.
* Check ranges before interpreting ratios. Repeat with stable clock,
  power and thermal conditions if ranges overlap or the ordering flips.
  Keep machines separate. Try more than one CPU family before promoting
  a specialization. For promising x86 results isolate FMA from vector
  width in a follow-up build. Generic wheels must remain runnable on older
  CPUs. For any discrepancy save the raw results and run the locked
  workspace tests before optimizing.

## FFT protocol

| Host | Dedicated FFT comparison and controls |
|---|---|
| macOS | `bash benchmarks/cpu/macos.sh --fft-only --sweep --store m1` |
| Linux | `bash benchmarks/cpu/linux.sh --fft-only --sweep --store epyc7643` |
| Windows PowerShell | `./benchmarks/cpu/windows.ps1 --fft-only --sweep --store 4800hs` |

Replace the label with the processor being measured. On macOS arm64
`shipping_speedup` compares the grouped RustFFT baseline with the
[NEON implementation](../../docs/CPU.md#fft-plans) at strided lengths
256 and 512. The X control retains RealFFT. On other platforms both
profiles use RustFFT for strided passes. RustFFT can select SIMD itself
in every build. The native profile measures compiler targeting with
ChunkProcessing dispatch off. A difference between profiles alone
does not identify the instructions used.

The shared driver enables the existing `fft` Cargo feature in every
profile. The normal probe includes FFTs. Use `--fft-only` for a dedicated
run. Combine it with `--quick`, `--sweep`, `--portable-only`, `--store`
or, on suitable x86-64 machines, `--fma-control` as usual.

Time forward and normalized inverse separately for lengths 256 and 512.
For each length N use the following workloads.

| Case prefix | Logical shape in the CSV | Operation |
|---|---|---|
| `fft_x` | 1 × 64 × N | 64 independent contiguous real rows with one reusable plan |
| `fft_y` | 1 × N × (N/2+1) | One complex strided pass with a short tail |
| `fft_z_dense`, `fft_z_planes` | N × 1 × 4099 | Identical complex signals stored together or in N independent allocations |
| `fft_xyz` | N × N × 16 | Full real 3D transform with two long strided axes |

The quick check uses N = 256. The full sweep adds paired Z layouts at
lengths 64, 128 and 1024 with 4,099 signals, length 65 with 257 signals,
and length 512 with 1,023–1,025 and 2,047–2,049 signals. These cases
exercise strides around 8 and 16 KiB, where the [M1 transfer group
experiment](../fft/m1/groups.md) found large layout effects. Compare the
same width across builds since small stride changes also affect cache
behaviour. These are bounded CPU controls. For the manuscript's full
256³ and 512³ measurements use the [M1 runner](../layout/study/README.md).

Real input is Float32 with packed Complex64 output. The real inverse
consumes the spectrum. Complex passes work in place on interleaved
Float32 pairs. Each visit times one batch per direction after planning
and preallocation. Resetting complex inputs and checking the entire
forward and inverse outputs happen outside timing. The reference uses
the separate pair-based `FftPlan` with Float64 arithmetic, and inverse
results are compared to the original samples. Require finite relative
L2 error below 2e-5, zero timed allocations and repeatable output bits
within a build. The dense and independent Z outputs must agree exactly
in that build. Different builds can use different decompositions.
Record output fingerprints, scratch and maximum errors per profile.
The common scratch and fingerprint columns are blank where they differ.
Scratch reports the plan query per direction plus the real forward row
where applicable. The two directions reuse a buffer sized for the larger
query. Check `raw.csv` for per-visit errors and `summary.csv` for
`<profile>_max_relative_l2`, `<profile>_scratch_bytes` and timings.
Throughput counts logical samples in the table for either direction.
