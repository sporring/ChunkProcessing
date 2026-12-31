# CPU probe

For the archived Intel Mac fixed convolution investigation, see the
[measurements, assembly and reproduction commands](https://github.com/sporring/ChunkProcessing/blob/084a587/benchmarks/results/cpu/intel-fixed-b6d84e4/README.md).

The Intel Mac handovers cover [Gaussian smoothing and axis passes](INTEL_FILTERS_HANDOVER.md)
and [derivatives, matrix operations, affine resampling and typed convolution](INTEL_CANDIDATES_HANDOVER.md).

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

For shared library timings see [native comparisons](NATIVE.md#commands).
For the Ryzen and Intel Mac convolution control see
[axis placement](NATIVE.md#axis-placement-experiment).

## Direct Rust 2D measurements

For a short visit to a host, run the matching command below from the
repository root on a clean checkout. This runs the full [planar
study](../layout/planar/README.md) for Rust alone, including all controls.
It requires Python 3.11+, NumPy and the Rust build tools above. If NumPy
is missing, `--setup` installs a wheel into `target/planar-python`.
Use an interpreter with compatible wheels. Prefer Python 3.12 on older
Intel Macs. Connect AC power, disable battery saving and pause other jobs.

```sh
py -3 -B benchmarks/cpu/planar.py --setup --store 4800hs
python3 -B benchmarks/cpu/planar.py --setup --store epyc7643
python3 -B benchmarks/cpu/planar.py --setup --store i5-5287u
```

The command verifies all output files and replays the summaries. Keep
the full ZIP in `target/planar-study`. The smaller, shareable set goes
under `benchmarks/results/cpu/<os>-<cpu>-planar-<revision>/<UTC>`.
Review the printed Git commands and run them on the host if desired.
The runner never stages or pushes files. Omit `--store` for local use.
This supplements the CPU probe, which measures a different set of kernels.

The default measures three independent release builds of the numerical
core including FFTs. Storage and interop are outside the probe.

| Profile | Configuration | Question |
|---|---|---|
| portable | Default compiler target, dispatch disabled | What does LLVM generate on the baseline? |
| shipping | Same target, normal Cargo features | What does a locally built generic library deliver? |
| native | Dispatch disabled, `-Ctarget-cpu=native` | How much does whole-machine tuning change? |

These three profiles time Rust calls directly. In the ordinary probe,
shipping uses the [current target defaults](../../notes/CPU.md#default-image-kernels-by-build-target).
The isolation and native comparisons preserve their historical baselines.
Keep the executables on their build machine. Run natively, especially
on Apple Silicon.

- `--fft-only` selects the [FFT cases](#fft-protocol) on all three platforms.
- `--quick` checks the setup with one launch per build.
- `--portable-only` runs only the baseline with dispatch disabled.
- `--isolate-images --sweep` runs the [independent x86-64 trials](ISOLATION.md)
  and repeats the key comparisons with shared buffers.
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

## Comparing Rust toolchains

For a Rust or LLVM upgrade, run the [stored sweep](#saving-results-on-the-checked-out-branch)
twice on the same machine and clean source revision. Select the previous
toolchain for one run and the candidate for the other. Keep flags,
power settings and scheduling the same. Check the Rust and LLVM versions
in each `host.json` and preserve both timestamped directories.

Compare `shipping_ns` for matching cases across runs. Check process
ranges, the copy control and the portable and native profiles for drift.
Verify fingerprints, FFT accuracy, allocations and scratch independently
of timing. Repeat any apparent regression with alternating build order.
Follow the [compiler tuning policy](../../notes/CPU.md#compiler-tuning-policy)
before changing a kernel.

On Intel macOS, compare `axis_fma_f32` below width 512 separately from
widths 512 and above. Keep `axis3_fma_f32` as a control. The
[v0.2.0 development measurements](https://github.com/sporring/ChunkProcessing/blob/084a587/benchmarks/results/cpu/defaults-ad16c33.md#intel-mac)
show why a single median across widths can hide a regression.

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
Six cases measure `byte_count` and `packed_count` at three sizes on previously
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

Use [isolated trials](ISOLATION.md#commands) to measure one change at a time.
The following commands exercise the combined comparison.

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
change stops the run. To repeat inspection on Linux or Intel macOS, supply the
timestamped run directory containing `host.json` while the matching
executables are still in the build cache.

    python3 -B benchmarks/cpu/inspect_fma.py path/to/run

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

See the [current M1 and Linux planar measurements](../layout/planar/cross-platform.tex)
and [CPU decisions](CPU_REVIEW.md). Earlier platform studies remain in
[Git history](https://github.com/sporring/ChunkProcessing/tree/084a587/benchmarks/results/cpu).
Windows and Intel macOS still need a sweep with the current numerical code.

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
[Ryzen study](https://github.com/sporring/ChunkProcessing/blob/084a587/benchmarks/results/cpu/windows-4800hs-groups-d516d7a/20261228T151119Z/README.md).
Check all 8,928 visits before accepting the summary. Compare full forward
and inverse calls on dense and separate planes at fixed length. Use the
transfer and pre-gathered controls to interpret those times. The composed
XYZ case measures an XY plan plus a variable Z pass. Confirm any candidate
in the public plan before adoption.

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
[NEON implementation](../../notes/CPU.md#fft-plans) at strided lengths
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
experiment](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/fft/m1/groups.md) found large layout effects. Compare the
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
