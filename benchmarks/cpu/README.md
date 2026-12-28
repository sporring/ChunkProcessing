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

The default measures three independent release builds of the numerical
core without FFT or I/O.

| Profile | Configuration | Question |
|---|---|---|
| portable | Default compiler target, dispatch disabled | What does LLVM generate on the baseline? |
| shipping | Same target, normal Cargo features | What does a locally built generic library deliver? |
| native | Dispatch disabled, `-Ctarget-cpu=native` | How much does whole-machine tuning change? |

Shipping refers to the current source configuration. These timings do
not include interop. Keep the executables on their build machine. Run
natively, especially on Apple Silicon.

- `--quick` checks the setup with one launch per build.
- `--portable-only` runs only the baseline with dispatch disabled.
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
  adds just one shape.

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
Reject differing case sets or result fingerprints before summarizing.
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
clipped edges. There are 38 default cases and 102 with the full sweep.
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

## Evidence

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
