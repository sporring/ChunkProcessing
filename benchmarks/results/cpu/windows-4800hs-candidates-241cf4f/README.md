# Ryzen 7 4800HS candidate results for M1

**Start with the Y and Z axis loops, longer X passes, 3D Sobel and typed
fixed convolution.** The Ryzen confirms the opportunities seen in the
[Intel filters](../../../cpu/INTEL_FILTERS_HANDOVER.md) and
[candidate sweep](../../../cpu/INTEL_CANDIDATES_HANDOVER.md). These are
compiler experiments. A guarded implementation still needs its own paired
measurement, including fallback, tails, boundaries and split owners.

## Selected results

Median milliseconds per call across six fresh processes. Ratios are
medians of paired process ratios. The minimum is the smallest of the six
shipping/FMA ratios. The last column holds AVX2 targeting fixed and
compares FMA disabled with FMA enabled. Volume is 9 × 64 × 129. Axis
tests on the volume process all nine planes in sequence. Matrix tests use one
symmetric 3 × 3 matrix per sample.

| Case | Shipping ms | AVX + FMA ms | Speedup | Minimum | AVX2 control |
|---|---:|---:|---:|---:|---:|
| Y, nine taps, 512² | 5.941 | 0.215 | 27.70× | 14.72× | 26.26× |
| X, nine taps, 512² | 5.802 | 0.233 | 24.86× | 13.18× | 25.53× |
| Z, nine taps, volume | 1.230 | 0.062 | 20.47× | 14.10× | 20.81× |
| First Y difference, 512² | 1.891 | 0.110 | 17.24× | 15.58× | 16.29× |
| Sobel, volume | 7.400 | 0.661 | 11.23× | 11.10× | 10.92× |
| UInt16 convolution, 512² | 6.303 | 0.569 | 11.08× | 10.97× | 11.65× |
| Int32 convolution, 512² | 6.629 | 0.822 | 8.07× | 8.01× | 7.54× |
| Float64 convolution, 512² | 5.873 | 0.575 | 10.25× | 9.93× | 10.13× |
| Default Gaussian, 512² | 7.334 | 0.805 | 9.11× | 9.03× | 8.73× |
| Hessian field, 512² | 3.141 | 0.310 | 10.12× | 9.82× | 10.70× |
| Integrated tensor, 512² | 18.614 | 4.311 | 4.31× | 4.22× | 4.63× |
| Harris, 512² | 1.807 | 0.253 | 7.13× | 6.37× | 7.30× |

## Interpretation

- Preserve the already guarded three-tap X route (0.99× at 512²).
  Check shared blocks in [axis.rs](../../../../crates/chunkprocessing/src/convolution/axis.rs)
  before specializing derivatives. Plane Sobel gained only 1.08× with
  AVX2 held fixed. The volume function went from 168 static calls to
  `fmaf` to 42 packed and 168 scalar fused instruction sites.
- The typed convolution loops showed the same pattern as Intel. UInt16,
  Int32 and Float64 went from 64, 46 and 36 library calls respectively
  to 13, 25 and 45 packed sites, with scalar tails. Keep accumulator widths,
  reversed tap order, ties-to-even and saturation unchanged.
- Keep both Gaussian arithmetic profiles and both execution routes.
  At 512², changing only the Float64 pass order changed 56,627 output
  bit patterns. Changing to Float32 at equal support and ZYX order changed
  204,907. Whole-window and dense default outputs matched. The volume
  took 0.744 and 0.431 ms respectively with FMA, each using 66,048 bytes.
  Recheck integrated tensor after shared Gaussian work to avoid counting
  overlapping gains. It saved 14.3 ms per 512² image in this experiment.
- Harris deserves a separate trial. Tube scoring, eigenvalues and volume
  affine sampling gave 1.00×, 1.05× and 0.98× on the volume batch.

## Evidence and limits

Windows 11 x64, AC, Balanced, one worker, Rust 1.101.0 MSVC, revision
241cf4f. Only the two Python benchmark scripts had local changes at
measurement. No frequency or affinity lock. Six builds shared addresses
within each case. Each retained a first visit, warm-up and seven measured
visits per launch. Whole-build flags can affect unrelated loops. Runtime
dispatch remains available in the AVX2-only build.

Both sweeps passed full bitwise checks on all 27,216 timed batches.
All 84 case fingerprints, workspace sizes and allocation counts and bytes
matched the archived Intel summaries. Gaussian derivative calls allocated
twice (144 bytes) in 2D and three times (216 bytes) in 3D. All other
timed calls were allocation-free. The tensor volume needed 891,648 bytes
of caller workspace, or 1,320,960 with integration. No RSS or client
timings. Locked workspace tests passed separately.

| Study | Results | Details |
|---|---|---|
| Filters | [Summary](filters/summary.csv), [launches](filters/launches.csv), [raw](filters/raw.csv) | [Gaussian differences](filters/differences.csv), [host](filters/host.json), [assembly](filters/assembly.csv) |
| Candidates | [Summary](candidates/summary.csv), [launches](candidates/launches.csv), [raw](candidates/raw.csv) | [Host](candidates/host.json), [assembly](candidates/assembly.csv) |

[Assembly analysis](assembly.py) matches MSVC linker map addresses to
dumpbin output from the measured binaries. Counts are static sites between
function starts. Aliases can share an address. Indirect calls are excluded.
Do not sum aliases or interpret counts as execution frequencies.

## Reproduce

From the repository root in an x64 MSVC PowerShell environment with
Python 3.12 and Rust on PATH, use fresh target directories. This assumes
an AVX2 and FMA capable Windows processor. Keep native binaries local.

```powershell
python -B benchmarks/cpu/intel_filters/build.py --build-only
python -B benchmarks/cpu/intel_filters/build.py --link-only
python -B benchmarks/cpu/intel_candidates/study.py link
python -B benchmarks/cpu/intel_filters/run.py target/intel-filters/ryzen
python -B benchmarks/cpu/intel_candidates/study.py target/intel-candidates/ryzen
$out = New-Item -ItemType Directory target/ryzen-report
Copy-Item -Recurse target/intel-filters/ryzen "$out/filters"
Copy-Item -Recurse target/intel-candidates/ryzen "$out/candidates"
Copy-Item benchmarks/results/cpu/windows-4800hs-candidates-241cf4f/assembly.py $out
python -B "$out/assembly.py" (Get-Command dumpbin.exe).Source
cargo test --workspace --locked
```
