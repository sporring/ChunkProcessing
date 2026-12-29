# Apple M1 manuscript refresh

Run from the ChunkProcessing root. A collection tests the current numerical
source, including local edits. The target release is v0.2.0. Development
results carry their own revision and source fingerprint.

    sh benchmarks/layout/study/m1.sh --tool rust

For the direct Rust rows in the resident FFT and binding tables alone run

    sh benchmarks/layout/study/m1.sh --direct-only

This standalone supplement requires native arm64 Python with NumPy, Rust
with Cargo and the development checkout beside ChunkProcessingReport.
It needs no installed ChunkProcessing bindings or other benchmark tools.
Allow a few minutes on AC with Low Power Mode disabled and 12 GiB free disk.
The [protocol](external.md#direct-rust-supplement) includes fresh planning
and temporary storage for each FFT direction, with a separate prepared
control. The six binding-table cases use the archived fixture hashes.

Use `results/fft-resident.tex` and `results/public.tex` from the timestamped
`target/manuscript/` output. These are replacement fragments. The other
rows retain their original campaigns. See `results/DIRECT.md` and
`analysis/summary/direct-checks.csv`. Raw data live in `fft/` and `direct/`.
Run `python3 -B source/benchmarks/layout/study/evidence.py` from the
extracted archive to verify its checksums and reconstruct the summaries.

To refresh only the two FFT comparisons after an engine change run

    sh benchmarks/layout/study/m1.sh --fft-only

This supplement measures the direct Rust, prepared Rust and Python resident transforms at 256³ and
512³ and the two .NET spectral storage layouts at 512³. Use three
fresh processes per setting and four pairs per process as in the
original studies. Preserve the checks, peak RSS and native image checks.
By default only ChunkProcessing is timed. For matched ITK FFT rows add

    sh benchmarks/layout/study/m1.sh --fft-only --tool itk

This also builds the [ITK real FFT control](external.md#resident-itk-fft)
with CMake and an ITK build with ITKFFT and single-precision FFTW.
Set ITK_DIR if ITKConfig.cmake is outside the default Homebrew path.
The tables in `results/` retain existing
SciPy, MATLAB and morphology rows from the captured paper, so describe
comparisons as cross-campaign. The ZIP is a supplement to the main
campaign, with its own `analysis/summary/` and raw data. Regenerate it
with `python3 -B source/benchmarks/layout/study/fft_update.py` from
the extracted directory. Use `--smoke` for a reduced correctness check.

For the [matched SciPy and MATLAB comparisons](external.md), including
forward and inverse resident real FFTs at 256³ and 512³, use a matching
Rust campaign from the paper or refresh all three tools together.

    sh benchmarks/layout/study/m1.sh --tool scipy,matlab --reuse-rust ../ChunkProcessingReport/evidence/campaign.zip
    sh benchmarks/layout/study/m1.sh --tool rust,scipy,matlab

The first command requires an unchanged numerical and binding snapshot.
The second also reruns the Rust, Python and .NET study. Both retain ITK.
Results include the full matrix, memory, FFT and cost-estimate CSVs
under `analysis/summary/`. These commands leave the report unchanged.

New .NET measurements run with `DOTNET_TieredCompilation=0` for both
F# Interactive and FFT. The selected setting is recorded in `host.json`.
Keep cold visits separate from warm timings. Add `--tiered` for a separate
comparison with tiering enabled. Earlier study results retain their original
runtime settings. Compare like configurations before attributing changes
to a kernel. See the [managed timing policy](../../README.md#managed-timing-policy).

The wrapper keeps the Mac awake. Connect power, disable Low Power Mode
and leave the machine otherwise idle. It uses the project-local
`target/manuscript-tools/{rust,venv}` if present, falling back to PATH.
To choose an activated environment directly use
`python3 -B benchmarks/layout/study/run.py --tool rust`.
Allow about 20–30 minutes and 12 GiB free disk space on the 16 GiB M1.
Large scratch files disappear after normal exit. Each start creates
`target/manuscript/<UTC>-measurement/` and a sibling ZIP. To follow
progress, use `tail -f` on the printed directory's `console.log`.
After interruption start again. The runner keeps previous observations
separate so it cannot silently combine builds or power sessions.

## Prerequisites

* Native Apple M1 macOS, Git history including `4811834`, Xcode command
  line tools, Cargo and Rust (original rustc 1.100.1, default target),
  .NET 10 SDK with F# Interactive and the locked Cargo dependencies.
* Python 3.11 or later with assertions enabled. The archived runs used
  Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1 and tifffile 2026.12.12.
  The new fixture digests must match even if reader versions differ.
* The current `../ChunkProcessingReport` checkout with `main.tex`,
  `results/`, `evidence/generate-v010.py` and its license. A changed manuscript
  structure requires review of the line index in `evidence.py`.
* The original bone and fly TIFFs in `../qim3d/qim3d/examples/`.
  Place the [EMD-5880 map](https://ftp.ebi.ac.uk/pub/databases/emdb/structures/EMD-5880/map/emd_5880.map.gz)
  at `benchmarks/layout/build/release/emd_5880.map.gz` or use `--emd PATH`.
  The script checks the compressed and decoded hashes.

## Options

| Selection | Fresh measurements |
|---|---|
| `--tool rust` (default) | 385 primary launches including .NET FFT, separate traversal experiments and 33 repeat records including Python and .NET, plus six direct Rust processes and 18 resident FFT launches |
| `--tool python` | Python and the paired small NumPy/SciPy calls |
| `--tool dotnet` | Public volume and plane calls, private labelling diagnostic and FFT |
| `--tool scipy` or `--tool numpy` | Both array libraries, including Python in the paired trials and resident FFT |
| `--tool itk` | ITK at one work unit, including resident FFT. Requires CMake, ITKFFT and FFTW float, set `ITK_DIR` to the directory containing ITKConfig.cmake |
| `--tool matlab` | MATLAB including resident FFT with Image Processing Toolbox. Set `MATLAB` to the executable if needed |
| `--tool all` | All primary and repeat records, including independent external runs |

Repeat the flag or separate tools by commas. `--preflight` checks prerequisites
without building the drivers. `--smoke` uses reduced sizes and repetitions for
diagnostics. `--replay` verifies the original AC data and rendering against the ten v0.1.0 fragment hashes in `v010-fragments.json`
without launching benchmarks. None of these modes yields fresh paper results.

For released bindings add `--packages /absolute/path/to/core-files --version 0.2.0`
after the release. Supply the trusted macOS ARM64 numerical wheel and the
core NuGet package alone. Verify registry hashes before use. The scripts
extract the platform files in isolation, record their hashes and verify
loaded images. Direct Rust measurements always use the local checkout.
Use `--tool python,dotnet` for a binding-only check. Each run compares
selected tools with the original AC archives, independent of previous runs.

## Acceptance contract

The AC [primary](../ac/README.md) and [repeat](../ac-repeat/README.md)
raw keys, repetitions, warm-up flags, fixtures, rotation and independent
oracles define coverage. Filter after scheduling. Never fill a selected
slot with an old time. Carry unselected observations forward explicitly.
Count the streaming FFT under dotnet and both alternating Python and NumPy/SciPy
public trials under one paired driver. Timing a subset changes intervening
work, cache and thermal history. Cross-campaign ratios are descriptive.

Require one worker, monitored AC and Low Power Mode off. Reject missing
data, nonzero exits, bad sample counts, mismatched numerical checks,
unverified binaries or incomplete coverage. Retain the logs even on failure.
Replay must reproduce all ten manuscript fragments byte for byte from the
original raw observations alone. Smoke runs cannot supply manuscript data.

## Reading a result

* Check `run.json` first. Only **complete** denotes a full collection of
  the selected tools. The unmodified source snapshot is under `source/`.
  See `status.txt`, `source.json`, `host.json`, `binaries.json`, the staged
  driver patch, `pmset.jsonl`, commands and console logs. Times are UTC.
* `raw/` and `repeat/` hold only the selected new runs. `analysis/provenance.csv`
  identifies each fresh or archived contribution to the combined tables.
  `analysis/checks.json` counts both. `analysis/review.json` flags issues for
  interpretation. Read `index.csv` by manuscript line and label, then
  `analysis/mapping.csv`, `analysis/claims.csv` and the referenced summaries.
  `results/` contains the regenerated fragments. `paper/results/` is the
  previous version. Recheck captions, axes, versions and comparative claims.
* From an extracted result directory, use Python 3.11 or later with
  `python3 -B source/benchmarks/layout/study/evidence.py` to validate hashes
  and reconstruct summaries and tables offline. Keep the whole directory.
  Large generated inputs and executable build trees are excluded.
* Rust includes development Python and .NET bindings by default, using the
  wheel module layout and direct references to the local managed assembly.
  The FFT also verifies its loaded image after the timer. The paired small
  Python calls rerun NumPy/SciPy. Larger external and small MATLAB and ITK
  times are retained unless selected. No published version is inferred.
* Current View and ViewMut spelling and checked PlaneWindow descriptors
  replace the earlier Rust signatures. Per-plane validation stays inside
  the measured call path. The historical median stays at 4811834. Timing
  and memory ratios across campaigns may reflect machine conditions.
* Development erosion uses reflected offsets and reverse pass order.
  Its ring needs two intermediate planes. Run `--tool all` for comparable
  erosion timings across Rust, ITK, MATLAB and SciPy. A subset records
  fresh timings and excludes incompatible archived erosion rows from the
  analysis. Check `analysis/review.json` before using the tables.
