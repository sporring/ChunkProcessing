# Ryzen 7 4800HS portable Z groups

**Test eight signals at length 512 on Linux EPYC before changing any shared
default.** On this Windows machine, eight beat the default 16 in all 64
paired process medians across four widths, two layouts and two directions.
No production changes were made.

## 512 points and 4,099 signals

Ranges span four process medians. Speedup is default time divided by method
time. The same 68 KiB reservation supplied 20, 36 and 68 KiB active slices
for groups of 4, 8 and 16. Both plans queried 512 complex scratch elements
(4 KiB) beyond the staging area.

| Layout and direction | Group | ms (range) | Speedup (range) | M samples/s |
|---|---:|---:|---:|---:|
| dense forward | default | 15.34 (15.19 to 17.49) | 1.00 (1.00 to 1.00) | 136.8 |
| dense forward | 4 | 5.95 (5.56 to 7.11) | 2.58 (2.46 to 2.73) | 352.9 |
| dense forward | 8 | 7.34 (7.04 to 8.67) | 2.09 (2.02 to 2.16) | 286.1 |
| dense forward | 16 | 15.50 (15.31 to 16.99) | 1.00 (0.98 to 1.03) | 135.4 |
| dense inverse | default | 15.33 (15.30 to 15.37) | 1.00 (1.00 to 1.00) | 136.9 |
| dense inverse | 4 | 5.79 (5.72 to 5.89) | 2.65 (2.61 to 2.68) | 362.8 |
| dense inverse | 8 | 7.47 (7.11 to 7.78) | 2.05 (1.97 to 2.16) | 280.8 |
| dense inverse | 16 | 15.53 (15.27 to 15.72) | 0.99 (0.98 to 1.00) | 135.1 |
| planes forward | default | 15.42 (15.35 to 15.71) | 1.00 (1.00 to 1.00) | 136.1 |
| planes forward | 4 | 9.08 (8.84 to 9.48) | 1.70 (1.66 to 1.74) | 231.0 |
| planes forward | 8 | 8.07 (7.81 to 8.43) | 1.91 (1.86 to 1.97) | 260.1 |
| planes forward | 16 | 15.55 (15.35 to 15.86) | 0.99 (0.98 to 1.00) | 134.9 |
| planes inverse | default | 15.52 (15.48 to 15.62) | 1.00 (1.00 to 1.00) | 135.2 |
| planes inverse | 4 | 9.13 (8.97 to 9.35) | 1.70 (1.67 to 1.73) | 229.9 |
| planes inverse | 8 | 8.05 (7.85 to 8.48) | 1.92 (1.84 to 1.98) | 260.7 |
| planes inverse | 16 | 15.60 (15.47 to 15.90) | 0.99 (0.98 to 1.01) | 134.5 |

## Interpretation

- Dense forward transfer alone fell from 12.78 to 4.75 ms with eight.
  Separate planes fell from 13.11 to 5.72 ms. Pre-gathered forward FFT
  took 4.19 and 4.20 ms. Inverse showed the same pattern. This isolates
  a transfer penalty. A 4,096-byte pitch between staged signals is
  consistent with cache conflicts, but we did not measure hardware counters.
- Four was fastest for dense widths 2,047, 2,049 and 4,099. At 2,048
  its forward time rose to 8.99 ms against 8.15 default and 7.35 with
  eight. Dense rows there are 16 KiB apart. Eight also beat four on
  separate planes at every tested 512-point width. Forced 16 reproduced
  default full timings within 1.6% by median paired ratio.
- At length 1,024 the default already uses eight. Forcing 16 increased
  dense forward time from 15.38 to 31.37 ms. At length 256 reducing 16
  to eight slowed plane forward from 3.22 to 3.75 ms. These controls
  argue against a blanket change across lengths.
- At 512 × 512 × 16 the XYZ proxy improved from 31.69 to 24.68 ms
  forward and 34.18 to 27.58 ms inverse with eight. This measures a
  composed workload, not an altered production binary.
- All 8,928 timed calls reported zero allocations and zero differing
  float components. Maximum relative L2 was 2.59e-7 or less. All 26
  overlapping full and XYZ fingerprints matched the shipping results
  in the [earlier sweep](../../windows-4800hs-fbcd91e/20261228T144050760169Z/summary.csv).

## Reproduce from the repository root

On AC power with Python 3.10+ and stable Rust MSVC on PATH, run

```powershell
python -B benchmarks/cpu/z_groups.py
```

This host used the existing local toolchain. From a fresh PowerShell session run

```powershell
$base=(Resolve-Path target/cpu-probe/tools).Path
$env:CARGO_HOME="$base\cargo"
$env:RUSTUP_HOME="$base\rustup"
$env:Path="$base\cargo\bin;$base\python;$env:Path"
$env:CARGO_PROFILE_RELEASE_STRIP='none'
$env:CARGO_ENCODED_RUSTFLAGS=''
python -B benchmarks/cpu/z_groups.py
```

The two benchmark files [z_groups.py](../../../../cpu/z_groups.py) and
[z_groups.rs](../../../../cpu/z_groups.rs) were the only source additions
to d516d7a, hence the dirty flag. Cargo built the locked shipping libraries
with FFT enabled. The standalone driver links those exact artifacts.
See [host.json](host.json) for versions, flags, source hashes and launch times.

## Reading the files

- [raw.csv](raw.csv) records launches 0–3. Visit 0 is the first timed
  visit after reference setup, 1 is warm-up and 2–8 are samples. Order
  rotates by launch and visit within each layout and direction. Method 0
  calls the original gather. Other methods force the indicated maximum
  group, then use complete smaller groups down to single signals.
- [summary.csv](summary.csv) gives the median and range of four process
  medians in ms. Ratios divide default by candidate within each process
  before taking the median and range. Throughput counts millions of complex
  samples per second for Z and real spatial samples for XYZ.
- Each length and width shares one RustFFT plan per direction and one
  scratch base. Variants reuse input and output addresses within a test.
  Active bytes include the signal staging area and `extra` RustFFT complex
  elements. Reserved bytes describe the shared complex vector. XYZ includes
  a separate 64-byte real row in forward active bytes. Its workspace must
  also fit XY, which uses eight signals at width nine.
- Full includes inverse scaling. Transfer substitutes an observable identity
  for RustFFT and retains inverse scaling. FFT processes a pre-gathered
  contiguous volume in batches with normalization outside timing. The packed
  volume is input storage, separate from the work buffer. These controls
  have different cache reuse and their times cannot be added to predict full.
- XYZ uses the public real plan per 512 × 16 XY plane and varies only
  the final forward or initial inverse Z pass across 4,608 packed columns.
  It includes per-plane API overhead. It is a proxy for the public 3D plan.
- Setup, resets, validation and CSV writes are untimed. Forward checks
  use the independent Float64 reference, inverse checks the original input
  using the same default spectrum for every method. Transfer checks the
  expected identity or scaled identity. `diff` counts differing Float32 bit
  patterns against the default or transfer expectation. Hashes also check
  repeatability across layouts, methods and launches.
