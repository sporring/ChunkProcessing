# Guarded convolution and Sobel on Ryzen 7 4800HS

**Keep the guarded x86 paths.** The 3D Sobel slowdown reported on M1
did not recur here. The unsmoothed 512² tensor was flat (6.163 versus
6.162 ms). These Windows measurements cover the actual generic binaries
with runtime dispatch. They do not resolve the M1 result.

## Shipping against guarded

One worker, six process launches. Times are medians of process medians
in ms. The ratio and range use shipping time divided by guarded time
within each launch. Volume is 9 × 64 × 129. The portable column disables
all CPU dispatch, including earlier short-X and Float32 fixed guards.

| Case | Shipping | Guarded | Portable | Ratio (range) | Scratch bytes |
|---|---:|---:|---:|---:|---:|
| 512² Y, 3 taps | 1.957 | 0.116 | 2.032 | 16.96 (15.04–20.09) | 0 |
| 512² Y, 9 taps | 5.744 | 0.249 | 5.945 | 23.19 (20.91–26.89) | 0 |
| Volume Z, 9 taps | 1.273 | 0.055 | 1.275 | 23.30 (20.93–24.94) | 0 |
| 512² Gaussian | 7.305 | 0.882 | 7.333 | 8.29 (7.27–8.36) | 1,048,576 |
| 512² reflected Gaussian | 7.454 | 0.856 | 7.301 | 8.72 (8.55–8.79) | 1,048,576 |
| Volume Sobel | 7.552 | 0.715 | 7.668 | 10.57 (10.39–10.75) | 0 |
| 512² UInt16 | 6.483 | 0.588 | 6.476 | 11.06 (10.77–11.30) | 0 |
| 512² Int32 | 6.525 | 0.812 | 6.696 | 8.03 (7.91–8.15) | 0 |
| 512² Float64 | 5.773 | 0.609 | 5.742 | 9.47 (9.21–9.91) | 0 |
| 512² X, 3 taps | 0.062 | 0.063 | 1.784 | 0.98 (0.76–1.08) | 0 |
| 512² Float32 fixed | 0.154 | 0.169 | 5.378 | 0.96 (0.87–1.04) | 0 |

Three controls were slower in all six launches. Median time increased
about 0.8% for 128² short X, 0.4% for 128² Sobel and 1.6% for volume
Float32 fixed (0.1543 to 0.1566 ms). The latter had the same 44 packed
and 24 scalar FMA sites in both caller variants. Short X retained 57
packed and 11 scalar sites. Both 512² controls changed order between
launches. No evidence of lost FMA dispatch. Code layout and placement
effects remain unresolved. No tuning search or production changes.

## Verification

[Raw observations](raw.csv), [launch medians](launches.csv),
[all 54 cases](summary.csv), [build and host](host.json),
[linked instruction counts](assembly.csv).

- All 8,748 timed batches passed full bitwise checks. All 54 fingerprints
  matched Intel Mac final and both M1 runs. All six orders, matched call
  counts, first calls, warm-ups and seven samples were verified.
- Scratch and allocation counts matched across profiles. Only Gaussian
  derivatives allocated, twice in 2D (144 bytes) or three times in 3D
  (216 bytes). Scratch excludes inputs, output, stack and validation.
- The five independent guarded tests passed on each exact release library,
  including split owners, tails, physical borders, workspace and integer
  ties and saturation. The five dispatch-disabled test suites and the
  full locked workspace suite passed.
- MSVC linker maps and dumpbin showed packed FMA and no direct fma/fmaf
  calls in all eight audited guarded paths. The portable profile showed
  no fused sites. Counts are static, with identical code sometimes sharing
  an address. Native CPU features in host.json are diagnostic only.

## Reproduce

Start on AC (Balanced here), from the repository root with a fresh
`target/intel-guarded`, Python 3.12 and Rust MSVC on PATH. The checkout
was clean at 4f90f52. Only Windows benchmark plumbing changed locally.
The crates match 44f5c6d. The driver extracts 092ab2d for shipping.
Run in a Visual Studio developer PowerShell with dumpbin available.

```powershell
$p = 'benchmarks/cpu/intel_guarded'
$out = 'target/intel-guarded/ryzen'
python -B "$p/build.py" shipping guarded portable
python -B "$p/build.py" link
python -B "$p/run.py" $out
python -B "$p/run.py" $out --summary-only
python -B "$p/windows_assembly.py" $out (Get-Command dumpbin.exe).Source
python -B "$p/verify.py" $out
python -B "$p/check.py" $out
cargo test --locked -p chunkprocessing --no-default-features --test guarded_runs --test axis --test convolution --test generic_convolution --test gaussian
cargo test --workspace --locked
```
