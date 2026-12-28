# Strided FFT experiments on Apple M1

These experiments preceded [integration of the internal FFT crate](integrated.md).
Library paths described below refer to the measured build.

28 December 2026. macOS 26.7.4 arm64, rustc 1.100.1, RustFFT 6.4.1,
RealFFT 3.5.1, default target, optimized build, one worker. AC power
and Low Power Mode off were [checked](power.json) before and after each process.
These isolated Rust experiments use the original traversal from
`1177ceb2` and the working tree's new traversal. The driver uses the pinned
original gather and the grouped RustFFT traversal.
The executable uses the release build's own FFT libraries. These
measurements are separate from the manuscript and any public packages.

## Full real FFT

[Raw calls](phases.csv) include a warm-up (visit 0) and four measured
visits per method per launch. Three processes each ran all methods.
After warm-up the first method rotates by launch and visit. Report the
median of the three within-launch medians. An individual sample is a
complete forward or preserving inverse of a Float32 cube with packed
Complex64 output, X contiguous. Timing includes the real-row copy,
strided passes, inverse staging and normalization, excluding planning,
allocation and checks. All methods use the same RealFFT X pass.
The input follows the [manuscript generator](../../layout/study/external_fft.py).

| Method | 256³ forward / inverse (ms) | 512³ forward / inverse (ms) | Scratch at 512³ (KiB) |
|---|---:|---:|---:|
| Original | 70.06 / 72.01 | 595.01 / 618.58 | 38 |
| Grouped | 54.29 / 56.37 | 470.39 / 486.77 | 70 |
| Fused | 54.07 / 56.61 | 468.59 / 544.52 | 70 |
| Lanes | 45.22 / 47.33 | 485.05 / 502.42 | 26 |
| Blocked | 42.69 / 44.74 | 397.30 / 415.58 | 74 |

Scratch in this table is the required reusable row and FFT workspace
for 512³. All methods also use one 514 MiB writable spectrum for a
preserving inverse (64.5 MiB at 256³). The prototypes additionally
store 4,080 bytes of rotation factors in the 512-point plan. The
harness allocates for the largest method and retains an extra validation
spectrum. Its peak RSS is unsuitable for comparing the methods.

- **Original** gathers up to eight signals using a runtime loop bound.
- **Grouped** specializes transfers for 16, 8, 4 and 1 signal. It uses
  up to 16 for lengths 16–512 and up to eight otherwise. Columns stay
  contiguous in scratch, as required by RustFFT. No padding or physical
  layout change is needed. This is the library path at the two cube sizes.
- **Fused** forces the first strided inverse pass to gather from read-only
  input and scatter directly into writable storage. It skips a full
  memory traversal. At 512³ the strided writes into a separate buffer
  cost more than the copy saved. The library uses the copy for wide
  strides and limits fusion to short strides at lengths 512–1024.
- **Lanes** implements a radix-4 decimation-in-frequency FFT, finishing
  with radix two when needed. Each SIMD vector processes four independent
  signals. The real and imaginary lanes separate only in scratch.
- **Blocked** gathers four such vectors together for the Z pass, keeping
  the four-signal pass on Y, where 129 and 257 columns leave a single
  RustFFT tail. The assembly of the butterfly contains four-wide NEON
  adds, subtracts and multiplies. These two alternatives are experimental
  dense kernels in [lanes.rs](../lanes.rs), outside the library.
  A scalar Rust version is available when NEON is absent. Test other
  sizes, slab layouts, CPU targets and the allocating and consuming
  binding paths before considering deployment.

All methods check the full forward spectrum against the original and the
round trip against the source. The grouped and fused methods had zero
forward difference on these fixtures. The maximum relative L2 error
across all round trips was below 3e-7. The [direct Float64 DFT
check](dft.txt) also exercises four complex signals at every power of
two from 4 to 1024. The prototype passed the specified normalized
error and relative L2 checks. At 1024 an additional unnormalized
per-bin diagnostic reached 1.125e-5 for error divided by one plus
reference magnitude, slightly over 1e-5. The stricter diagnostic passed
through 512. The 1024 case remains recorded and the prototype is
excluded from production.

## Final native binding check

The [Python calls](native.csv) used the final locally built development
library with SHA-256
`2ab12d9711ec39380efe3c9c44ee511c95ae6599a883ff534b08cf50da1863b0`.
Use the same medians as above. Each method and shape ran in three
fresh processes. Python 3.12.16 and NumPy 2.5.5 checked every
reconstruction and compared the last full spectrum in each process
against a Float64 NumPy FFT. The consuming case recomputes that
spectrum outside timing. The maximum relative L2 errors were below
1.88e-7 forward and 2.79e-7 round trip. The SIMD experiment is absent
from this binary.

| Side | Forward before preserving inverse (ms) | Preserving inverse (ms) | Consuming inverse (ms) |
|---|---:|---:|---:|
| 256 | 54.82 | 57.86 | 54.57 |
| 512 | 470.42 | 493.91 | 471.14 |

## StackProcessing controls

[Raw isolated pass measurements](slabs.csv) use the same aggregation
with one fresh process per configuration, reversing order on launch 1.
For the Z pass, each independent allocation holds the listed number of
consecutive rows of complex samples. Each visit starts with deterministic
nonzero real and imaginary components and checks the full round trip.
RSS is the process high-water mark from macOS wait4, in bytes in the CSV.
Execution excludes host scheduling, interop, input generation and checks.

| Length × signals | Planes per allocation | Original forward / inverse (ms) | Grouped forward / inverse (ms) | Peak RSS before → after (MiB) |
|---|---:|---:|---:|---:|
| 256 × 33,024 | 1 | 36.03 / 36.13 | 21.27 / 21.18 | 70.13 → 70.14 |
| 512 × 131,584 | 1 | 314.81 / 316.04 | 249.51 / 250.52 | 524.53 → 524.56 |
| 512 × 4,099 | 17 | 6.80 / 6.69 | 5.45 / 5.28 | 18.42 → 18.45 |
| 1024 × 4,099 | 1 | 20.10 / 20.35 | 17.96 / 18.34 | 50.14 → 50.14 |
| 65 × 1,031 | 7 | 0.203 / 0.202 | 0.183 / 0.186 | 2.41 → 2.41 |

An [earlier four-signal control](long-axis.csv) at 1024 × 4099
regressed from 19.64 to 24.50 ms forward. The eight-signal version
above keeps the original 72 KiB scratch at this depth. At depth 512,
scratch increases from 36 to 68 KiB for 16 signals.

The copy and fused rows isolate the preserving Y inverse of a packed
XY plane. For lengths 128, 256, 512, 1024 and 2048 respectively, the
copy/fused medians in ms were 0.017/0.016, 0.077/0.087, 0.345/0.326,
1.529/1.402 and 6.542/7.488. The tuning interval is provisional.
The test did not sweep every length or stride.

## Reproduction

Use macOS on AC power with Low Power Mode disabled, a checkout with
the baseline commit available, Python with NumPy and stable Rust.
Run from the root with a fresh build directory. The opt-in experiment
does not require MATLAB, SciPy, .NET or a manuscript checkout.

```sh
base="$(mktemp -d)"
cargo build --locked --release -p chunkprocessing-ffi --target-dir "$base/build"
python3 -B benchmarks/fft/phases.py "$base/build/release" "$base/volumes"
python3 -B benchmarks/fft/phases.py "$base/build/release" "$base/planes" slabs
export PYTHONPATH="$PWD/bindings/python"
export CHUNKPROCESSING_LIB="$base/build/release/libchunkprocessing_ffi.dylib"
python3 -B benchmarks/fft/controls.py --native-only "$base/native"
echo "$base"
```

Append one or more power-of-two sides instead of `slabs` for a short
one-launch diagnostic. Use the default sizes for the recorded comparison.
For a portable arithmetic check on Apple Silicon use
`python3 -B benchmarks/fft/phases.py "$base/build/release" "$base/portable" --portable 32 64`.
The outputs include the compiled harness, assembly, power readings and
per-visit measurements. The traversal and kernels were written here.
The [DUCC FFT implementation in SciPy](https://pypi.org/project/scipy/1.18.1/#files)
motivated the comparisons of simultaneous transforms and memory access.
