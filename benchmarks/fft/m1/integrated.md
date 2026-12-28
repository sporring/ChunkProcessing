# Strided FFTs in the M1 development build

28 December 2026. macOS 26.7.4 on Apple M1, rustc 1.100.1, release
profile, default target, RustFFT 6.4.1 and RealFFT 3.5.1. One worker,
AC power and Low Power Mode off. Local development build on 1177ceb2.
The [engine](../../../crates/chunkprocessing-fft/src/lib.rs) uses original
Rust butterflies. No additional external library or C++ code was added.

## Choosing the lengths

The [initial run](candidate-planes.csv) tried 64, 128, 256 and 512.
For independent planes of 4,099 signals, forward / inverse times in ms
were 0.527 / 0.521 at 64 and 1.157 / 1.168 at 128. The grouped RustFFT
controls took 0.513 / 0.514 and 1.037 / 1.040 respectively. Keep the two
short lengths on RustFFT. A separate [DFT diagnostic](phases.md) kept
1024 on RustFFT. The default specializes 256 and 512 on macOS arm64 with
NEON. The release library disassembly of both butterfly directions
contained four-lane `fadd.4s`, `fsub.4s` and `fmul.4s` instructions.

## Independent planes and slabs

[Final raw calls](integrated-planes.csv) compare the grouped RustFFT
transfer with the public `Plan::complex_1d_in_place` including validation.
Each block contains the indicated number of rows of complex samples
except for a possibly shorter final block. A row is one plane when
transforming Z. Each visit initializes both real and imaginary values,
times forward and normalized inverse separately and checks the full round
trip outside timing. The maximum relative L2 error was below 1.59e-7.
Timing excludes planning, buffer allocation, scheduling, I/O and interop.
RSS is the median of three process high-water marks from macOS wait4.
Each method runs in a fresh process for each launch. Launch 1 reverses
the order of launches 0 and 2. Take medians of visits 1–4 after warm-up
visit 0, then the median of those three medians.

| Length × signals | Rows per block | RustFFT forward / inverse (ms) | Plan forward / inverse (ms) | Scratch KiB before → after | RSS MiB before → after |
|---|---:|---:|---:|---:|---:|
| 256 × 33,024 | 1 | 21.36 / 21.30 | 20.20 / 20.29 | 34 → 32 | 70.17 → 70.02 |
| 512 × 131,584 | 1 | 251.63 / 252.89 | 204.68 / 204.43 | 68 → 64 | 524.61 → 524.45 |
| 512 × 4,099 | 17 | 5.41 / 5.85 | 4.06 / 4.19 | 68 → 64 | 18.48 → 18.31 |
| 512 × 4,099 | 512 | 4.93 / 4.89 | 3.75 / 3.71 | 68 → 64 | 17.97 → 17.80 |

The fallback cases at 64, 65, 128 and 1024 use the same RustFFT
algorithm as the control. They are in the CSV. The largest relative
difference was about 6% at 64 (0.525 vs 0.495 ms forward). The control
times the inner transfer directly. These runs cannot establish the cost
of the plan checks in isolation. Small RSS differences are also inconclusive.

## Dense real volumes through Python

Python 3.12.16 and NumPy 2.5.5. Use the same warm medians and
[manuscript fixture](../../layout/study/external_fft.py) as the
[earlier grouped build](native.csv). The [new measurements](integrated.csv)
are a separate campaign on the same host. Each row times a whole
Float32 cube with packed Complex64 output and normalized inverse.
Both paths reuse the plan and all caller buffers. Timings include
dispatch, the real row copy and any preservation work. For a consuming
inverse the additional forward to recover the spectrum for checking
is outside timing. Every round trip and the last complete spectrum per
launch were checked, the latter against a Float64 NumPy reference.
Maximum relative L2 errors were below 1.93e-7 forward and 2.98e-7 round
trip. The acceptance limit was 2e-5.

| Side | Build | Forward (ms) | Preserving inverse (ms) | Consuming inverse (ms) |
|---|---|---:|---:|---:|
| 256 | Grouped RustFFT | 54.82 | 57.86 | 54.57 |
| 256 | Integrated | 42.58 | 45.08 | 42.43 |
| 512 | Grouped RustFFT | 470.42 | 493.91 | 471.14 |
| 512 | Integrated | 400.76 | 424.44 | 403.42 |

Forward is taken from the preserving pair. Forward plus preserving
inverse time fell by 22% at 256³ and 14% at 512³. The
[previous public SciPy control](README.md#warm-times) at 512³ was
347.92 / 479.66 ms. SciPy had the faster forward and ChunkProcessing
the faster inverse. The paired totals differ by less than 1%, across
different runs and output allocation conventions.

The 512³ forward needs 66 KiB of caller workspace including the X row.
The consuming inverse needs 64 KiB. Preserving the input also requires
514 MiB for one writable packed spectrum. At 256³ the corresponding
amounts are 33 KiB, 32 KiB and 64.5 MiB. Plan creation allocates the
rotation coefficients once (2,040 or 4,080 bytes of payload at 256 or
512 respectively). Equal Y and Z lengths share them. No extra image
storage or execution-time allocations are needed by the specialization.

## Reproduction

Use macOS arm64 with AC power and Low Power Mode disabled, a checkout
containing commit 1177ceb2, stable Rust, Python 3.12 and NumPy 2.
From the repository root run the following with a fresh target directory.

```sh
base="$(mktemp -d)"
cargo build --locked --release -p chunkprocessing-ffi --target-dir "$base/build"
export PYTHONPATH="$PWD/bindings/python"
export CHUNKPROCESSING_LIB="$base/build/release/libchunkprocessing_ffi.dylib"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python3 -B benchmarks/fft/phases.py "$base/build/release" "$base/planes" integrated
python3 -B benchmarks/fft/controls.py --native-only "$base/volume"
echo "$base"
```

See [build checksum and repeated power readings](integrated.json).
The current commands generate `planes/slabs.csv` and `volume/calls.csv`.
The historical candidate also enabled lengths 64 and 128 in
`Axis::new`. The current commands exercise the final dispatch.
These measurements do not establish performance on other processors.

## Follow-up controls

The [manuscript supplement with ITK](report/itk/README.md) uses the paper's separate
Python and .NET measurement protocols. The [CPU sweep](cpu-sweep.csv)
isolates shorter passes and storage layouts. It uses four launches per
profile and seven retained batches after first and warm-up visits. Its
XYZ case is a rectangular volume. Keep its timings separate from the
manuscript cubes.

The sweep found an M1 exception. For 512 independently allocated planes
with 2,047 complex values per plane, the default forward and inverse
took 4.14 and 4.04 ms versus 2.93 and 2.67 ms with grouped RustFFT.
A dedicated FFT sweep showed the same direction. The [fixed-address
experiment](groups.md) isolated the effects of transfer grouping and
row placement. After tuning the one-axis plan, the [new CPU sweep](cpu-grouped.csv)
measured 2.67 and 2.59 ms for this case. The volume policy and the
measurements in the manuscript supplement are unchanged.
