# Whole-array filters on Apple M1

One caller on macOS arm64, Rust 1.100.1 release defaults, NumPy 2.5.5,
SciPy 1.18.1, 64 × 96 × 128 ZYX arrays. Measured on 20 December 2026
with local changes based on 81f978d. Times in milliseconds include the
NumPy binding. First call shown separately, then the median of seven
warm calls, alternating which implementation runs first. Verify both
complete outputs on the first and last iteration. The first call per case
can reuse pages and a library already loaded in earlier cases.

| Filter | Native first | Native warm | SciPy first | SciPy warm | Warm speedup | Native pixel scratch |
|---|---:|---:|---:|---:|---:|---:|
| Upper median 2³ | 48.293 | 44.612 | 66.143 | 60.321 | 1.35× | 16 B |
| Maximum, seven-point cross | 0.573 | 0.580 | 22.506 | 22.352 | 38.54× | 0 |
| Opening, seven-point cross | 1.065 | 1.108 | 40.953 | 41.027 | 37.03× | 72 KiB |
| Gaussian reflect | 4.061 | 4.049 | 10.997 | 11.098 | 2.74× | 48 KiB |
| Gaussian nearest | 4.193 | 4.147 | 11.242 | 11.133 | 2.68× | 48 KiB |
| Gaussian constant zero | 4.034 | 4.062 | 11.434 | 11.547 | 2.84× | 48 KiB |
| Reflected Sobel magnitude | 20.371 | 19.788 | 28.033 | 27.254 | 1.38× | 0 |

UInt16 input and output except Float32 Sobel. All Gaussian cases use three
separable order-zero passes with sigma one, radius four and typed stores.
The Sobel comparison uses SciPy directional filters with a reusable 3 MiB
direction buffer and in-place NumPy arithmetic. Native Sobel evaluates
typed directions at each pixel. Neither route allocates the destination
inside the timer. Both use an explicit output array. Reuse prepared
footprint plans and typed scratch for ChunkProcessing and pass the footprint
to SciPy each time. Gaussian coefficients are planned on every call.
Scratch counts exclude input and output, plan offsets, row descriptors,
cache keys, taps and fixed stack accumulators. RSS and allocation counts
were not measured.

The sparse cross uses the center and six face neighbors. Its speedups
are specific to that footprint and the local SciPy implementation.
These measurements do not establish end-to-end speedups in qim3d or
performance on other processors.

## Reproduce

Set CHUNKPROCESSING_LIB to the matching release library and run from
the repository root with NumPy and SciPy installed.

```sh
cargo build --release --locked -p chunkprocessing-ffi
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -B reference/qim3d/array_filters.py
python -B benchmarks/array_filters.py
```

The [optional comparison](../reference/qim3d/array_filters.py) passed
9,149 cases spanning the five boundary modes, singleton axes, wide and
shifted asymmetric footprints, eight numeric types and masks where
applicable. All tested neighborhood, Sobel and integer Gaussian results
matched. Maximum absolute floating Gaussian error was 5.56e-17 or less.
Keep the [specified tolerances and eligibility limits](../spec/operations/array-filters.md)
for other samples and platforms.
