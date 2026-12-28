# Separable Gaussian smoothing with reflection

These historical results precede uniform Float64 FMA. See the [updated Gaussian timings](WIDE.md) and [rounding differences](../spec/operations/gaussian-3d.md#evidence).

On Apple M1, a 64 × 96 × 128 UInt16 volume at σ = 1 took **6.62 ms** with the updated kernel, down from 14.92 ms with ChunkProcessing a782057. SciPy took 17.51 ms. The result matched SciPy exactly. These timings cover three successive one-dimensional filters in Z, Y, X order, with truncation to UInt16 after each pass. See the [numerical contract](../spec/operations/gaussian-3d.md). [Dense 3D convolution](CONVOLUTION.md) and [StackProcessing's zero-exterior XYZ passes](AXIS.md) have separate benchmarks.

## Full volume

All columns in milliseconds except ratios. Each Rust call includes Python binding validation, plan creation and filter execution. Both Rust builds use the same Python wrapper, input, output and scratch addresses. SciPy uses the same input and output buffers. The first timed candidate call follows an untimed correctness check. [Raw CSV](results/m1-gaussian.csv) includes both warm-ups and twelve timed samples for every route.

| Shape ZYX | σ | SciPy median | Rust a782057 median | Updated warm-up 1 | Updated median | Old / updated | SciPy / updated |
|---|---:|---:|---:|---:|---:|---:|---:|
| 64 × 96 × 128 | 0.5 | 12.441 | 9.046 | 4.351 | 4.351 | 2.08× | 2.86× |
| 64 × 96 × 128 | 1 | 17.512 | 14.924 | 6.566 | 6.624 | 2.25× | 2.64× |
| 64 × 96 × 128 | 1.5 | 19.193 | 21.722 | 9.184 | 9.226 | 2.35× | 2.08× |
| 64 × 96 × 128 | 2 | 21.699 | 29.586 | 12.002 | 11.700 | 2.53× | 1.85× |
| 64 × 96 × 128 | 3 | 27.119 | 56.737 | 19.130 | 18.966 | 2.99× | 1.43× |
| 31 × 65 × 97 | 1 | 3.105 | 3.976 | 1.982 | 1.843 | 2.16× | 1.68× |
| 128 × 256 × 256 | 1 | 227.323 | 147.929 | 71.808 | 72.439 | 2.04× | 3.14× |

A separate check through the public qim3d cd3c344 call with a fresh result and QIM3D_BACKEND=require took 6.68 ms at σ = 1 on the first shape. Direct SciPy took 17.64 ms. This checks integration overhead separately from the table. Both routes used the same seeded data, alternated order, discarded two warm-ups and matched the reference on all fourteen calls.

## Individual passes

Median milliseconds at σ = 1 with the other axes disabled on 64 × 96 × 128. A full call can reuse intermediate planes while they are in cache. Adding individual times gives a different workload.

| Axis | SciPy | Rust a782057 | Updated | Old / updated |
|---|---:|---:|---:|---:|
| Z | 8.457 | 3.933 | 2.508 | 1.57× |
| Y | 4.082 | 3.881 | 2.486 | 1.56× |
| X | 4.859 | 7.560 | 2.207 | 3.43× |

The [Rust loops](../crates/chunkprocessing/src/filters/gaussian/mod.rs) accumulate up to 64 independent samples along X for each pair of taps. Each lane keeps its original arithmetic order. The X pass handles the two borders together when they do not overlap. Overlapping borders retain repeated reflection, and fragmented X input retains its borrowed span traversal. At fixed voxel count the X-only improvement ranged from 4.76× at width 32 to 2.72× at width 1024.

Three active passes need two caller-owned XY planes, 48 KiB at 96 × 128 UInt16. Each block uses at most 512 bytes of Float64 accumulators. The [allocation check](../crates/chunkprocessing/tests/window_allocations.rs) covers dense and split input after planning. No padded row or assembled halo is allocated. The plan still stores the active coefficient vectors. Process RSS was not measured.

## Reproduce

Apple M1, macOS arm64, rustc 1.100.1, release defaults, NumPy 2.5.5 and SciPy 1.18.1. One caller, single-thread kernels. Compare two matching private ABI builds using the [driver](gaussian.py). Set baseline and candidate to separate native libraries built with `cargo build --release --locked -p chunkprocessing-ffi`. For the table use a782057 and this revision respectively.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -B benchmarks/gaussian.py "$baseline" "$candidate" > gaussian.csv
```

The driver generates full-range UInt16 data with default_rng(20261219), sets the first three samples to 0, 32767 and 65535, and verifies the entire destination against SciPy before and after timing. It rotates and reverses the order of the three routes in one process. These are local observations. Recheck numerical compatibility and performance for other builds, processors and scalar types before changing consumer defaults.
