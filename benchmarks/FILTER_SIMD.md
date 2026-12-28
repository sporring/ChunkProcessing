# Maximum and convolution on Apple M1

These are local measurements of earlier and revised Rust kernels, both in release mode on macOS arm64 with Rust 1.100.1, LLVM 23.1.5 and standard target flags. The baseline uses the filter implementations at `639aeeb`. Both builds include the same [threshold change](THRESHOLD.md). No API changes, new dependencies or CPU-specific intrinsics. Neither filter allocates scratch images or starts threads.

**Portability.** The algorithms reduce repeated work. The speedup depends on the processor, compiler and data layout. Verify production builds on Intel, AMD and other Arm hosts before relying on these ratios. Compare old and new builds on the same host with the same worker count, shape and output policy. Inspect release code for vector instructions, scalar tails and spills. Keep correctness tests portable and timings separate.

## What contributes to maximum speed?

The earlier implementation took the X maximum separately for every neighboring row. The revised [maximum](../crates/chunkprocessing/src/morphology/extrema.rs) reduces the other axes first, then filters X once in place. A single saved value protects the previous sample. For contiguous full rows it combines three source rows per output load and store. A 3D interior has nine source rows, so three groups cover it. This group size comes from the neighborhood geometry. NEON processes eight UInt16 lanes per vector.

To isolate the changes, a temporary intermediate build used the same revised order but reduced one contiguous source row per iteration. Each variant was also compiled with `-C no-vectorize-loops -C no-vectorize-slp`. Disassembly showed vector `umax.8h` in the default loops and none in the corresponding controls. The revised X loop also used vector lane extraction. Disabling vectorization on the M1 cannot simulate another processor.

Median microseconds per interior 512 × 512 plane, calling the C interface with three prepared plane descriptors and reusing a destination.

| Implementation | Default compilation | LLVM vectorization disabled |
|---|---:|---:|
| Original | 267.99 | 2075.72 |
| X last, one row at a time | 196.93 | 940.53 |
| X last, groups of three | 126.02 | 934.98 |

Grouping alone cut time by 36% in the default build. With vectorization disabled the difference was 0.6%, within run variation. Changing the calculation order helped in both builds. The approximately twofold combined speedup cannot be attributed to grouping alone.

The [row experiment](results/m1-simd-row-groups.csv) shuffled six builds within each of 18 batches and omitted the first three batches from medians. Each batch called the same central plane repeatedly, so the data were warm. The driver verified whole volumes and each timed output plane against SciPy. The CSV's `calls` column gives calls per batch, and times are per call.

## UInt16 maximum through the public qim3d function

The [measurements](results/m1-simd-maximum.csv) use the local qim3d branch at `8a6a44d`, NumPy 2.5.5 and SciPy 1.18.1. One worker, `QIM3D_BACKEND=require`, `filters.maximum(a, size=3)` with a fresh result per call. Four alternating pairs in one process. Read-only C-order UInt16, random seed 20261219 per shape, first three samples 0, 32767 and 65535. The driver preloaded the respective library, then checked every final result against SciPy.

| Z × Y × X | Previous Rust ms | Revised Rust ms | Speedup |
|---|---:|---:|---:|
| 32 × 64 × 64 | 0.882 | 0.483 | 1.82× |
| 64 × 96 × 128 | 1.917 | 0.967 | 1.98× |
| 31 × 65 × 97 | 0.597 | 0.326 | 1.83× |
| 128 × 256 × 256 | 14.019 | 6.368 | 2.20× |
| 256 × 512 × 512 | 73.440 | 34.772 | 2.11× |
| 512 × 16 × 16 | 2.204 | 1.776 | 1.24× |

The [Rust slab host](maximum.rs) on 96 × 256 × 320 went from 16.077 to 8.136 ms at one worker and from 2.976 to 1.464 ms at eight workers. Five pairs with alternating launch order. An independent clipped-box oracle checked the results. The 24 × 32 × 64 case had a slower first trial for the revised build at every worker count, with faster subsequent trials.

## Float32 convolution

The previous loop updated the destination for each X tap. For widths 3, 5, 7, 9 and 11 that fit the input row, the [revised loop](../crates/chunkprocessing/src/filters/convolution/mod.rs) keeps partial sums across the X taps and clips the two edges separately. Release assembly showed vector `fmul.4s` and `fadd.4s` in tap order. Other kernel widths and rows shorter than the kernel keep the general shifted-row path. Split rows continue to use borrowed spans.

Milliseconds per 64 × 96 × 128 volume for the [asymmetric sweep](SWEEP.md), previous → revised. The F# host uses actual pooled StackProcessing chunks and the .NET wrapper. The Python column uses the private adapter. These are resident filter timings. No I/O or full pipeline scheduling is timed.

| Kernel | Rust plane | Rust window | F# via P/Invoke | NumPy via ctypes |
|---|---:|---:|---:|---:|
| 3³ | 1.944 → 1.425 | 1.864 → 1.447 | 1.972 → 1.313 | 2.328 → 1.739 |
| 5³ | 8.106 → 4.934 | 8.153 → 4.954 | 8.483 → 5.143 | 8.693 → 5.574 |
| 7³ | 21.171 → 13.342 | 20.992 → 13.331 | 22.634 → 13.900 | 21.864 → 14.093 |
| 11³ | 79.614 → 56.872 | 79.562 → 57.369 | 84.726 → 58.966 | 80.413 → 57.827 |

All [88 cases](results/m1-simd-convolution.csv) matched the earlier Rust input, kernel and output hashes. Maximum absolute error against the Float64 oracle was below 1.41 × 10⁻⁷. The F# driver also checked zero managed allocations on the timed thread after warm-up. Two paired sweeps ran in opposite orders. Three additional pairs covered 3³ after variability in the first two, including a slower first Python trial. All samples were retained.

For both volume tables, use the median of seven steady calls after the first call and two warm-ups, then the median across trials. The raw CSVs retain all timings. For example, the first 3³ F# trial took 3.79 → 2.39 ms on first call and 4.15 → 3.24 ms for both warm-ups together. See the [benchmark commands](README.md#borrowed-windows) and [binding setup](BINDINGS.md).
