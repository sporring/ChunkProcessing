# CPU portability and future specializations

The baseline is safe Rust compiled with the target's normal release settings. It already benefits from compiler vectorization. We measured the current loops on Apple M1, macOS arm64 with Rust 1.100.1. No Intel, AMD or other Arm speedup is established. Continue developing on M1 while collecting evidence elsewhere as hosts become available.

## Where to look

Run `rg 'CPU tuning|CPU numerics' crates/chunkprocessing/src`. A tuning choice may change after measurement. A numerical choice affects compatibility and requires an oracle before it changes.

| Location | Current decision | What to verify on another build |
|---|---|---|
| [Threshold](../crates/chunkprocessing/src/threshold.rs) · `threshold_into` | Select strict or inclusive comparison once per slice. The former M1 loop computed both masks. | Inspect compare, narrow and store instructions. Check exact 0/1 bytes, extremes, offsets and short tails. [Measurements](../benchmarks/THRESHOLD.md) |
| [Maximum](../crates/chunkprocessing/src/window.rs) · `maximum_into` | Reduce other axes first, then apply X once in place. Combine three contiguous rows per update. Three is a grouping choice independent of SIMD lane count. | Compare order and grouping independently. At 512 × 512 on M1 grouping saved 36% with vectorization and under 1% with vectorization disabled. Test partial X, split rows, all axes and short groups. [Controlled comparison](../benchmarks/FILTER_SIMD.md#what-contributes-to-maximum-speed) |
| [Median](../crates/chunkprocessing/src/filters/median.rs) · `MAX_ROWS` and `copy_rows` | Cache up to 121 row references per output row and specialize copies of length 3, 5 and 7. Wider or fragmented support can use the general gather. | Compare [dense, slab and pinned plane calls](../benchmarks/MEDIAN.md) on the target. Preserve total order for floating samples and check stack use per worker. |
| [Convolution](../crates/chunkprocessing/src/convolution.rs) · `accumulate_full_row`, `accumulate_fixed` | Specialize X widths 3, 5, 7, 9 and 11. The shifted-row loop handles the others and rows shorter than a kernel. | Check register spills, edge cost, unaligned rows and tails. Keep ZYX accumulation order and separate Float32 rounding. Compare the output bytes with the original loop. [Results](../benchmarks/FILTER_SIMD.md#float32-convolution) |
| [UInt16 convolution](../spec/operations/convolution-3d.md#uint16-fixed-plane) · `convolve_u16_plane_into` | Up to 128 Float32 partial sums per worker. Fused multiply-add matches the M1 low-level library. | Run the [native comparison](../reference/stackprocessing/u16.py) before dispatch. Check tie cases, support across block boundaries and cost on CPUs lacking hardware FMA. |
| [Gaussian](../crates/chunkprocessing/src/gaussian.rs) · `reflect_forward`, `reflect_x` | Accumulate up to 64 contiguous samples per block. Pair opposite X borders when disjoint. The block size has no measured optimum. | Recheck [individual passes and full ZYX timings](../benchmarks/GAUSSIAN.md), widths around block boundaries, overlapping borders and split rows. |
| [Gaussian](../crates/chunkprocessing/src/gaussian.rs) · `pairwise_sum`, `add_pair` | The reflected profile models the pinned NumPy and SciPy builds. Product rounding can change integer truncation. | Check [singletons and intermediate results](../spec/operations/gaussian-3d.md#evidence) against the actual target libraries. CPU family alone cannot select numerical semantics. |

The [additional CPU measurements](../benchmarks/EXTENSIONS.md) include two .NET compilation settings. Repeat the matched scheduling and warm-up conditions when comparing platforms. FFT trigonometry and eigensolvers need numerical checks on each platform. The M1 phase probe found a one-ULP difference for `atan2f(-0,-1)`. The negative real axis now uses Float32 π with the sign of the imaginary zero. Compare isolated eigenvectors up to sign and repeated eigenspaces via projectors.

The [Float32 axis comparison](../reference/README.md#float32-axis-probe) reproduced sixth-order Y and Z failures on M1 with one and three workers. At every failing sample separate multiply and add matched the Rust fixed-plane result and fused multiply-add matched the native axis stage. The [separate axis kernel](../crates/chunkprocessing/src/axis.rs) keeps the existing fixed-plane rounding and original tolerance intact. Its [arithmetic](../spec/operations/axis-pass.md#arithmetic) models the M1 reference, including groups of four valid taps after clipping, fused tails and a width-one Y case. This behavior can depend on the reference compiler and optimization flags. Repeat the [comparison](../reference/README.md#axis-and-pointwise-compatibility) and [timing](../benchmarks/AXIS.md) before dispatch on another build. Select by verified build and operation in the adapter.

## Scalar specialization check on Apple M1

The first generic Gaussian build moved specialization into the FFI crate. Its release assembly called the reflection helper inside the sampling loop. A 64 × 96 × 128 UInt16 reflected Gaussian with sigma one took 16.57 ms against 15.02 ms on the previous build. Inline hints on the former `reflected` helper and `Boundary::map` made that calculation visible to the compiler again. The current `reflected_pair` handles distances up to the axis length without division. Preserve the existing order of floating operations.

A local repeat compared the Python functions from d70bd2f against the new dtype-dispatched functions on matching native builds. Both used the same source and destination addresses, one worker, release compilation and preallocated scratch. Alternate old, new, new, old three times. Discard one warm-up per group and take the median of 18 calls per version. Check the full output after each group. Timings are local observations in milliseconds.

| Operation | Previous | Generic |
|---|---:|---:|
| UInt16 threshold | 0.0457 | 0.0465 |
| UInt16 maximum | 0.747 | 0.747 |
| UInt16 minimum | 0.755 | 0.757 |
| UInt16 median, radius 1, depth 4 | 16.99 | 16.48 |
| UInt16 Gaussian | 14.89 | 14.93 |
| Float32 correlation, 3³ | 2.058 | 2.093 |
| Float32 linear resize to 56 × 119 × 123 | 37.30 | 36.86 |
| UInt16 maximum, 256 × 512 × 512 | 40.78 | 40.75 |

Default input shape here was 64 × 96 × 128. Large maximum timings varied with the destination allocation. Compare releases on the same buffers before attributing a difference to dispatch. These checks cover established paths only. Measure new types and other processors separately.

## StackProcessing plane bindings

The [plane comparisons](../benchmarks/PLANES.md) use the M1 lowlevel build. Its explicit-spacing interpolation and Euler mapping use binary64 fused multiply-add. The fused derivative path keeps Float32 stores between successive first differences and computes the trace in component order. The interior row loops expose contiguous spans to the vectorizer. Sobel uses a shared inlined 3 × 3 × 3 calculation with a separate path at cell seams. Retest generated code, edges and very thin volumes on other processors. The performance advantage over a preallocated Rust axis sequence varies by operation and size.

## When a second implementation earns its place

1. Start with the marked loop. Inspect the release binary and measure the same data and output policy on that host. Keep a portable implementation that passes the shared fixtures. Retain the current public Rust, C, Python and .NET signatures.
2. Share validation, halo lookup, edge handling and owner lifetimes. Extract only the measured inner loop behind a private function taking checked slices and scalar parameters. Compare both functions directly in tests. Avoid an abstraction layer while only one implementation exists.
3. Prefer normal target compilation. A future optional instruction set must have a safe fallback on CPUs that lack it. If needed, choose the implementation once outside the row loops using Rust's platform feature checks. Keep processor details out of clients. Never distribute a generic binary compiled with `target-cpu=native`. Keep `forbid(unsafe_code)` in the core. Any required unsafe intrinsics belong in a separately reviewed implementation with a safe boundary.
4. Require the same output, error-before-write behavior, alignment support and memory bounds. Recheck actual host calls, realistic shapes, odd widths, tiny inputs and multiple workers. Avoid enabling a variant on a new architecture based on an M1 result or a shared CI timing alone.

## Comparing hosts

Use the [benchmark commands](../benchmarks/README.md) with both revisions on the same host. Record CPU, OS, compiler and LLVM versions, target flags, worker count, build revisions and input hashes. Retain first calls, warm-ups and steady samples, reverse launch order and report variation. Check the entire output. Treat the [OS test matrix](../.github/workflows/rust.yml) as correctness coverage when it runs. Cross-compilation and disabling SIMD on one processor cannot establish performance on another.
