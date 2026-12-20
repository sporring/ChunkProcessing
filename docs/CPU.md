# CPU portability and future specializations

The baseline is safe Rust compiled with the target's normal release settings. It already benefits from compiler vectorization. We measured the current loops on Apple M1, macOS arm64 with Rust 1.100.1. No Intel, AMD or other Arm speedup is established. Continue developing on M1 while collecting evidence elsewhere as hosts become available.

## Where to look

Run `rg 'CPU tuning|CPU numerics' crates/chunkprocessing/src`. A tuning choice may change after measurement. A numerical choice affects compatibility and requires an oracle before it changes.

| Location | Current decision | What to verify on another build |
|---|---|---|
| [Threshold](../crates/chunkprocessing/src/threshold.rs) · `threshold_into` | Select strict or inclusive comparison once per slice. The former M1 loop computed both masks. | Inspect compare, narrow and store instructions. Check exact 0/1 bytes, extremes, offsets and short tails. [Measurements](../benchmarks/THRESHOLD.md) |
| [Maximum](../crates/chunkprocessing/src/window.rs) · `maximum_into` | Reduce other axes first, then apply X once in place. Combine three contiguous rows per update. Three is a grouping choice independent of SIMD lane count. | Compare order and grouping independently. At 512 × 512 on M1 grouping saved 36% with vectorization and under 1% with vectorization disabled. Test partial X, split rows, all axes and short groups. [Controlled comparison](../benchmarks/FILTER_SIMD.md#what-contributes-to-maximum-speed) |
| [Convolution](../crates/chunkprocessing/src/convolution.rs) · `accumulate_full_row`, `accumulate_fixed` | Specialize X widths 3, 5, 7, 9 and 11. The shifted-row loop handles the others and rows shorter than a kernel. | Check register spills, edge cost, unaligned rows and tails. Keep ZYX accumulation order and separate Float32 rounding. Compare the output bytes with the original loop. [Results](../benchmarks/FILTER_SIMD.md#float32-convolution) |
| [UInt16 convolution](../spec/operations/convolution-3d.md#uint16-fixed-plane) · `convolve_u16_plane_into` | Up to 128 Float32 partial sums per worker. Fused multiply-add matches the M1 low-level library. | Run the [native comparison](../reference/stackprocessing/u16.py) before dispatch. Check tie cases, support across block boundaries and cost on CPUs lacking hardware FMA. |
| [Gaussian](../crates/chunkprocessing/src/gaussian.rs) · `BLOCK` | A fixed stack accumulator covers up to 64 samples. Its size has no measured optimum. | Count per-worker stack use. Exercise widths around block boundaries and input splits. |
| [Gaussian](../crates/chunkprocessing/src/gaussian.rs) · `pairwise_sum`, `add_pair` | The reflected profile models the pinned NumPy and SciPy builds. Product rounding can change integer truncation. | Check [singletons and intermediate results](../spec/operations/gaussian-3d.md#evidence) against the actual target libraries. CPU family alone cannot select numerical semantics. |

The [additional CPU measurements](../benchmarks/EXTENSIONS.md) include two .NET compilation settings. Repeat the matched scheduling and warm-up conditions when comparing platforms. FFT trigonometry and eigensolvers need numerical checks on each platform. The M1 phase probe found a one-ULP difference for `atan2f(-0,-1)`. The negative real axis now uses Float32 π with the sign of the imaginary zero. Compare isolated eigenvectors up to sign and repeated eigenspaces via projectors.

The [Float32 axis comparison](../reference/README.md#float32-axis-probe) reproduced sixth-order Y and Z failures on M1 with one and three workers. At every failing sample separate multiply and add matched the Rust fixed-plane result and fused multiply-add matched the native axis stage. The [separate axis kernel](../crates/chunkprocessing/src/axis.rs) keeps the existing fixed-plane rounding and original tolerance intact. Its [arithmetic](../spec/operations/axis-pass.md#arithmetic) models the M1 reference, including groups of four valid taps after clipping, fused tails and a width-one Y case. This behavior can depend on the reference compiler and optimization flags. Repeat the [comparison](../reference/README.md#axis-and-pointwise-compatibility) and [timing](../benchmarks/AXIS.md) before dispatch on another build. Select by verified build and operation in the adapter.

## When a second implementation earns its place

1. Start with the marked loop. Inspect the release binary and measure the same data and output policy on that host. Keep a portable implementation that passes the shared fixtures. Retain the current public Rust, C, Python and .NET signatures.
2. Share validation, halo lookup, edge handling and owner lifetimes. Extract only the measured inner loop behind a private function taking checked slices and scalar parameters. Compare both functions directly in tests. Avoid an abstraction layer while only one implementation exists.
3. Prefer normal target compilation. A future optional instruction set must have a safe fallback on CPUs that lack it. If needed, choose the implementation once outside the row loops using Rust's platform feature checks. Keep processor details out of clients. Never distribute a generic binary compiled with `target-cpu=native`. Keep `forbid(unsafe_code)` in the core. Any required unsafe intrinsics belong in a separately reviewed implementation with a safe boundary.
4. Require the same output, error-before-write behavior, alignment support and memory bounds. Recheck actual host calls, realistic shapes, odd widths, tiny inputs and multiple workers. Avoid enabling a variant on a new architecture based on an M1 result or a shared CI timing alone.

## Comparing hosts

Use the [benchmark commands](../benchmarks/README.md) with both revisions on the same host. Record CPU, OS, compiler and LLVM versions, target flags, worker count, build revisions and input hashes. Retain first calls, warm-ups and steady samples, reverse launch order and report variation. Check the entire output. Treat the [OS test matrix](../.github/workflows/rust.yml) as correctness coverage when it runs. Cross-compilation and disabling SIMD on one processor cannot establish performance on another.
