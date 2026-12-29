# Separable 3D Gaussian smoothing

**Status** — Reference tested. The [Rust implementation](../windows.md#operation-signatures) uses up to three one-dimensional convolutions on finite scalar volumes. The [reflected dense bindings](../scalar-types.md) support the eight numeric types. The original client fixtures cover UInt16 and Float32. Preserve the client’s choice of axes, support, boundary and intermediate type. Use the same input and output dtype in this subset.

## Client behavior

| Parameter | [StackProcessing.gaussianFilter and gaussianFilterXYZ](https://github.com/sporring/stackProcessing/blob/291d7e53f7540de3c8618dc178d4aeae9e080af4/src/StackProcessing/StackProcessing.fs#L777) | [qim3d 1.7.0 filters.gaussian and Gaussian](https://github.com/qim-center/qim3d/blob/6bebbc454d45f562ebd219231e6bccadf95a6c1c/qim3d/filters/_common_filter_methods.py#L402) with NumPy and SciPy 1.18.1 |
|---|---|---|
| Arguments | One sigma and optional window length, or pairs for X, Y, Z | Scalar sigma or values in array axis order, here Z, Y, X. Extra keywords go to SciPy. |
| Default support per axis | Round ceil(2σ + 1) up to an odd length. Radius is half the length rounded down. | Radius floor(4σ + 0.5) with default truncate 4. |
| Explicit support | Positive odd window length 2r + 1 | Nonnegative integer radius overrides truncate |
| Pass order | X → Y → Z | Z → Y → X on these C-order fixtures |
| Exterior | Zero at each pass | Half-sample symmetric reflection at each pass. Index −1 maps to 0 and index n to n−1. Repeat for wide support. |
| UInt16 intermediate | Nearest even with saturation after each pass | Truncate the nonnegative sum toward zero after each pass |

The pinned historical StackProcessing API rejects nonpositive sigma and invalid windows. The new shared contract below supersedes that zero-sigma behavior. The public default at σ = 1 is length 3. The separate helper named `defaultGaussianRadius` in StackConvolve is used elsewhere. In this SciPy path very small or nonpositive sigmas can skip axes. Negative radius with positive sigma raises ValueError. Keep the qim3d adapter defaults and dispatch limits unchanged. Preserve unsupported requests through the original implementation, including Dask, derivative orders, other modes, axes, output types and aliasing.

## Rust calls

Import `Gaussian` from `chunkprocessing::convolution` or the crate root.
For sampled derivatives see `chunkprocessing::derivatives::GaussianDerivative`.

An axis-aligned Gaussian is separable. Always use one pass per active axis.
There is no approximation switch. For a complete image use
`Gaussian::new(sigma)?.apply(src, dst)?`. For independent owners use
`apply_windowed` with a `Window<T, 3>` and a full-XY output region.
`Gaussian::new` takes three standard deviations in ZYX order. It defaults to
`GaussianOptions::ZYX_REFLECT` for wide accumulation and at most two scratch
planes. Call `.boundary(rule)` with a [physical boundary](boundary.md)
on the prepared value to change only the exterior without reallocating taps.

Use `Gaussian::with_options(sigma, radius, options)` to specify optional ZYX
radii and independent settings. Explicit radii override the support rule.
The fields of `GaussianOptions` are as follows.

| Field | Type | `XYZ_ZERO` | `ZYX_REFLECT` |
|---|---|---|---|
| order | `PassOrder` | `Xyz` | `Zyx` |
| boundary | `Boundary` | `Zero` | `Reflect` |
| precision | `Precision` | `F32` | `F64` |
| rounding | `Rounding` | `NearestEven` | `Truncate` |
| support | `GaussianSupport` | `Compact` | `FourSigma` |

Compact and four-sigma support use the two rules in the client table above.
Compact requires a tap count at most `i32::MAX`, including for explicit radii.
Float32 normalizes taps in Float32 and uses ascending fused taps. Float64
uses pairwise normalization and accumulates the center then opposite pairs
from farthest to nearest with one FMA per pair. Zero extension supplies zero
for missing members. Reflection repeats the endpoint. Store in the image
type after each pass with the selected saturating integer conversion.
Changing the order alone changes scheduling and potentially intermediate
rounding, never the coefficients or boundary rule.

`gaussian_into(src, sigma, radius, options, dst)` and
`gaussian_windowed_into` prepare temporary taps, validate coverage, then
allocate typed scratch. A prepared filter reuses its coefficients. Use
`apply(src, dst)` for automatic scratch or lend `required_workspace(shape)`
sample elements to `apply_with_workspace(src, work, dst)` or
`apply_windowed(window, work, dst)`. Identity and single passes need zero.
ZYX needs one plane per intermediate pass. XYZ needs one plane when X and Y
are both active, plus a ring of min(depth, Z tap count) planes when Z follows
an active X or Y. Check all sizes before writing.

For dense matching ZYX views, `convolution::gaussian_with_boundary_into(src,
plan, boundary, cval, work, dst)` takes the ZYX Float64 truncating plan and an
explicit `types::Boundary` override. The Python and .NET adapters
retain their explicit numerical settings. See the [qim3d discussion](../../notes/QIM3D_GAUSSIAN.md)
for a proposed evaluation of integer rounding.

## Identity and pass planning

Both signs of exact zero omit that axis, including with an explicit radius. Validate radius arithmetic even on a skipped axis. Reject negative or nonfinite sigma. Positive sigma remains active even for a single tap. This rule leaves arbitrary convolution and box kernels unchanged.

* `Gaussian::radii() -> [usize;3]` gives effective support in ZYX order, zero on skipped axes. `Gaussian::is_identity() -> bool` is true exactly when all axes are inactive. No coefficient allocation, image access, halo or workspace is needed for an identity plan. Preserve the active pass order, boundaries and typed rounding. For example (0,1,0) performs only Y.
* StackProcessing should forward original owners and metadata before renting outputs or pinning samples. Omit only smoothing. Keep any following derivative and its support. When explicitly called, `apply_windowed` validates and fills the disjoint requested full-XY slab. Identity copies only those samples bit-for-bit with empty scratch, even at a nonzero global Z. See [workspace formulas](../windows.md#operation-signatures).
* `GaussianPass::new(sigma: f64, window_size: Option<u32>)` plans one StackProcessing axis. Explicit **lengths** must be odd, positive and at most Int32.MaxValue, including at zero sigma. For active passes the default follows the public formula above. The allocation-free plan exposes `is_identity()`, `radius()`, `tap_count()` and `write_taps(&mut [f32])` requiring exactly that count. Identity returns true, zero, zero and accepts an empty slice.
* C v1 `cp_v1_plan_gaussian_axis(double sigma, uint8_t has_window, uint32_t window_size, float *taps, uint64_t len, uint64_t info[3])` takes (0,0) for default or (1,width) for explicit support. Query with NULL and zero length. Alternatively supply exact disjoint tap storage for an active pass. Write identity flag, radius and tap count in that order. Reject invalid arguments and overlap before mutation. No image pointers or retained state.
* .NET `GaussianPass Native.PlanGaussianAxis(double sigma, uint? windowSize = null)` returns a value with `bool IsIdentity`, `int Radius` and `ReadOnlySpan<float> Taps`. Plan once at stage construction using the original optional width. Only active passes allocate a coefficient array. Select the [axis binding](axis-pass.md) for each active axis with sufficient plane workspace. Never infer identity from radius or taps. The consumer owns fallback, reference counting and scheduling.

The [qim3d reference checks](../../reference/qim3d/filters.py) use SciPy's skip threshold, including 1e−15. Keep this cutoff in the Python adapter. An all-skipped Python call still returns a fresh independent array or fills the supplied destination. The core treats every finite positive sigma as active when the support is representable.

## Numerical contract

The axis-aligned Gaussian is separable. Keep this operation distinct from [dense 3D convolution](convolution-3d.md) in both implementation and timings. For example, `Gaussian::new([0., 0., 1.])?.apply(src, &mut [], dst)?` filters X alone. With `[1.; 3]` the default performs three nine-tap passes. Each pass must give the same typed result as a separate call.

For `GaussianOptions::ZYX_REFLECT`, start at +0 and accumulate the center first, followed by symmetric pairs in decreasing distance order. Use one Float64 FMA per center or pair. Form each pair sum in Float64 before weighting. Process independent output samples together only if that order is preserved. The neighbors at distance d are the reflections of c−d and c+d, including when d exceeds the axis length. A row split across owners must match a dense row through both borders and any partial final block. No padded row allocation or extra caller workspace. Compare against scalar fused reflection, including radii 0, 1, 4, 9, 10 and 16 and widths around 64 and 128.

For offsets i from −r to r compute exp(−i² / (2σ²)) and divide by the sum over that finite support. Normalize once per distinct axis kernel. At radius zero the sole weight is one. Never renormalize near the image edge.

- [StackProcessing](https://github.com/sporring/stackProcessing/blob/291d7e53f7540de3c8618dc178d4aeae9e080af4/src/StackProcessing.Core/StackConvolve.fs#L863) evaluates the exponential in double precision, rounds each weight to Float32, then sums and divides in Float32. For σ = 1 and r = 1 expect approximately [0.27406862, 0.45186275, 0.27406862]. Use the [axis convolution rule](convolution-3d.md#numerical-contract) for orientation and clipping. Both resident XYZ and [.NET axis passes](axis-pass.md) use Float32 fused multiply-add for each contributing tap, including the box filter that shares the XYZ implementation. Verify each typed pass before substituting another kernel.
- The reflected path uses double precision coefficients and fused accumulation with output-dtype storage between axes. Z first allows reuse of at most two XY planes independent of the Z radius. Work across contiguous X samples in every pass. Preserve the result of the three calls even if a faster implementation fuses loops. A single dense kernel can lose intermediate rounding.

Compare integers exactly. For finite Float32 results and recorded coefficients require absolute error ≤ 10⁻⁶ + 10⁻⁶ × |reference|. A constant volume under reflection stays constant in real arithmetic. With `XYZ_ZERO` a singleton Float32 voxel of value 1 at σ = 1 becomes approximately 0.45186275³. Switching only the default boundary to zero keeps nine taps per axis and gives approximately 0.39894347³.

## Region and memory contract

Use dense X-contiguous native-endian views or separate borrowed XY planes. Start with the requested output box and work backwards, extending along the corresponding axis by that pass's radius. Resolve only physical borders. Validate all extents, window coverage, parameter arithmetic and disjoint writable storage before the first write. The Python path must return the actual supplied compatible output object and leave a disjoint source unchanged.

For a serial StackProcessing stream of full planes, transform one borrowed source plane along X into a temporary plane, then Y into a rolling window. Z consumes up to 2rZ + 1 such XY results for each destination. Recycle the oldest plane after its last read. A serial Z-first stream instead retains up to 2rZ + 1 source planes, writes Z and Y into two successive temporary planes and writes X to the destination. Both schedules need only the three weight vectors, bounded descriptors and these live planes. No full-volume temporaries or copied halos are required. The host must also count concurrency, outstanding consumers and owner capacity.

For future partial XY output on [grids](../../DESIGN.md#multidimensional-chunk-neighborhoods), compute the intermediate boxes before selecting cells. For X → Y → Z, the XY result needs the Z halo, the X result needs both Y and Z halos, and the original input needs all three. Each pass reads its own neighbors across cell boundaries. Reverse the dependency calculation for the other client's order.

## Evidence

On M1 the [dedicated axis comparison](../../reference/stackprocessing/gaussian.fsx) matched all 448 tested positive-sigma coefficient vectors. For UInt16 X input [46155, 32012, 29087], sigma 1 and three taps, StackProcessing and the dedicated axis call give 35087 at the center. The earlier resident XYZ kernel gave 35086 with separately rounded products. The [regression](../../crates/chunkprocessing/tests/gaussian.rs) requires 35087 on both routes. Support and coefficients remain unchanged.

The [singleton cases](../../tests/fixtures/gaussian-singletons.json) record qim3d 1.7.0 with NumPy 2.5.5 and SciPy 1.18.1 on macOS arm64. Each row gives the three-pass results for independent UInt16 voxels 1, 7, 255 and 65535 at the indicated sigma. At 2.1 the last input becomes 65533. At 3 the third becomes 254. The [reference driver](../../reference/qim3d/filters.py) checks these through the original function.

On this build, symmetric one-dimensional correlation probes agree with adding the center term first and then pairs from the outside inward. At radius 10 and above, complete groups of eight pairs use separately rounded products. Remaining pairs use fused multiply-add. The former Rust implementation reproduced those rounding groups. ChunkProcessing now retains pairwise coefficient normalization and always fuses accumulation. On the recorded build, a UInt16 singleton of 255 at σ = 3 now gives 255 instead of 254. Per-pass integer truncation remains, so this does not guarantee exact constant preservation. Results close to integer truncation boundaries can depend on the platform math library and SciPy build. Repeat this evidence before enabling a Python Gaussian route.

The [fixtures](../../tests/fixtures/gaussian-3d.json) use a default UInt16 case and an anisotropic Float32 case with explicit radii. The first voxel in the default case is 5 in StackProcessing and 11 in qim3d. The [F# checks](../../reference/stackprocessing/filters.fsx) pin normalized taps, UInt16 X and XY checkpoints, the composed separable stage and both public Gaussian forms. The [Python checks](../../reference/qim3d/filters.py) verify the function, class, output identity, explicit 1D composition and slab results. Keep the checks on intermediate values for diagnosing pass order and rounding. Storage and scheduler internals remain implementation choices.
