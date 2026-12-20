# Separable 3D Gaussian smoothing

**Status** — Reference tested. The [Rust implementation](../windows.md#operation-signatures) uses three one-dimensional convolutions on finite scalar UInt16 or Float32 volumes. Preserve the client’s choice of axes, support, boundary and intermediate type. Use the same input and output dtype in this subset.

## Client behavior

| Parameter | [StackProcessing.gaussianFilter and gaussianFilterXYZ](https://github.com/sporring/stackProcessing/blob/291d7e53f7540de3c8618dc178d4aeae9e080af4/src/StackProcessing/StackProcessing.fs#L777) | [qim3d 1.7.0 filters.gaussian and Gaussian](https://github.com/qim-center/qim3d/blob/6bebbc454d45f562ebd219231e6bccadf95a6c1c/qim3d/filters/_common_filter_methods.py#L402) with NumPy and SciPy 1.18.1 |
|---|---|---|
| Arguments | One sigma and optional window length, or pairs for X, Y, Z | Scalar sigma or values in array axis order, here Z, Y, X. Extra keywords go to SciPy. |
| Default support per axis | Round ceil(2σ + 1) up to an odd length. Radius is half the length rounded down. | Radius floor(4σ + 0.5) with default truncate 4. |
| Explicit support | Positive odd window length 2r + 1 | Nonnegative integer radius overrides truncate |
| Pass order | X → Y → Z | Z → Y → X on these C-order fixtures |
| Exterior | Zero at each pass | Half-sample symmetric reflection at each pass. Index −1 maps to 0 and index n to n−1. Repeat for wide support. |
| UInt16 intermediate | Nearest even with saturation after each pass | Truncate the nonnegative sum toward zero after each pass |

StackProcessing rejects nonpositive sigma and invalid windows. The public default at σ = 1 is length 3. The separate helper named `defaultGaussianRadius` in StackConvolve is used elsewhere. In this SciPy path very small or nonpositive sigmas can skip axes. Negative radius with positive sigma raises ValueError. Accelerate only positive finite sigmas with three active axes initially. Preserve unsupported requests through the original implementation, including Dask, derivative orders, other modes, axes, output types and aliasing.

## Numerical contract

For offsets i from −r to r compute exp(−i² / (2σ²)) and divide by the sum over that finite support. Normalize once per distinct axis kernel. At radius zero the sole weight is one. Never renormalize near the image edge.

- [StackProcessing](https://github.com/sporring/stackProcessing/blob/291d7e53f7540de3c8618dc178d4aeae9e080af4/src/StackProcessing.Core/StackConvolve.fs#L863) evaluates the exponential in double precision, rounds each weight to Float32, then sums and divides in Float32. For σ = 1 and r = 1 expect approximately [0.27406862, 0.45186275, 0.27406862]. Use the [axis convolution rule](convolution-3d.md#numerical-contract) for orientation and clipping. The [.NET axis pass](axis-pass.md) specifies intermediate rounding for the tested M1 build. Verify each typed pass before substituting another kernel.
- The pinned SciPy path uses double precision coefficients and accumulation with output-dtype storage between axes. Preserve the result of the three calls even if a faster implementation fuses loops. A single dense kernel can lose intermediate rounding.

Compare integers exactly. For finite Float32 results and recorded coefficients require absolute error ≤ 10⁻⁶ + 10⁻⁶ × |reference|. A constant volume under reflection stays constant in real arithmetic. With zero exterior a singleton Float32 voxel of value 1 at σ = 1 becomes approximately 0.45186275³.

## Region and memory contract

Use dense X-contiguous native-endian views or separate borrowed XY planes. Start with the requested output box and work backwards, extending along the corresponding axis by that pass's radius. Resolve only physical borders. Validate all extents, window coverage, parameter arithmetic and disjoint writable storage before the first write. The Python path must return the actual supplied compatible output object and leave a disjoint source unchanged.

For a serial StackProcessing stream of full planes, transform one borrowed source plane along X into a temporary plane, then Y into a rolling window. Z consumes up to 2rZ + 1 such XY results for each destination. Recycle the oldest plane after its last read. A serial Z-first stream instead retains up to 2rZ + 1 source planes, writes Z and Y into two successive temporary planes and writes X to the destination. Both schedules need only the three weight vectors, bounded descriptors and these live planes. No full-volume temporaries or copied halos are required. The host must also count concurrency, outstanding consumers and owner capacity.

For future partial XY output on [grids](../../DESIGN.md#multidimensional-chunk-neighborhoods), compute the intermediate boxes before selecting cells. For X → Y → Z, the XY result needs the Z halo, the X result needs both Y and Z halos, and the original input needs all three. Each pass reads its own neighbors across cell boundaries. Reverse the dependency calculation for the other client's order.

## Evidence

The [singleton cases](../../tests/fixtures/gaussian-singletons.json) record qim3d 1.7.0 with NumPy 2.5.5 and SciPy 1.18.1 on macOS arm64. Each row gives the three-pass results for independent UInt16 voxels 1, 7, 255 and 65535 at the indicated sigma. At 2.1 the last input becomes 65533. At 3 the third becomes 254. The [reference driver](../../reference/qim3d/filters.py) checks these through the original function.

On this build, symmetric one-dimensional correlation probes agree with adding the center term first and then pairs from the outside inward. At radius 10 and above, complete groups of eight pairs use separately rounded products. Remaining pairs use fused multiply-add. The Rust prototype models that observation and pairwise coefficient normalization. Results close to integer truncation boundaries can depend on the platform math library and SciPy build. Repeat this evidence before enabling a Python Gaussian route.

The [fixtures](../../tests/fixtures/gaussian-3d.json) use a default UInt16 case and an anisotropic Float32 case with explicit radii. The first voxel in the default case is 5 in StackProcessing and 11 in qim3d. The [F# checks](../../reference/stackprocessing/filters.fsx) pin normalized taps, UInt16 X and XY checkpoints, the composed separable stage and both public Gaussian forms. The [Python checks](../../reference/qim3d/filters.py) verify the function, class, output identity, explicit 1D composition and slab results. Keep the checks on intermediate values for diagnosing pass order and rounding. Storage and scheduler internals remain implementation choices.
