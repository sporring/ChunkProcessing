# Neighborhood filters and derivatives

The [Float32 plane calls](stack-planes.md#float32-stencils) expose Sobel magnitude and fused gradient, Hessian and Laplacian after host smoothing.

**Status** — Draft from StackConvolve, StackChunk, StackBinaryMorphology and K. The [filter drivers](../../reference/README.md) check selected differences. See the [common rules](../README.md#family-specifications). Preserve the public API defaults and the per-pass dtype even when the real-valued mathematics would allow reordering.

## Axis and box filters

Use [fused Float32 convolution](convolution-3d.md) for box filters and finite differences of orders 1–6 on one axis, keeping the other coordinates fixed. The native axis subset is u8, i8, u16, i32 and f32. Require nonempty odd weights. Separable convolution runs X → Y → Z with typed results after each stage. A box radius r ≥ 0 gives 2r + 1 equal f32 weights of 1/(2r + 1). Zero radius is identity on that axis for exactly representable inputs. At radius one the f32 line [3,6,9] gives [3,6,5] with zero exterior. Reject invalid radii, even lengths and overflow.

For full XY planes use one X temporary and a rolling set of up to 2rZ + 1 XY results. Only the active axis needs neighbors in a given pass. For grids expand backwards as in [Gaussian](gaussian-3d.md). Preserve explicit per-axis widths, even on singleton axes. A normalized box differs from a Gaussian with the same support.

## Derivatives

K 40 supplies these one-dimensional coefficients in **sampling order**. The first derivative has the opposite sign from the common forward-positive convention. Reject orders outside 1–6. On a centered unit ramp, the [F# checker](../../reference/stackprocessing/filters.fsx) obtains −1 for first order.

| Order | Taps |
|---|---|
| 1 | [½,0,−½] |
| 2 | [1,−2,1] |
| 3 | [½,−1,0,1,−½] |
| 4 | [1,−4,6,−4,1] |
| 5 | [½,−2,5/2,0,−5/2,2,−½] |
| 6 | [1,−6,15,−20,15,−6,1] |

Apply the axis rule with radius half the tap count rounded down. Use f32 first. For unsigned input characterize negative-response saturation. Check orders 2, 4 and 6 against powers of the same degree in the interior, and use an impulse to fix every sign. A SciPy Gaussian derivative uses different weights.

StackChunk 1682–1737 smooths f32 input using the supplied isotropic or XYZ parameters before the derivative stage. Emit gradient components X,Y,Z, or their sum of squares. Hessian order is XX, XY, XZ, YY, YZ, ZZ. Use second differences on the diagonal, mixed first differences off the diagonal and the trace for Laplacian. At each axis add one neighbor beyond smoothing for these stencils. Maintain an independent boundary at the smoothed image. Keep the three smoothed planes needed by a Z stencil and budget each live component and mixed derivative temporary. Check a constant interior, an X ramp and an XY product. Verify trace and squared magnitude against components. Test missing components and mismatched grids before output.

## Sobel

Directional stages in StackConvolve 935–954 use [−1,0,1] on the derivative axis and [¼,½,¼] on the others, with X → Y → Z typed passes. Magnitude follows the separate f32 helper K 3458–3524. It smooths Z then Y for X, Z then X for Y, and X then Y for Z, then takes the Euclidean norm. Preserve that order. Use fused Float32 accumulation for smoothing taps and squared components in X, Y, Z order before the square root. Borrow a three-plane window. Budget branch outputs plus smoothing temporaries or accumulate squares sequentially after parity tests.

**Measured conflict.** At the center of a 5³ f32 X ramp the reference magnitude is 2 in StackProcessing and 32 in qim3d. SciPy's smoothing is unnormalized and the default boundary is reflected. The qim3d wrapper takes axes 0 and 1, adding axis 2 only for rank three, and can overflow in integer squares before sqrt. Preserve its rank, dtype and Dask behavior, including the failing conversion branch documented in the [review](../../docs/REVIEW.md). Do not apply a universal scale factor.

## Structure tensor and eigenvectors

StackChunk 1082, 1270–1600 and 1702 form the gradient outer product in XX, XY, XZ, YY, YZ, ZZ order, smooth its six f32 components at rho and optionally solve the symmetric 3 × 3 eigensystem. Add the integration halo to the derivative and initial Gaussian support. Keep the two smoothing scales distinct. Account for three gradient and six product components, rolling intermediates and selected outputs. Resolve the vector smoothing radius separately from the public scalar Gaussian.

The voxelwise solver orders eigenvalues **descending**. Indices 0–2 are valid. Check diag(1,3,2) → [3,2,1], principal direction Y. Require orthonormality and A v ≈ λ v. Compare simple eigenvectors up to sign and repeated eigenspaces via projectors for mathematical checks. Freeze the client's observable signs, tie order and packed result order before dispatch. A per-voxel solver needs constant scratch.

qim3d processing.structure_tensor defaults to sigma 1, rho 6, seeded positive noise (seed 0, upper bound 10⁻¹⁰) and the smallest eigenvector. It sorts **ascending**, uses component-first arrays and optionally returns a full basis. Preserve input conversion, noise promotion, visualization and shape. Compare noise on/off, constant volumes and an oriented ramp. Reversing eigenvalues alone cannot reconcile these routes.

## Median and extrema

See the [implemented median contract and interfaces](median.md) for floating-point order and clipped input support. StackProcessing median uses an odd cube of side 2r+1 and zero padding, returning the middle order statistic in the same dtype for u8, u16, i32 or f32. Start with finite input and nonnegative radius. Check radius-zero behavior, an impulse, a seam, a thin volume and oversized support. Check (2r+1)³ and its byte product before allocation. Reserve one native selection buffer of that many samples per active call and count slab output separately. Histogram implementations require separate bounds and parity tests.

**Historical reference conflict.** The updated Rust and .NET median ignores singleton domain axes. One u8 voxel of 7 at radius one yields 0 in StackProcessing and 7 for qim3d median(size=3). Python supports reflected boundaries, even sizes, footprints, origins, output buffers and eager Dask paths. Preserve its function and constructor validation separately. The [maximum](maximum.md) contract has an analogous proposed minimum with min replacing max. Test [1,4,2,9,3] → [1,1,2,2,3]. Pairwise extrema have no spatial halo.

## Compound morphology

Use [the binary line plan](binary-morphology.md) and canonical u8 values. For input A, let D and E denote a full dilation and erosion, and define difference as foreground in the first operand and background in the second. Preserve zero exterior at each line and the original domain at every stage.

| Public result | Required composition |
|---|---|
| Opening and closing | E then D, and D then E respectively |
| White and black top hat | A minus opening, and closing minus A |
| Gradient | D(A) minus E(A) |
| Contour | A minus radius-one E(A). The pinned code ignores fullyConnected. |

Propagate support backwards through both chains and take the union for branches. Retain the original only until both outputs align. Match serial and windowed forms including the partial tail. Exercise radius zero, both contour flags, a central hole and a boundary impulse. Avoid assuming idempotence for asymmetric even-length lines. Keep qim3d grayscale morphology on its own footprint, origin and border rules. Its make_hollow preserves intensities and filters.tophat and remove_background use separate background and inversion conventions.
