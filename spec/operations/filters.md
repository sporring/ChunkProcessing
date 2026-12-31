# Neighborhood filters and derivatives

The [Float32 plane calls](stack-planes.md#float32-stencils) expose Sobel magnitude and fused gradient, Hessian and Laplacian after host smoothing.

**Status** — Draft from StackConvolve, StackChunk, StackBinaryMorphology and K. The [filter drivers](../../reference/README.md) check selected differences. See the [common rules](../README.md#family-specifications). Preserve the public API defaults and the per-pass dtype even when the real-valued mathematics would allow reordering.

## Axis and box filters

Use [fused Float32 arithmetic](convolution-3d.md) for symmetric box convolution and centered finite differences of orders 1–6 on one axis, keeping the other coordinates fixed. The native axis subset is u8, i8, u16, i32 and f32. Require nonempty odd weights. Separable convolution runs X → Y → Z with typed results after each stage. A box radius r ≥ 0 gives 2r + 1 equal f32 weights of 1/(2r + 1). Zero radius is identity on that axis for exactly representable inputs. At radius one the f32 line [3,6,9] gives [3,6,5] with zero exterior. Reject invalid radii, even lengths and overflow.

For full XY planes use one X temporary and a rolling set of up to 2rZ + 1 XY results. Only the active axis needs neighbors in a given pass. For grids expand backwards as in [Gaussian](gaussian-3d.md). Preserve explicit per-axis widths, even on singleton axes. A normalized box differs from a Gaussian with the same support.

## Derivatives

Take derivatives in the direction of increasing image index with unit sample spacing.
The first derivative is `(next − previous) / 2`. A positive unit ramp therefore
gives +1 in the interior. This changes orders 1, 3 and 5 and all direct gradient
components relative to the [historical F# convention](../../reference/stackprocessing/filters.fsx).
Two first differences preserve the mixed Hessian terms. Do not reverse the axes
or negate the outputs in an adapter.

In Rust, `derivatives::Partial::new(Axis::X, 1)?.convolve(src, dst)` applies
the same Float32 kernel as `partial_into(src, 2, 1, dst)`. Use
`.convolve_windowed(src, dst)` for a borrowed window. This fixed stencil
needs no workspace. Borrow static taps and reuse the axis kernel, including
its zero exterior, optional `.boundary(rule)` or `.boundaries([z,y,x])`,
coverage checks and fused accumulation. Reject invalid orders before writing.
The following taps are in **convolution order**. Multiply the coefficient at
offset d by the sample at p − d, accumulating from lower to higher input index.

| Order | Taps |
|---|---|
| 1 | [½,0,−½] |
| 2 | [1,−2,1] |
| 3 | [½,−1,0,1,−½] |
| 4 | [1,−4,6,−4,1] |
| 5 | [½,−2,5/2,0,−5/2,2,−½] |
| 6 | [1,−6,15,−20,15,−6,1] |

Apply the axis rule with radius half the tap count rounded down. Use f32 first. For unsigned input characterize negative-response saturation. For each order n from 1 to 6, require n! on the polynomial xⁿ in the interior. Check an impulse to fix every sign. A SciPy Gaussian derivative uses different weights.

StackChunk 1682–1737 smooths f32 input using the supplied isotropic or XYZ parameters before the derivative stage. Emit gradient components X,Y,Z, or their sum of squares. Hessian order is XX, XY, XZ, YY, YZ, ZZ. Use second differences on the diagonal, mixed first differences off the diagonal and the trace for Laplacian. At each axis add one neighbor beyond smoothing for these stencils. Maintain an independent boundary at the smoothed image. Keep the three smoothed planes needed by a Z stencil and budget each live component and mixed derivative temporary. Check a constant interior, an X ramp and an XY product. Verify trace and squared magnitude against components. Test missing components and mismatched grids before output.

## Sobel

Directional stages in StackConvolve 935–954 use [−1,0,1] on the derivative axis and [¼,½,¼] on the others, with X → Y → Z typed passes. Magnitude follows the separate f32 helper K 3458–3524. It smooths Z then Y for X, Z then X for Y, and X then Y for Z, then takes the Euclidean norm. Preserve that order. Use fused Float32 accumulation for smoothing taps and squared components in X, Y, Z order before the square root. Borrow a three-plane window.

For guarded 3D Float32 volume execution, select AVX and FMA together
outside the voxel loop. Require identical non-NaN output bits and NaN
positions for edges, interior spans and seams, with no additional scratch.
The planar and reflected algorithms retain their existing paths.

The fused Rust magnitude reuses the same nine input rows for all three
components and writes one result with no image scratch. A useful independent
check builds one 3×3×3 kernel per axis as the outer product of the difference
and two smoothing vectors in stored sampling order. Apply `correlate_into`
three times with zero exterior and combine the components. Use exactly
representable inputs for bitwise checks. For arbitrary floats the flattened
tap sum changes the rounding order. See [reflected Sobel](array-filters.md#gaussian-and-sobel)
for the unnormalized profile and its integer arithmetic.

**Measured conflict.** At the center of a 5³ f32 X ramp the reference magnitude is 2 in StackProcessing and 32 in qim3d. SciPy's smoothing is unnormalized and the default boundary is reflected. The qim3d wrapper takes axes 0 and 1, adding axis 2 only for rank three, and can overflow in integer squares before sqrt. Preserve its rank, dtype and Dask behavior, including the failing conversion branch documented in the [review](../../notes/REVIEW.md). Do not apply a universal scale factor.

## Structure tensor and eigenvectors

StackChunk 1082, 1270–1600 and 1702 form the gradient outer product in XX, XY, XZ, YY, YZ, ZZ order, smooth its six f32 components at rho and optionally solve the symmetric 3 × 3 eigensystem. Add the integration halo to the derivative and initial Gaussian support. Keep the two smoothing scales distinct. Account for three gradient and six product components, rolling intermediates and selected outputs. Resolve the vector smoothing radius separately from the public scalar Gaussian.

The voxelwise solver orders eigenvalues **descending**. Indices 0–2 are valid. Check diag(1,3,2) → [3,2,1], principal direction Y. Require orthonormality and A v ≈ λ v. Compare simple eigenvectors up to sign and repeated eigenspaces via projectors for mathematical checks. Freeze the client's observable signs, tie order and packed result order before dispatch. A per-voxel solver needs constant scratch.

qim3d processing.structure_tensor defaults to sigma 1, rho 6, seeded positive noise (seed 0, upper bound 10⁻¹⁰) and the smallest eigenvector. It sorts **ascending**, uses component-first arrays and optionally returns a full basis. Preserve input conversion, noise promotion, visualization and shape. Compare noise on/off, constant volumes and an oriented ramp. Select `vectors="smallest"` for a fiber or `"full"` for a basis. For ascending outputs reverse the leading eigenvalue axis and, for the full basis, the eigenvector axis as described in the [array contract](array-analysis.md). Keep XYZ in order.

## Median and extrema

The [implemented median](median.md) ranks an odd neighborhood with radius
`r` on each nonsingleton logical axis. StackProcessing uses zero exterior
and same-type planes for UInt8, UInt16, Int32, Float32, Int64 and UInt64.
Check radius zero, impulses, seams, thin volumes and oversized support.
Budget the [minimum or preferred typed scratch](median.md#preferred-integer-workspace)
per active call, plus output and any descriptor workspace. Require bitwise
agreement between selection and integer histogram paths.

**Historical reference conflict.** At radius one the old StackProcessing
C++ cube padded even singleton axes, so a lone UInt8 value 7 yielded 0.
The odd median now returns 7 in Rust, .NET and Python. Python's separate
[footprint plan](array-filters.md) counts every selected entry, defaults
to reflection and supports even sizes and origins. Keep qim3d validation
and Dask behavior in the consumer.

The [maximum](maximum.md) contract has an analogous proposed minimum with min replacing max. Test [1,4,2,9,3] → [1,1,2,2,3]. Pairwise extrema have no spatial halo.

## Compound morphology

Use [the binary line plan](binary-morphology.md) and canonical u8 values. For input A, let D and E denote a full dilation and erosion, and define difference as foreground in the first operand and background in the second. Preserve zero exterior at each line and the original domain at every stage.

| Public result | Required composition |
|---|---|
| Opening and closing | E then D, and D then E respectively |
| White and black top hat | A minus opening, and closing minus A |
| Gradient | D(A) minus E(A) |
| Contour | A minus radius-one E(A). The pinned code ignores fullyConnected. |

Propagate support backwards through both chains and take the union for branches. Retain the original only until both outputs align. Match serial and windowed forms including the partial tail. Exercise radius zero, both contour flags, a central hole and a boundary impulse. Avoid assuming idempotence for asymmetric even-length lines. Keep qim3d grayscale morphology on its own footprint, origin and border rules. Its make_hollow preserves intensities and filters.tophat and remove_background use separate background and inversion conventions.
