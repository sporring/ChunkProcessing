# Point sets, registration and feature detection

**Status** — Draft from [API 158–228, 900–909 and 928–949](../stackprocessing.md), TinyLinAlg and the StackProcessing.Core modules below. See [common rules](../README.md#family-specifications). No matching qim3d point or serial registration API was identified. Its image warps and blob detection require separate adapters.

## Rust point and plane registration

Use `Point2<f64>` for XY and `Point3<f64>` for XYZ, including in `Match2`
pairs. Coordinates and distance units follow Cartesian order. Convert an
array with `Point2::from([x,y])` or `Point3::from([x,y,z])`. Do not
reinterpret a row or plane index as X. All operations below are synchronous Rust calls.

| Operation | XY plane | XYZ volume |
|---|---|---|
| Pair distances | `distance_plane_into(points, units, dst)` | `distances_into(points, units, dst)` |
| Unordered point sets | `matching_plane_distance(a,b)` | `matching_distance(a,b)` |
| Affine fit | `register_plane(fixed,moving,options)` | `register(fixed,moving,options)` |
| Map one point | `Affine2::transform` | `Affine3::transform` |
| Reverse direction | `Affine2::inverse` | `Affine3::inverse` |

Use the same matching, initialization, convergence and workspace rules below
in both dimensions. XY searches four row-major linear coefficients and two
translations. XYZ searches nine and three. Use one transformed list of
fixed points with no padding to a higher dimension. Do not retain earlier
planes. The caller chooses plane pairs, converts units, composes successive
maps and owns image storage. Reject nonfinite input or invalid options with
`Kernel`, empty fitting sets with `Extent` and nonrepresentable matching
distances with `Overflow`. A fit is a local search, with no uniqueness
guarantee for underdetermined point sets.

`Fit<Affine2>` and `Fit<Affine3>` store named [affine maps](linear-algebra.md). Forward maps fixed to moving. For example, a moving landmark at
(4,3) corresponding to fixed (2,2) under pure translation gives rows
`[[1.,0.,2.],[0.,1.,1.]]`. Apply these directly as the output-to-input
map of `resampling::affine_plane_into(moving, fit.forward, mode, dst)`. This uses
the existing YX plane sampler for any Scalar: contiguous origin-zero
views, independent shapes, nearest (half up) or bilinear, zero exterior,
one final store, no workspace or allocations. Check finite nonsingular rows
before mutation. An inverse must also have finite coefficients. RANSAC
continues to fit first point to second, typically moving to fixed, so
use `fit.transform.inverse()?` for sampling.

`fit_plane_translation(fixed, moving, radius, fraction)` estimates the integer
translation to apply to the moving XY plane. It returns `[dx, dy]` and
leaves both images unchanged. At output (x,y) sample the moving plane at
(x−dx,y−dy). For example, a feature one pixel farther right in the moving
plane yields `[-1, 0]`. Minimize the sampled mean squared difference on
the overlap. Scan increasing dy then dx and keep the first minimum.
A fraction of one visits every overlapping pixel. See the [serial section
rules](#serial-sections-and-manifests) for the sampling step.

## Planar linear algebra

`Matrix2<C>` contains XY rows. `SymmetricMatrix2<C>` uses `xx, xy, yy`
for both named fields and array conversions. Support `as_slices` and
`as_mut_slices` on symmetric fields. Both forms provide Float64
`determinant()` (ad − bc), `trace()` (a + d) and corresponding `_into`
operations over independent component slices of equal length. Assume
representable products. Call `matrix.transform(point)` for a new point or
`point.transform_in_place(matrix)` through `Transform`. A general matrix
accepts translation [tx,ty] with `with_translation`. No allocations.
Require exact hand-calculated integer examples, including reflections.

`SymmetricMatrix2<f64>::eigen()` returns descending eigenvalues and unit
eigenvectors as rows of a `Matrix2<f64>`. Reject nonfinite inputs. Use
the existing scaled Jacobi solver, coordinate axes for repeated roots.
For Float32 fields, `eigenvalues_into`, `eigenvector_into` and `eigen_into`
write two values, one XY direction (index 0 or 1), or six slices ordered
λ0, λ1, x0, y0, x1, y1. Largest absolute component positive with X first
on ties after rounding. Nonfinite samples produce NaNs locally. Verify
lengths before writes, reject invalid indices with `Bounds`. Check scaled
eigenpair residuals and orthogonality within 1e-12 for Float64 and 2e-6
for Float32. Use constant workspace and no allocation.

## Points and distances

StackPoints carries ordered f64 (X,Y,Z,Scale,Response) points. coordinatePoint and conversion from vectors initialize Scale and Response to one. Conversion to V3 discards both. Preserve ordering, including when flattening successive sets. VectorizedMatrix carries dimensions and row-major f64 values. Validate dimensions, checked product and exact payload length.

pointPairDistances collects all n points. Return a symmetric n × n matrix with zero diagonal and Euclidean distances after multiplying each coordinate difference by its positive axis unit. For a displacement (3,2,0) and units (1,2,1) expect 5. Budget 8n² output bytes plus points and any conversion copy. The reference constructs a rectangular array before vectorizing. A bounded destination version could fill both triangles directly. Test empty and singleton sets, repeats, unequal group sizes, wrong matrix lengths and overflow.

## Registration

- **Distance.** StackRegistration 63–157 uses ordinary XYZ Euclidean cost. Equal populations use Hungarian assignment and mean matched cost. Unequal populations use unit total mass per set, sorted pair costs and greedy transfer of remaining masses. This greedy route need not attain optimal transport cost. A single empty side gives positive infinity. Two empty sets give zero.
- **Unequal matching workspace.** For nonempty sets of sizes n and m, Rust `registration::matching_distance(a, b)` and the registration search order pairs by Float64 distance, then left index, then right index. Preserve the exact order of mass updates and Float64 accumulation. Reject an overflowing product or nonfinite distance. The checked row-major index `i*m+j` fits usize without narrowing either dimension. Budget one Float64 and one usize per pair (16 bytes on 64-bit targets), plus n+m Float64 masses. Sort in place and reuse these buffers across search evaluations.
- **Affine.** Apply p ↦ Ap + t, preserving point attributes. Use 4 × 4 homogeneous matrices with last row [0,0,0,1] within 10⁻¹². Check invertibility before using the inverse. imageCenter is (extent−1)/2 per axis. Keep the .NET seeded rigid generator, center and translation limit in the wrapper until sequence equivalence is tested.
- **3D fitting maps fixed to moving.** Start at identity plus moving centroid minus fixed centroid. Reject empty sets. Search the twelve parameters in source order, positive then negative increments. Accept strict decreases in distance. Shrink steps only on a sweep without improvement. Defaults are 200 iterations, linear step 0.05, translation step 1, minimum 0.0001 and factor 0.5. Require positive iterations and steps and factor in (0,1). Preserve transform, inverse, score, iteration count and convergence flag. The matrix stages select opposite directions. Do not silently substitute the separate regularized matched-point solver.
- **2D RANSAC maps moving to fixed.** StackRansac draws seeded distinct triples and fits affine matches. Include Euclidean errors ≤ maxAlignmentError. Require positive sample and iteration counts and minimum inlier ratio in (0,1]. Rank qualifying models by most inliers then least mean error, retaining the first exact tie. Refit on inliers if possible. Insufficient samples yield None. Keep generic callback execution and random draws in the host. Budget the input, candidate and best inlier sets.

**Proposed checks.** Translate a nonsymmetric tetrahedron by (+3,−1,2) and verify both matrix directions, round trips and the initial objective. Verify a noncommuting scale and translation, malformed last row, singular inverse, unequal sets with ties, collinear triples, a seeded outlier and an exact error cutoff.

## Serial sections and manifests

StackSerialSections 253–328 estimates integer translations between **adjacent** equal-size depth-one planes. The first is identity. For each dy then dx from −radius through +radius compare fixed(x,y) with moving(x−dx,y−dy) on overlap. Use step max(1,round(1/max(10⁻⁶,pixelFraction))) per axis. Minimize mean squared difference, skipping empty overlap and keeping the first tie. Require pixelFraction in (0,1]. The method and scale arguments are unused here. The emitted manifest holds the pairwise shift for that plane. Any cumulative composition must be a separate explicit step.

Preserve plane index, 3 × 3 homogeneous matrix and dimensions. Compute bounds over transformed corners. For application use output coordinates plus the bounding origin, inverse map, round to nearest with midpoint to even, and return background outside. Reject singular transforms. serialTrans and serialTransManifest select one side of a pair. Release the other side as appropriate. Budget previous and current planes for estimation. Global bounds require stored transforms and replay or supplied geometry before output.

StackManifest owns versioning, coordinate system, grid, item kinds, members, names, paths, replacement and sidecar persistence. Keep grid index and physical transforms distinct. For column vectors compose left × right. The moving item's world transform is fixed-to-world × fixed-from-moving. Check a translated grid with unequal spacing, manifest round trip, missing plane behavior and mixed image/point items. Test three successively shifted sections to distinguish adjacent shifts from accumulated offsets and a constant image to expose tie order.

## Keypoints

StackPoints 547–1044 uses typed 3D windows with zero Z padding, positive stride s and response arrays. Emit ordered PointSets with scale and response for interior candidates within the emission interval. The source stores **window-local Z** in the point. Pin the mapping to global indices on later windows before enabling tiled dispatch. Never change origins implicitly.

| Detector | Response and selection |
|---|---|
| dogKeypoints, siftKeypoints | σ₀ > 0, scale factor > 1, at least four levels. Subtract lower Gaussian level from the next higher one in f64. Require absolute contrast ≥ threshold and strict minimum or maximum across spatial and available adjacent scale neighbors. Use the lower σ as scale. The SIFT alias produces the same points without descriptors. |
| logBlobKeypoints | f64 σ² times absolute discrete Laplacian after smoothing |
| hessianKeypoints | f32 σ⁶ times absolute determinant for blob. For absolute eigenvalues a ≥ b ≥ c use bc/(a+10⁻¹²) for tube or vessel, ac/(b+10⁻¹²) for sheet. Preserve aliases and reject unknown modes. |
| harris3DKeypoints | f32 smoothed gradient products M, det(M) − k trace(M)³ |
| forstner3DKeypoints | f32 zero for trace ≤ 10⁻¹², otherwise det(M)/trace(M) |
| phaseCongruencyKeypoints | f64 absolute Laplacian divided by gradient magnitude + 10⁻⁶ after smoothing |

Except for DoG use positive σ, strict spatial maxima and response ≥ threshold. For Harris and Förstner use positive integration scale ρ and window scale max(σ,ρ). For these two use the [composite support contract](keypoints.md) with both radii plus two. Earlier inventory Z padding p is ceil(3 × largest scale) + 1 for DoG and + 2 otherwise. Budget W × H × (s+2p) times each simultaneously live scalar field, including scale levels, derivatives, products and response. The source materializes windows. Check composite support before assuming this padding makes all tilings identical.

qim3d detection.blobs uses scikit-image, optional inversion, overlap controls and ZYX centers with radius σ√3. Its Boolean raster is a different result. Preserve that route. Test an isolated bright and dark blob, plateau ties, adjacent scales, a later slab seam, zero stride and invalid levels. Compare coordinates, response, order and scale before any rasterization.
