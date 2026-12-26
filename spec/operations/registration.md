# Point sets, registration and feature detection

**Status** — Draft from [API 158–228, 900–909 and 928–949](../stackprocessing.md), TinyLinAlg and the StackProcessing.Core modules below. See [common rules](../README.md#family-specifications). No matching qim3d point or serial registration API was identified. Its image warps and blob detection require separate adapters.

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

StackSerialSections 253–328 estimates integer translations between **adjacent** equal-size depth-one planes. The first is identity. For each dy then dx from −radius through +radius compare fixed(x,y) with moving(x−dx,y−dy) on overlap. Use step max(1,round(1/max(10⁻⁶,pixelFraction))) per axis. Minimize mean squared difference, skipping empty overlap and keeping the first tie. Require pixelFraction in (0,1]. The method and scale arguments are unused here. The emitted manifest holds the pairwise shift for that slice. Any cumulative composition must be a separate explicit step.

Preserve slice index, 3 × 3 homogeneous matrix and dimensions. Compute bounds over transformed corners. For application use output coordinates plus the bounding origin, inverse map, round to nearest with midpoint to even, and return background outside. Reject singular transforms. serialTrans and serialTransManifest select one side of a pair. Release the other side as appropriate. Budget previous and current planes for estimation. Global bounds require stored transforms and replay or supplied geometry before output.

StackManifest owns versioning, coordinate system, grid, item kinds, members, names, paths, replacement and sidecar persistence. Keep grid index and physical transforms distinct. For column vectors compose left × right. The moving item's world transform is fixed-to-world × fixed-from-moving. Check a translated grid with unequal spacing, manifest round trip, missing slice behavior and mixed image/point items. Test three successively shifted sections to distinguish adjacent shifts from accumulated offsets and a constant image to expose tie order.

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
