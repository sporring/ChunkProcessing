# Spatial rank in Rust

An XY image has shape [height,width]. A ZYX volume with depth one retains
its third axis. An output plane of a 3D stencil still needs Z neighbors.
Choose the rank from the source view and require matching destinations.
Use XY for mathematical components and YX for array axes. These contracts
extend the Rust core at 09978fd. Consumer binding changes are a separate phase.

## Storage and filters

* `Vector2([x,y])` holds independent components like `Vector3`. Borrow fields
  through `as_slices` and `as_mut_slices`. Check lengths before writing
  Float32 magnitudes, squared magnitudes, dot products and basis projections.
* Complete `convolve_into`, `correlate_into`, `convolve_axis_into`,
  `Kernel::new`, `Kernel::separable`, `Gaussian::new`, `Box::new` and
  `median::median_into` accept YX views. Convolution reverses both axes,
  correlation neither. Supply X,Y kernels in pass order for separable
  filtering and YX for arrays of scales or radii. No Z votes or Z rounding.
  Use the existing coefficient, accumulation, conversion and edge rules.
  Reject active Z stencils on XY. Preserve fixed kernel striding. Scratch
  for two separable passes is one intermediate plane. Median ignores
  singleton axes, with the same exact ranks as its depth-one kernel.
* Minimum and maximum already accept YX axes. Ball erosion, dilation,
  opening, closing and top hats use a disk on YX, including the XY
  decomposition for approximate passes. Packed binary passes preserve
  row boundaries. Rectangle widths and anchors follow image rank.
  A YX footprint has no Z offsets. Preserve existing workspace queries
  and absence of implicit mask conversion.
* Reuse existing ZYX loops only after excluding Z support. Promotion changes
  descriptors only. No promise of arbitrary tiled execution for prepared
  filters whose volume kernels require full XY. Keep existing advanced
  3D window and plane calls. No scheduling or cross-call state.

## Derivatives and detectors

* `partial_into` indexes axes Y=0, X=1. `Partial` supports X/Y orders 1–6.
  `GaussianPartial` accepts per-axis YX orders and scales. Normalized
  `sobel_into` uses right minus left smoothed by [1,2,1]/4 along Y
  and the transposed rule for Y. Return the Euclidean magnitude with zero
  exterior. Keep the existing rank-aware raw and wide Sobel profiles.
* `gradient_into(src,boundary,Vector2([dx,dy]))`,
  `hessian_into(src,boundary,SymmetricMatrix2 {xx,xy,yy})` and
  `laplacian_into(src,boundary,dst)` operate on Float32 samples. Use
  centered differences (next−previous)/2, (previous−2 center)+next,
  XY by applying Y to X differences and Laplacian XX+YY. Apply the
  chosen boundary only at physical edges. Windowed forms accept split
  YX tiles and require the one-pixel support, including corners for XY.
* `structure_tensor_into(src,sigma,rho,dst)` smooths on X and Y,
  differentiates, forms XX, XY, YY products, then integrates each by
  the second XY Gaussian. Scales are optional (sigma,radius) pairs.
  Zero scale is identity. Use compact Float32 taps and zero exterior.
  For the requested tile expand by the integration radius, then one,
  then the initial radius, clipping each time to the domain. Let W, P
  and S be the widths of the output, gradient and smoothed regions.
  Let H be the domain height and A and B be the initial and integration
  tap counts (zero when inactive). The planar scratch in Float32 elements
  is `S*(min(H,A)+min(H,3)) + P + 3*W*min(H,max(1,B))`.
  Reuse `StructureTensor` with caller workspace. No Z gradient or dummy
  fields. `harris_response2_into(matrix,k,dst)` returns det − k trace².
  `forstner_response2_into(matrix,dst)` returns det/trace or zero for
  trace ≤ 1e−12. Components are disjoint Float32 slices of equal length.
* `View<T,2>::extrema()` and `extrema_into(first_cell,dst)` find stationary
  points without a threshold or preliminary discrete peak. Use the same
  interior, relative tolerance and ownership rules as [3D](stationary.md).
  Evaluate centered partials at vertices in Float64. Split each square
  on its low-low to high-high diagonal. Solve both affine systems for
  simultaneous zero gradients, skipping singular and non-isolated roots.
  Share diagonal hits once. Cell owners include low edges and the final
  high edge only. Interpolate the three Hessian entries over that same
  triangle (`hessian_at`). Return `CriticalPoint2` with XY position,
  descending eigenvalues and minimum, maximum, saddle or degenerate kind.
  Exclude the outer pixel ring. A dimension below four gives no hits.
  Batch storage holds at least two records, no allocation except the
  collecting convenience call. Scan cells in YX order.

Validate sizes, origin, required halo and workspace before writes. Reject
invalid ranks and axes. Reject nonfinite derivative samples during subpixel
scans, discarding a partially written batch on error. Use hand-computed
integers and masks, Float32 absolute plus relative tolerance 2e−5, scaled
quadratic extrema tolerance 1e−11 and exact partition agreement. Keep all
3D regression tests, particularly the depth-one boundary cases.

Planar Float32 score images support `fast_extrema` and `scale_extrema`
with their reusable `_into` forms. Return Point2 pixel centers in scan
order, skipping the outer border. Compare eight neighbors strictly, plus
nine per adjacent scale, using the existing volume contrast and NaN rules.
For Gaussian line passes, [0,1] means Y then X. Reject duplicate axes.
