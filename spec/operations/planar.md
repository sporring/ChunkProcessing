# Spatial rank in Rust

An XY image has shape [height,width]. A ZYX volume with depth one retains
its third axis. An output plane of a 3D stencil still needs Z neighbors.
Choose the rank from the source view and require matching destinations.
Use XY for mathematical components and YX for array axes. These contracts
extend the Rust core at 09978fd. The final section covers consumer bindings.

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

## Components, object editing and distance

The Rust [object operations](objects.md) accept YX views as well as ZYX.
Use the same names, destination types, argument order and workspace forms.
The logical rank determines connectivity and the meaning of the exterior.

* `connected_components_into(src,dst)` uses four neighbors.
  `label_into(src,connectivity,dst)` accepts 1 (four) or 2 (eight).
  Reject 3 for a plane. Label nonzero pixels in first YX occurrence order
  after resolving equivalences. Keep zero background. Use
  `label_workspace_len(shape)` parents for UInt32, or
  `slab_parent_len::<L>(shape)` for a wider label type. The bound is
  ceil(N/2)+1. Bounding boxes have exclusive YX stops.
* `remove_small_objects(src,limit,dst)` and
  `fill_holes(src,limit,value,dst)` use four neighbors and inclusive limits.
  **The XY image border acts as a closing line for planar hole filling.**
  Every connected set of zeros, including a corner or the full image,
  qualifies when its area is at most the limit. The line adds no pixels.
  Keep original values elsewhere. The 3D rule still excludes components
  touching any physical face, even at depth one. Windowed labeling and
  editing borrow the complete domain, including across X and Y seams.
  Use the existing labels, parent and size arrays for allocation-free calls.
* `edt_into(src,dst)` writes exact Euclidean distances to the nearest
  zero site in Float64. For an all-foreground plane the compatibility
  site is (Y,X) = (−1,0). Reuse the destination and a longest-axis line
  of Float64 triples with `edt_with_workspace_into`.
* `signed_distance_into(src,radius,dst)` uses real opposite-class samples
  within the image. No virtual frame applies in XY. The closing rule
  affects only hole filling. Foreground distances are negative. Missing
  opposite samples and distances at least the positive radius yield NaN.
  The existing 3D contract includes two virtual Z background planes.
  On YX, `distance_input_range(shape,first,count,radius)` returns the
  clipped row interval needed for full-width output rows. Supply it to
  `signed_distance_windowed_into` or `DistanceWorkspace::signed_windowed_into`.
  `distance_scratch_for(shape,count,radius)` reports Float64 counts for
  a field of width × min(height,count+2×radius) and three times the
  longest local axis for the line. No borrowed pointers persist.

Validate rank, coverage, extents and scratch before writes. Require exact
labels and bytes, matching NaN positions, Float64 EDT error at most 1e-12
on small fixtures, and matching Float32 square roots for signed distances.

## Resampling and Fourier transforms

* `crop_into(src,offset,dst)` and `crop_windowed_into` use YX offsets for
  planes. `resize_into(src,mode,dst)` and `resize_windowed_into(src,shape,mode,dst)`
  align the first and last sample centers. A singleton input or output
  axis selects coordinate zero. Nearest ties select the larger index.
  Linear interpolation evaluates X then Y, with the existing conversion
  on the result. Check all required input coverage before mutation.
  Variable-width tiles and row strips require no packing or scratch.
* `resample_into` and `resample_strided_into` accept YX views, shapes and
  element strides. Use `Mapping::from(Affine2)`, zoom or
  `Mapping::Points(None,y,x)`. Reject explicit Z points and affine maps
  that mix Z with XY or move the plane out of Z = 0. Keep existing fill,
  rounding and pixel support. The same applies to the four resampling
  methods of `Spline`. For YX, set rank to two. The workspace query counts
  one Float64 field with twelve extra samples at each end of X and Y
  for nearest or grid-constant extension, none for constant extension.
  No Z padding, filtering or interpolation. Keep existing rank-two
  spline support for the adapters' depth-one descriptors.
* With the fft feature, `forward_into`, `inverse_into`, their in-place
  forms, the preserving and destructive real transforms and
  `Plan::real` and `Plan::complex` accept YX. Packed Float32 and Complex32
  use the existing X then Y forward transform, negative phase and
  inverse normalization by height times width. Real spectra have shape
  [height,width/2+1] with integer division. Destructive transforms can
  overwrite the source. Preserving forward needs an X row, preserving
  inverse copies the spectrum. Planned calls use caller scratch.
  `shift_into` circularly moves the origin to [height/2,width/2].
  No Z transform is required.

For example, resizing [[0,2],[4,6]] to 3 × 3 with linear interpolation
gives center 3. Check exact nearest and dyadic bilinear results, spline
grid reconstruction to 1e-10 for small Float64 inputs, and small FFTs
against direct Float64 DFT sums and round trips to 2e-5 absolute error.
Check seams, shape errors, guards, singleton axes and allocation-free
workspace calls. Rank-three conventions remain unchanged.

## Python and .NET, numerical API revision 11

Infer rank from NumPy arrays. In .NET overload on Shape2(height,width)
or Shape3(depth,height,width). Use 2 and 3 for dimension-specific records,
component counts or named methods. Keep the existing 3D entry points.
A 3D single-plane input keeps its Z axis. Never infer rank from depth.

* Python accepts dense YX for minimum, maximum, median, convolve,
  correlate, convolve_axis, crop, resize, affine, derivative, laplacian,
  structure_tensor, signed_distance and edit (the existing _into calls).
  Axes are in array order. Use gradient2_into(src,(dx,dy)),
  hessian2_into(src,(xx,xy,yy)), sobel2_into(src,out), and the corresponding
  3 names for volumes. Preserve Python Gaussian, neighborhood and sampling
  plans. Use fft_plan((h,w),real=True) for packed complex spectra.
* .NET overloads use the corresponding Shape2 with row-major spans.
  GradientInto, HessianInto and StructureTensorInto take separate writable
  spans in the same component order. Tensor workspace and distance queries
  count rows for YX. Keep Plane descriptors for borrowed rows with the
  global first row in the index slot. Only the leading axis is split.
  The complete-image and windowed calls share boundary and scratch rules.
* Use Python `disk_into` or .NET `DiskInto` for scalar YX disk morphology.
  Both take a radius 0–32 and zero exterior. Approximation uses the XY
  directional passes and their even-length anchors. PackedZonohedralInto
  uses the same approximation on packed rows. RectangleInto needs six
  times the longer side in scratch samples. For sparse YX offsets use
  NeighborhoodWorkspaceLength. GaussianPartialInto accepts Float32 or
  Float64 with YX scales and orders, at least one order positive.
  SampleInto takes Float32 or Float64, paired Float64 row and column
  positions, order 0 or 1 with empty scratch, or 2–5 with one image of
  Float64 coefficients. Use constant exterior. BoundingBoxesInto returns
  half-open YX bounds indexed by positive label minus one.
* Use CriticalPoint2 / critical_point_dtype(2) for XY stationary points
  (two Float64 coordinates, two descending eigenvalues and UInt64 kind).
  ExtremaInto / extrema_into return written count and optional next cell,
  HessianAtInto / hessian_at return XX,XY,YY. For discrete Float32 extrema
  use fast_extrema_into and scale_extrema_into with a contiguous N by rank
  native unsigned index array, XY or XYZ. Return only the initialized prefix.
* Float32 planar field calls use separate component spans. Harris response
  is det − k trace², Förstner response is det/trace above the trace cutoff.
  Magnitude, squared magnitude, dot and projection operate on XY vectors.
* Borrow active buffers synchronously with no pixel conversion or padding.
  Check types, lengths, ranks, overlap and disjoint scratch before writes.
  Rank-insensitive kernels may use a unit descriptor axis. The planar
  neighborhood, tensor, object and signed distance kernels must use rank
  two. No changes to ABI 3 layouts. Require matching API revision before use.
  Test guard values, invalid inputs, numerical oracles, partial rows and
  identical bytes across seams. Measure steady-state application cost
  outside the test suite, checking outputs first.
