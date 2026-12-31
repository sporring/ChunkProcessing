# Whole-array local filters for qim3d

[Array revision 2](array-round-two.md) extends the original subset below with mixed-output filters, widened Sobel, per-axis extrema, integer splines and YX measurements.

Target the P1 filter requests in qim3d af59c52 (reviewed initially as b8a39d1 plus local requirements
edits). These are explicit dense YX or ZYX operations. No change to
StackProcessing b9f7a42b, its binary line morphology, normalized Sobel,
singleton-reduced median, XYZ Gaussian, .NET bindings or scheduling.

```python
plan = cp.median_plan(src.dtype, size=2)
work = np.empty(plan.workspace(src.shape), dtype=plan.dtype)
plan.apply_into(src, out, work)
cp.grey_plan("dilation", src.dtype, footprint=ball).apply_into(src, out)
cp.gaussian_into(src, 1.0, out, boundary="nearest")
cp.sobel_magnitude_into(floats, magnitude)
```

All calls follow the [Python borrow rules](../python.md). Nonempty, native,
C-order arrays, read-only input allowed, same output shape and dtype
except for [integer Sobel promotion](array-analysis.md#integer-sobel) and
[mixed Gaussian smoothing](dense-spatial.md#filter-axes).
Return out. Reject invalid arguments, unsupported types, overlap
and short or non-flat typed work before writes. Work may be oversized.
None allocates the specified scratch only. No image scans for eligibility,
padded images, threads, retained image pointers or per-plane callbacks.

## Neighborhoods

- `median_plan(dtype, size=None, footprint=None, origin=0, boundary="zero", cval=0, *, axes=None)`
- `grey_plan(kind, dtype, footprint=None, origin=0, boundary="zero", cval=0, *, size=None, axes=None)`
- `plan.workspace(shape) -> int` in elements of plan.dtype and
  `plan.apply_into(src, out, work=None) -> out`.

Use exactly one positive scalar or per-axis size or a nonempty Boolean
footprint with at least one active entry. Plans own immutable offsets,
independent of later footprint edits. Scalar size/origin expands to image
rank. Each anchor floor(size/2) + origin must be inside its axis.
Offsets are active index minus anchor, in array order. Widths fit positive
Int32. Resolve each physical coordinate with reflect (repeat endpoints),
mirror (omit duplicated endpoints), nearest (clamp), periodic (repeat the axis),
constant (finite representable typed cval, integral on integer images) or
zero (always zero).
Every vote counts, even on singleton axes. No synthetic-axis votes in 2D.

All eight numeric types and bool, nonzero mask bytes read true and stored
as 0/1. Float order is Rust total order including signed zeros and NaNs.
Keep SciPy fallback where this differs. Median selects sorted index
floor(count/2), including ties on Boolean images. Minimum, maximum and
erosion sample at the given offsets. Dilation negates offsets, including
the anchor shift for even supports. Opening is erosion then dilation,
closing the reverse. White_tophat takes source minus opening, black_tophat
closing minus source, with typed wrapping integer subtraction. Reject
Boolean top hats. The separate filters.tophat inversion and ball creation
belong to qim3d. Use lowercase operation names.

For full rectangles with any side above three, see the [separable path](array-analysis.md).
For other compound filters extend the intermediate afresh at physical edges.
The interior support is the sum of the two sets of offsets. Cache first
pass planes by logical index, using at most the active Z span in planes
(Y span in rows for 2D), capped by the vote count. If this would buffer the full image, use a
row cache of min(votes, max(1, total rows − 1)) rows instead. A
single-row image can still need one row. Median uses one
typed element per active vote. Single extrema use no pixel workspace.
Allow O(active votes) plan and row metadata. Centered reflected side-three
extrema and odd reflected cubes may use existing fast paths.

For sparse `Neighborhood::apply` and `rank`, keep offsets in
caller order, including repeated displacements. Sharing row lookups may
never drop votes or change the first propagated NaN. Limit flat compound
cache tags to one machine word per slot and median row metadata to one
word per vote. Use local storage for up to 128 entries per table
(including 5³ votes). Larger tables make one checked allocation of exactly
the requested entry count before writing. Count the local array separately
from caller scratch, at most 128 words for either table. No additional
pixel storage or changes to the workspace query.
Test both sides of the limit and repeated calls with reused scratch.
Mixed-output sparse extrema
require no heap or caller scratch. Reduce at most 128 pixels at a time
in source precision and convert only the winner to the destination type.
Rust callers can use `U: RankOutput<T>` for generic rank destinations.
The inter-pass encoding is private and requires no extra pixel buffer.
Test full and partial blocks, no interior, singleton axes, Int32 offset
extremes and all six boundary rules. Integer results and selected float bits
must agree exactly with direct coordinate-wise evaluation.

## Gaussian and Sobel

`gaussian_into(src, sigma, out, *, order=0, radius=None, scratch=None, boundary="zero", cval=0, axes=None)`
keeps the existing order-zero [Gaussian](gaussian-3d.md) and extends it
to all six boundary rules above. See [one sampled first partial](dense-spatial.md#single-gaussian-partial)
for nonzero order. Scalar or per-axis sigma and radius. Skip exact
zero sigma. Use zero sigma for unselected axes, explicit radius for a
custom truncation. Half-sample reflection remains the original fast path.
Use finite Float64 cval in each pass before the typed store. Center then
outermost-to-innermost symmetric pairs, Float64 fused multiply-add, typed
store after each active Z,Y,X pass (truncate and saturate integers).
The standard path needs at most max(0, active axes − 1) typed XY planes
plus taps. See [selected axes](dense-spatial.md#filter-axes) for reordered
passes, per-axis modes and the one-line workspace for mixed output.
Caller guarantees finite inputs and representable intermediate sums.
Compare exactly to sequential native calls. SciPy comparisons allow
one level per active integer pass, Float32 1e-6 absolute plus relative,
Float64 1e-10 each.

`sobel_magnitude_into(src, out, work=None)` accepts Float32 and Float64.
Reflect radius one on each real axis. Differentiate with [-1,0,1] then
smooth each other axis in increasing order with [1,2,1]. Compute taps
in Float64, store in source precision after every axis. Square and add
directions in array order in source precision then take the square root.
IEEE overflow is allowed. No normalization or pixel scratch. Unit ramps
give 8 (2D) or 32 (3D) inside and half at the ends. Float32 absolute and
relative tolerance 1e-5, Float64 1e-10. See [integer Sobel](array-analysis.md) for promotion and overflow. Keep Dask and
unsupported layouts with qim3d.

## Rust and private ABI

In `chunkprocessing::morphology`, reuse `Neighborhood { offsets, boundary, cval }` with
signed ZYX triples or `Rectangle { size, anchor, boundary, cval }` across
operations. Use `apply(src, op, dst)` or a named method such as
`minimum(src, dst)`. To pool storage, query `required_workspace(op, src.shape())`
in source elements and call `apply_with_workspace(src, op, work, dst)`. A `View<T,3>` and `ViewMut<U,3>` carry the
image extents independently of the footprint. Both views must describe
a complete dense image of equal shape, with local sample coordinates.
Reject gaps or shape mismatches with Layout before mutation. Ignore any
capacity beyond the views. Do not copy or repack. Use `minimum` or `erode` for Minimum, `maximum` for
Maximum, `dilate` for Dilation, `open` for Opening, `close` for Closing,
`white_tophat` and `black_tophat` for the two top hats. Only Neighborhood
offers `median`. Dilation reverses offsets even for an asymmetric anchor.
Use `rank(src, op, dst)` for a separate result type. Preserve
each kernel's existing scratch, validation and arithmetic. Use
`Gaussian::new(sigma)?.boundary(boundary)` with
`apply_with_workspace(src, work, dst)` for Gaussian smoothing and
`derivatives::sobel_magnitude_into(src, rank, dst)`. Matching contiguous views supply
three ZYX extents. Rank two uses a leading one, or a middle one for rolling
rows in compound morphology. Validate lengths and checked products.

For generic Rust callers, `T: derivatives::SobelSample` accepts the reflected
operator and `T: derivatives::WideSobel` accepts its widened integer variant.
Both write `ViewMut<T::Output, 3>`. The output type is part of the public
contract. Directional arithmetic and magnitude conversion are private and
selected at compile time. See [integer promotion](array-analysis.md#integer-sobel).

Private typed cp_v1_{neighborhood,gaussian_mode,sobel}_volume_SUFFIX
symbols take the standard dense dimensions and source span. Neighborhood
adds operation (median, minimum, maximum, dilation, opening, closing,
white_tophat, black_tophat numbered from zero), flat Int32 offset span
(length in scalars), mode and double cval. Gaussian adds sigma and
optional radius triples, mode and double cval. Modes follow the order
above starting at zero. Sobel adds rank. End with destination and, except
for Sobel, scratch span. Null plus zero denotes no scratch.

## Rust modules and physical boundaries

Import `convolution`, `derivatives` and `median` directly from `chunkprocessing`.
Gaussian and box smoothing use `convolution`, including `Gaussian`, `GaussianNumerics`,
`GaussianPass`, `gaussian_into`, `gaussian_windowed_into` and `convolution::Box`.
Sampled Gaussian derivatives use [`derivatives::GaussianPartial::new(sigma, orders)`](qim3d-extensions.md) with
`convolve` or `convolve_integer`. The filter selects the first-order specialization
internally and provides workspace queries for both destination types.
Use the same parameter record with zero orders for
`convolution::gaussian_propagate_into`. Preserve the existing crate-root
shortcuts, accumulation order, boundary and workspace rules across the move.
The Python, .NET and private C entry points keep their names and signatures.

Dense Gaussian and morphology operations share `types::Boundary`, also exported
at the crate root. For a nonempty axis the public `Boundary::map` maps
a signed coordinate onto that axis. In-range indices
pass through. One position before the first sample on a four-sample axis,
Reflect and Nearest select index 0, Mirror selects 1, Periodic selects 3
and Constant requests the caller's fill value. A singleton mirrors to
index 0. No padded buffer is needed. Window boundaries remain distinct
from physical image boundaries.
