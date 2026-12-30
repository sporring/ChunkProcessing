# Whole-volume segmentation and resampling

[Array revision 2](array-round-two.md) extends the original subset below with mixed-output filters, widened Sobel, per-axis extrema, integer splines and YX measurements.

Target qim3d 5671d72, especially segmentation, warping, slicing, aggregation
and OME-Zarr. Follow the [Python borrow rules](../python.md). Use nonempty
C-order arrays, one synchronous call, no pixel conversions or implicit
copies. Validate dimensions, element counts, dtypes, writable outputs,
workspace and aliasing before writes. Return the supplied output unless
specified. Keep public defaults, slice objects, random choices and unsupported
cases in qim3d. No changes to StackProcessing's banded distance or geometry.

## Global ZYX operations

```python
parents = np.empty(cp.label_workspace_len(mask.shape, 2), np.uint32)
labels = np.empty(mask.shape, np.int32)
n = cp.label_into(mask, 2, labels, parents)
lo = np.empty((n, 3), np.intp)
hi = np.empty_like(lo)
valid = np.empty(n, bool)
cp.boxes_into(labels, n, lo, hi, valid)
cp.edt_into(mask, distances, np.empty(3 * max(mask.shape), np.float64))
```

* `label_workspace_len(shape_zyx, connectivity)` and
  `label_into(src, connectivity, labels, parents) -> count` use the eight
  scalar types or Boolean. Nonzero is foreground, including NaN. Connectivity
  1, 2 and 3 includes faces, then edges, then corners (6, 18, 26). Zero
  background, compact positive IDs by first occurrence in ZYX scan order.
  Use Int32 for N < 2³¹ − 2, otherwise Intp. Parents are flat UInt32 or
  Uintp respectively. All provisional starts are face-independent, so
  ceil(N/2)+1 entries suffice for every connectivity. Reuse label storage
  during union and compaction. No temporary mask. Rust
  `morphology::label_windowed_into(window, connectivity, parents, dst)`.
* `boxes_into(labels, max_label, starts, stops, present)` accepts Int32 or
  Intp. Ignore nonpositive IDs and IDs above max_label. Write Intp tables
  (max_label, 3) in ZYX, lower inclusive and upper exclusive, and Boolean
  presence (max_label,). Row i describes ID i+1. Missing rows are zero,
  including all gaps after mutation. Return the three arrays. Zero rows
  are valid. Rust `morphology::bounding_boxes_into(labels, starts, stops, present)`
  borrows a contiguous zero-origin `View<L, D>` and writes two tables of
  `[usize; D]` rows and one presence byte per row. Rust infers D (1–4)
  from the view and tables. Coordinates follow array indexing order, with
  inclusive starts and exclusive stops. For example, a single label at
  [1, 2] in a YX image has bounds [1, 2] to [2, 3]. A singleton Z axis in
  a ZYX volume is retained. Reject unequal table lengths, nonzero origins
  and noncontiguous storage before writing. Scan once using O(D) local
  storage, with no heap allocation. Python retains YX and ZYX support.
  Only the private YX ABI carries a trailing 1, removed by the adapter.
* `edt_into(mask, distances, work=None)` uses the label input types and
  writes exact unsigned unit-grid Float64 Euclidean distances to the
  nearest zero. For all foreground use the SciPy convention of a single
  site at (−1,0,0). Three separable squared-distance passes reuse output,
  followed by sqrt. One flat Float64 envelope of 3 × longest axis elements,
  allocated if omitted. Rust `morphology::edt_with_workspace_into(src, line, dst)`
  takes a `View<T, 3>` for `T: OrderedSample`, `&mut [[f64; 3]]` with at
  least `max(src.shape().extents())` triples and a `ViewMut<f64, 3>`.
  No feature indices, signed band, sampling parameter or watershed here.

Both Rust operations borrow complete, contiguous, zero-origin images.
Extents come from the source view. Ignore unused backing capacity.
Reject shifted origins with `Bounds`, row or plane gaps with `Layout`,
unequal EDT extents (even at equal sample counts) with `Layout`, and
short line storage with `Workspace` before writing scratch or outputs.
Neither operation allocates, repacks or retains a borrow. Python and the
private C signatures stay unchanged.

## Sampling

```python
plan = cp.zoom_plan(src.shape, out.shape, src.dtype, 1, "grid-constant", 0, True)
plan.apply_into(src, out)
cp.sample_into(src, coords, 1, "nearest", 0, samples)
turn = cp.rotate_plan(src.shape, src.dtype, 30, axes=(1, 2))
turn.apply_into(src, np.empty(turn.output_shape, src.dtype))
```

* `zoom_plan(input_shape, output_shape, dtype, order=1, boundary="constant", cval=0, grid_mode=False)`.
  The caller rounds each input length times its factor to nearest even.
  For output index i, lengths n to m, use i × ((n−1)/(m−1)) or zero
  for m=1. Grid mode uses (i+0.5) × (n/m) − 0.5. Do not clamp endpoint
  roundoff before the exterior test.
* `affine_plan(input_shape, output_shape, dtype, matrix, offset, order=1, boundary="constant", cval=0)`
  uses inverse array-order coordinates, matrix times output index plus offset.
  `rotate_plan(input_shape, dtype, angle, axes=(1,0), reshape=True, order=1, boundary="constant", cval=0)`
  sorts two distinct normalized axes, uses degrees and the inverse plane
  matrix [[cos,sin],[−sin,cos]]. Expanded lengths round the projected
  full extents half up. Align (length−1)/2 centers. Exact quarter turns.
  Accumulate inverse coordinates with Float64 fused multiply-add from
  the offset in ZYX order.
  Plans expose output_shape and apply_into(src, out), without image scratch.
* `sample_into(src, coords, order, mode, cval, out)` accepts one Float64
  coordinate array per input axis, or a stacked leading axis. Each component
  matches the output shape (rank 1–3). Reject nonfinite coordinates.
  Zoom and affine generate coordinates in Rust without coordinate fields.
* Rust `resampling::resample_into(src, mapping, options, dst)`
  uses YX or ZYX with leading unit Z for YX. Same-type numeric input and
  output. Boolean supports nearest only. Order 0 selects floor(x+0.5).
  Order 1 sums products in ZYX order in Float64. Match ndimage integer
  stores with half ties away from zero and saturation. Use finite samples
  with representable floating results. Nearest clamps individual tap indices, constant
  fills outside the closed center domain, grid-constant fills individual
  exterior taps. Require exact integer fixtures and floating agreement to
  2e−6 (Float32) or 2e−12 (Float64) absolute plus relative tolerance.
  Keep [endpoint resize](geometry.md) unchanged. Higher spline orders,
  empty output and strided channel views remain outside this subset.

## Filter axes

Add keyword-only axes=None to median_plan, grey_plan and gaussian_into.
Normalize negative axes and reject duplicates and out-of-range indices.
Sizes, origins and footprint dimensions refer to selected axes. Excluded
axes have unit support. For dilation and compound morphology with an
explicit footprint, require increasing axes. An asymmetric 2×3 footprint
with axes (2,0) disagreed with SciPy 1.18.1 for dilation and opening,
while the corresponding rectangular size and rank filters agreed. For Gaussian, sigma and radius refer to the selected
axes in pass order. Preserve existing bounded ZYX execution for increasing
axes. For reordered axes, per-axis modes or mixed output, use
`convolution::gaussian_lines_with_workspace_into(src, &plan, axes, work, dst)`.
The binding maps a scalar rule or one per selected axis to
`plan.boundaries([z, y, x])` using `Boundary::Constant(cval)` for constant axes. The axis permutation
sets the execution order independently. The ordered path uses one
flat scratch line of max(shape) output elements, even for one pass. Each
later pass copies a line from the preceding result into scratch before
overwriting it. Allow fixed blocks of 64 output elements and 64 Float64
accumulators plus the usual tap storage.
The usual same-type ZYX path with a scalar mode retains its plane bound.

Under the [dtype policy](../scalar-types.md#qim3d-dtype-policy), accept
UInt8 or UInt16 to Float32 or Float64 Gaussian when at least one sigma
is positive. The supplied destination selects precision. Preserve fractions
through each axis with Float64 fused symmetric sums and one store to
destination precision per pass. Integer sources are exactly representable.
No cast image, integer intermediate, reverse conversion or general
output_dtype option. Require finite values and representable sums. Compare
against separate typed passes with the floating tolerances above. Reject
mixed all-zero calls because these only request a cast.

## Single Gaussian partial

The keyword `order=0` preserves smoothing. For one first partial specify
one 1 and otherwise zeros in selected-axis order, e.g.
`cp.gaussian_into(src, 1, out, order=(0, 0, 1), boundary="nearest")`.
Require matching Float32 or Float64, YX or ZYX, increasing axes, and one
shared [boundary rule](boundary.md), including a finite constant. Use the same typed XY plane bound as smoothing.
Skip exact zero sigma, including a zero scale on the requested axis.
On an active derivative axis use the normalized smoothing weights G at
the chosen radius. Sum d G(d) / σ² times (sample(+d) − sample(−d))
by Float64 FMA with d decreasing to 1. Radius zero gives zero.
Rust uses one `derivatives::GaussianPartial` for first, higher and mixed partials.
For example, `GaussianPartial::new([1.; 3], [0, 0, 1])?.convolve(src, dst)?`
differentiates along X. Expose no separate first-partial function.
For floating output, `required_workspace(shape)` returns the preferred number
of output elements. For a single order-one request with active axes in
ZYX order use one XY plane per intermediate, at most two. This includes
zero temporary samples for zero or one active axis. Otherwise use the
longest axis in samples. `convolve` supplies this storage automatically.
`convolve_with_workspace(src, work, dst)` uses the optimized plane path when
eligible and enough space is available. One longest line also suffices,
including for a smaller caller budget. Reject shorter buffers unless the
plane path fits. Coefficient vectors are separate and allocated once per
active axis per call. Keep the existing binding scratch contracts.
Use identical first-order coefficients (G(d) × d) / σ² and accumulation
order regardless of scratch capacity. Require identical finite output bits
for either route, checking each axis, boundaries, odd widths and skips.
For normalized images compare to SciPy within 2e−5 Float32 or 1e−10
Float64 absolute plus relative tolerance.

## Integration and limits

Run [independent array tests](../../bindings/python/test_spatial.py)
without SciPy and the [optional differential sweep](../../reference/qim3d/spatial.py)
against SciPy 1.18.1. The [local timing report](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/SPATIAL.md)
covers the kernel calls and Python construction of slice lists. See the [whole-array extensions](qim3d-extensions.md) for
nearest-exterior weights, shear, opt-in floating and integer splines, non-flat
morphology and mixed derivatives. Keep unsupported layouts, rank-filter
mode tuples and exceptional rank inputs on existing host routes. Match the private adapter and native build.
Removing SciPy imports or dependencies from qim3d is separate host work.

## Sampling source layout

Keep the common mapping and stride checks in [coordinates.rs](../../crates/chunkprocessing/src/resampling/coordinates.rs).
The [64-bit point sampler](../../crates/chunkprocessing/src/resampling/integer64.rs)
and [spline evaluation](../../crates/chunkprocessing/src/resampling/spline.rs)
are private siblings in the same directory. Import `Mapping`, `Options`,
`Interpolation`, `Spline` and the resampling functions from
`chunkprocessing::resampling`. Each operation retains its own boundary,
coordinate and workspace rules.
