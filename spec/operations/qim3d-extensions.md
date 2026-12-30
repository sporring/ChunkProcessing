# Whole-array extensions for qim3d

[Integer derivatives, exceptional floats and sampling views](qim3d-buffers.md) extend the dense defaults below.

Target qim3d 55068cb and SciPy 1.18.1. Use [whole-array borrows](../python.md)
and [spatial conventions](dense-spatial.md). Check shapes, types, writable
destinations, disjointness and workspace before writes. Return the supplied
output. No new StackProcessing rules. Use matching native and Python builds.

## Exterior weights and shear

For linear nearest-exterior sampling and affine maps, compute weights from
the original finite coordinate, even outside [−1,n]. Clamp each integer
tap independently. Preserve the existing Float64 ZYX product and summation
order and integer half-away stores. Never modify borrowed coordinates.
At [5.1,4.5,−0.6] on the UInt16 handover volume the repeated edge samples
18419 and 37052 give 27735 after rounding. Collapsing weights gives 27736.

`shear_plan(shape, dtype, shifts_zyx, order=1, boundary="nearest")` accepts
nonempty ZYX, the same sample types and orders 0 and 1 as zoom, and
a signed integer 3×3 matrix of shifts with zero diagonal and magnitudes
at most 2⁵². Row = displaced axis, column = driving axis. Use
`plan.apply_into(src, out)` with equal shapes and types. Convert the
amplitudes to one affine map before traversal. Each shift s on a driving
axis of length n contributes slope 2s/(n−1) and offset −s. For n=1 the
slope is zero and the offset remains −s. Add identity on the diagonal.
Use the same Float64 fused coordinate calculation as `affine_plan`. No
coordinate fields, endpoint overrides or extra passes. Require identical
outputs to the equivalent affine plan, including for strided inputs.

This replaces separate linspace rounding. At ZYX (0,3,3) on shape (3,6,9)
with shifts [[0,3,2],[-3,0,1],[0,-2,0]], the exact coordinates are
(0.1,5.75,2.6). With UInt16 values [[30799,21077],[42699,28422]] at
`[:2,5,2:4]`, nearest exterior and linear interpolation give 25882.5.
Round to 25883. The previous linspace path returned 25882.

## Floating eligibility

`float_bounds(src)` returns (finite_min, finite_max, has_nonfinite,
has_negative_zero). Accept nonempty Float32/64 of rank 1–4, including
read-only views. Both extrema are NaN if no finite sample exists. Use
`resampling::float_bounds(&[T])` for Float32 and Float64 in one pass with constant storage and no image
mask. Flags are independent of extrema. Never cache across calls. Keep
total-order ranks and extrema unchanged. Hosts should route exceptional
rank inputs and unsafe magnitudes to their existing implementation. The
scan is optional and its cost must be measured before automatic selection.

## Gaussian derivatives

`gaussian_derivative_into(src, sigma, out, *, order, axes=None, radius=None,
boundary="zero", cval=0, scratch=None)` extends the existing one-partial
subset. Same-type Float32/64 or [integer to floating](array-round-two.md) YX or ZYX. Accept any nonempty distinct axes
in specified order, scalar or per-selected-axis orders 0–6, modes, sigmas
and radii. Use the existing five Gaussian modes. Require at least one
nonzero order. Skip zero sigmas. Default radius floor(4σ+0.5). For positive
sigma use normalized sampled smoothing taps G and factors
P₀=1, P₁=d/σ², Pₖ=(d Pₖ₋₁−(k−1)Pₖ₋₂)/σ² at positive offset d.
Multiply G by P, rejecting unrepresentable taps before writes.
For order one, multiply G(d) by d before dividing by σ². Derive the
coefficients once, outside the pixel loop. An odd center and underflowed
zero weights contribute zero without division. When a scale power would
overflow or underflow, use successive scaling by σ for representable
coefficients. Never clamp a positive scale to a fixed epsilon. For
higher orders the equivalent Hermite recurrence on d/σ keeps the scale
factor outside the polynomial. Check σ = 1e−200 and 1e155 with explicit
radius one. Require a zero first partial for the tiny scale and a
nonzero subnormal weight near 1e−310/3 for the large scale. Pair
samples by parity with positive slope for a first derivative. Accumulate
in Float64 by fused multiply-add, center then farthest pairs first,
store to output precision per pass. Use one output-typed line of
max(shape) elements, allocated if omitted, plus tap storage. The Rust
[`derivatives::GaussianPartial`](dense-spatial.md#single-gaussian-partial)
accepts matching packed views and can also use the optimized XY plane path.
For example, `GaussianPartial::new([1.; 3], [0, 0, 1])?` differentiates
along X and smooths along Z and Y. Reject negative or nonfinite scales and
orders above six. Zero scale skips an axis. For all-zero orders use
`convolution::gaussian_propagate_into` for smoothing with exceptional-value
propagation. The derivative methods require at least one nonzero order.
Use four-sigma support unless `.with_radius([rz, ry, rx])` is supplied.
The exterior defaults to zero. Use `.boundary(rule)` or
`.boundaries([z, y, x])` with finite fills in `Boundary::Constant(value)`.
All parameters stay in ZYX coordinates. The default execution order is
ZYX. Advanced `.axis_order([2, 0, 1])?` selects XZY and requires a
permutation of 0, 1, 2 including skipped axes. Keep the pass list private.
Use `filter.convolve(src, dst)` for a floating result or
`filter.convolve_integer(src, dst)` for matching integer images. Their
`_with_workspace` forms take scratch before the destination.
Changing execution order can affect rounding and integer workspace, so
query with the same settings used for filtering. Bindings map ordered
boundary rules to their physical axes before calling Rust. Compare normalized finite samples
at 2e−5 Float32 or 1e−10 Float64 absolute plus relative. Check NaN
positions and infinity signs separately. Keep the existing optimized
`gaussian_into` contract and plane workspace for a single first partial.

## Non-flat grayscale morphology

The following describes the existing default `arithmetic="typed"`.
[Widened integer morphology](wide-morphology.md) adds an explicit
`arithmetic="wide"` profile with one final saturating store.

`grey_plan(kind, dtype, ..., structure=heights)` supports erosion,
dilation, opening, closing and both top hats on YX and ZYX numeric
images. Heights are a nonempty finite real array, optionally with a
matching Boolean footprint. No size argument. Increasing selected axes
only. Snapshot active offsets and Float64 heights together. Use existing
anchor, origin and boundary rules. Erosion takes min of sample − height,
dilation takes max of reflected sample + height. Apply heights to exterior
votes too. Compare in Float64, store once per pass in the source type.
For integral images require integral heights of magnitude ≤ 2³²,
truncate and wrap to the storage width. Top-hat subtractions wrap as
before. Use finite floating samples with representable intermediates.
Rust `Neighborhood::structured_with_workspace(src, op, heights, work, dst)`
uses constant pixel scratch for a single pass. For two passes,
`structured_workspace_len(op, shape)` counts W × min(active votes, max(1, D×H−1))
typed elements for a row cache. Plan and cache metadata use O(votes)
storage. Compare exact integers and the floating budgets
above. Keep Boolean morphology flat.

For each output row of a non-flat opening, closing or top-hat, build
each required physical intermediate row at most once when the rows fit.
Resolve boundary aliases before identifying a row. Reuse it across X
blocks and votes with different X shifts. When every physical row is
needed and the cache holds one fewer, evaluate the remaining row in
bounded blocks without evicting rows already in use. Retain two adjacent
64-sample blocks so that consecutive X shifts crossing a block edge can
share their first-pass work. For a 2 × 1024 image with a full 3 × 31
support and wrap edges, require at most four first-pass pixels per output
pixel across the opening, including all partial-row recomputation.
Preserve vote order, per-pass conversion and the same workspace bound
for both typed and
[widened](wide-morphology.md) arithmetic.

Regression case — shape (2, 7, W), nearest edges, offsets (0, −1, 0)
and (0, 1, 0), heights 1 and 3. Count first-pass pixels independently
of timing. At widths 64, 65, 257, 1024 and 4096 at most 28 × W pixels
may be evaluated across the 14 output rows. Check both passes against
direct extrema, including the final partial block. Also check a two-plane
volume with a full 3 × 3 × 3 support and reflect edges. At most six
physical intermediate rows per output row are needed, independent of W.

The current qim3d adapter keeps UInt32 structured morphology and
potentially overflowing votes on its existing SciPy path. This is a
dispatch decision pending adoption of the widened profile. In SciPy 1.18.1
on macOS arm64, erosion of UInt8 [0,1,2] by [0,4,0] gives [0,0,1]
where the signed minimum followed by a wrapping store gives [252,253,254].
Even erosion of constant UInt32 100 by [0,0,4] gives 100 at the center
versus the mathematical 96. Check these independently on other targets.
Use the same finite-value eligibility rules as flat morphology.

## Prefiltered splines

Opt in to orders 2–5 with keyword `prefilter=True` on `zoom_plan`,
`affine_plan`, `rotate_plan` or `sample_into`. Matching Float32/64 or
signed or unsigned 8/16/32-bit source and output, finite samples with
representable intermediates. Exclude masks. For integer sources form the
same coefficient field directly from exact input values. Convert the final
Float64 value once, including any contribution from `cval`.
Round ties away from zero and saturate to the destination range. At the
midpoint of a two-knot mirror line with other coordinates at knots, use
the exact mean by reflection symmetry. Elsewhere round the computed
value without epsilon snapping. A mathematical half tie can move either
way under coefficient or evaluation error. Check exact rational direct
solves away from such ambiguities and exact half inputs of both signs.
Keep existing orders 0 and 1 and their storage bounds unchanged.
Use `plan.workspace()` Float64 elements and pass an optional disjoint
writable flat `work` to `plan.apply_into(src, out, work)` or as a keyword
to `sample_into`. Omission allocates that exact buffer once per call.
For example, `zoom_plan(a.shape, (7,9), a.dtype, order=3,
prefilter=True).apply_into(a, out)`.

Rust `resampling::Spline { rank, order, exterior, fill }` provides
`required_workspace(shape)` and `resample_with_workspace_into(src, mapping, work, dst)`. Filter full real axes in array order with the stable poles of
the centered cardinal B-spline, causal then anticausal, skipping singletons
of the coefficient field. Evaluate the tensor product of order+1 taps
per real axis in Float64. For constant mode, use whole-sample mirror
coefficients and taps, returning cval outside the original center domain.
Nearest and grid-constant first extend by 12 samples per side on real
axes, with edge and fill values respectively. Use half-sample reflection
for nearest coefficients and whole-sample mirror for grid-constant.
Beyond the extended domain clamp nearest taps or supply constant taps.
Populate the single coefficient field directly from the source. It holds
product(nᵢ + 2p) doubles where p is 0 or 12. No padded source copy,
per-point allocation or coordinate fields for regular maps. A synthetic
leading Z axis takes no padding or spline taps. No streaming assumption.
Compare normalized floating inputs at the derivative budgets above.
Test integer-coordinate reconstruction, a hand-computed midpoint, real
singleton axes, exterior points, all orders, short and aliased work,
caller ownership and expanded rotations.

## Matching adapter

The explicit-handle adapter mirrors these functions with a leading lib
argument. For example, use `_native.gaussian_derivative_into(lib, a, 1,
out, order=(0,1,1))`. Use `_native.load_matched(path)` internally to check the fixed
Python export set once when assigning ctypes signatures. Return None
for an absent file, wrong ABI or any missing entry point. The public
module uses this strict pairing. Only benchmarks may use archived
comparison builds. Never infer support for the corrected sampler from
the ABI number alone.

## Evidence and limits

Run [independent tests](../../bindings/python/test_extensions.py) without
SciPy and the [optional comparison](../../reference/qim3d/extensions.py)
against SciPy 1.18.1. The [exterior fixture](../../tests/fixtures/exterior-weights.json)
records the seed-42 case reported in qim3d's handover. The polynomial
recurrence, spline inversion and basis evaluation are independent Rust
implementations. Use the [independent acceptance criteria](../numerics.md#acceptance-evidence)
to resolve differences with SciPy.

For [host dispatch](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/QIM3D_EXTENSIONS.md) without the
[new propagation policy](qim3d-buffers.md#exceptional-floats), retain fallback
for nonfinite inputs, particularly rank operations, negative zero in rank
inputs or constant votes, and overflowing intermediates. For instance
on [1,NaN,2] with reflected size three, SciPy maximum returns [1,2,2]
and total-order maximum returns three NaNs. A few matching exceptional
derivative examples do not define all exceptional cases.
