# Whole-array filters and borrowed channels

Target qim3d `57b0133`, issues #4–6. These extend [the Python contract](../python.md).
No change to the .NET ABI, existing exported signatures or dense defaults.
Require matching native and Python builds. Keep each borrow live through
the synchronous call. Reject invalid parameters, workspace or aliasing before
image writes. Reuse disjoint caller destinations and return them by identity.

## Matching integer derivatives

`gaussian_derivative_into(src, sigma, out, *, order, axes=None, radius=None,
boundary="zero", cval=0, scratch=None)` additionally accepts matching signed
or unsigned 8, 16 or 32-bit YX and ZYX images. Use
`gaussian_derivative_workspace_bytes(shape, dtype, sigma, *, order,
axes=None, radius=None, boundary="zero")` before allocation. Divide by eight
for the length of a flat aligned writable native Float64 scratch array.
Omission allocates that scratch. Reject unsupported dtypes, undersized
buffers and size overflow. Preserve the existing floating path.

Rust `filter.required_integer_workspace(shape)?` returns the number of Float64
elements for `filter.convolve_integer_with_workspace(src, work, dst)` on the
same `derivatives::GaussianPartial`. The binding converts this to checked bytes. The query takes a ZYX `Shape<3>`.
The operation gets its dimensions from matching contiguous ZYX views. Apply
the selected axes in order. Skip zero scales, even on a derivative axis.
Require at least one requested derivative and orders 0–6. Use the same
normalized sampled Gaussian and Hermite factors as the floating operation.
Reflect, mirror, nearest, periodic, zero and finite constant apply independently to
each pass. Signed Float64 partials survive every pass. Only the final
store rounds to nearest even and saturates. Require finite representable
coefficients and intermediate arithmetic. With no active axes copy exactly.

The checked query includes all taps, the Float64 cache and line. Alignment
is eight bytes throughout. Fixed local indices need no dynamic workspace.
For active A,B,C use at most nA × nB × min(nC,2rC+1) cached doubles plus
one B line. Tile the AB plane for wide C supports. One-dimensional
degeneracies can require a full line. Two passes need one B line, one
pass needs taps alone. No converted input volume. At 64×96×128 with radius
4, the cache ceiling is 432 KiB. Check exact final samples against independent
extended precision sums away from half ties and exact ties separately.
Exercise mixed orders, reordered axes, all borders, falling and rising ramps,
singleton axes, wraps, radius zero and one-short scratch.

## Exceptional floats

For matching Float32/64 add keyword-only `policy="propagate"` to
`maximum_into`, `minimum_into`, `median_into`, `median_plan` and flat
`grey_plan`. Default `"total"` preserves the existing total order.
Rust `morphology::Propagate<T>` is transparent storage for the same
rank kernels. Any active NaN, including either sign, yields NaN. Ignore
excluded votes. Use numerical infinities, −0 before +0 and upper median.
Do not promise NaN payloads. The same rule applies per flat morphology pass.

For same-precision `gaussian_into` / `gaussian_zyx_into` smoothing use
`policy="propagate"` or the existing `"standard"` default. Rust
`convolution::gaussian_propagate_with_workspace_into(src, &params, work, dst)`
requires all orders zero. Omit zero-weight taps entirely. A contributing
NaN or opposing infinities yields NaN. A single infinity sign dominates.
Scale finite inputs locally on overflow and bound by the active finite
range. A constant stays constant, including −0. For mixed zeros return
+0. Store after each pass. Preserve the existing Python scratch ceiling.
The opt-in Python Float32 smoother can scan bounds once to reuse the
vectorized path when finite samples and the exterior constant are
nonnegative, with no negative zero. Finite Float32 pairs cannot overflow
Float64. When exceptional samples occur the shortcut also requires
strictly positive weights (default radius or at most eight sigma).
Otherwise use the explicit zero-weight and overflow checks. No
image-sized validity mask. Float64 smoothing and rank
propagation need no eligibility scan. For Float64 propagation the dense
ZYX traversal (including any ordered subset of active axes) may process
blocks of 64 neighboring X positions when plane scratch is available.
Use three fixed Float64 arrays per block (1,536 bytes total), independent
of volume size. Keep the line path for reordered axes or smaller scratch.
Preserve the scalar computation at every location,
including the exact finite constant and negative-zero rules. Never select
a different rounding rule based on extrema elsewhere in the image.
Check bit equality between plane and line scratch for all non-NaN
values and classification for NaNs. Benchmark ordinary signed Float64,
a single NaN and extreme values against the previous propagation path.
Measure standard smoothing on ordinary data and time the bounds scan
separately. Check classifications and zero
signs across rectangular, sparse, dense, reordered and tail cases.
Derivatives and Sobel retain finite, representable inputs and intermediates.
Sampling requires finite coordinates, parameters, values and representable
intermediates. The policy does not extend to non-flat heights or interpolation.

### Whole-array Gaussian selection

Python `gaussian_into(src, sigma, out, policy="auto")` and its
`gaussian_zyx_into` alias select between the existing kernels for matching
Float32 or Float64 smoothing only. Keep the default `"standard"` and the
explicit `"propagate"` contract unchanged. Reject integer, mixed and
derivative requests for `"auto"` before writing. There is no new ABI.

For a complete YX or ZYX image, use the standard path for ordinary finite
samples of either sign. Select the propagation kernel for any nonfinite
sample, negative zero or magnitude greater than Float64 max divided by
four. Apply the same signed-zero and magnitude checks to the finite
constant when a selected axis uses constant padding. Require that constant
to fit the source type. Ignore unused padding for selection. Use at most
one native bounds scan and no image-sized flags or conversions. Identity
needs no scan. Keep the existing scratch and destination requirements.

This choice applies to the whole array. Ordinary finite results follow
standard rounding, including possible last-bit differences in constant
regions. Use explicit propagation when exact constants or consistent
rounding across independently submitted regions are required. Test native
scan counts, signed finite data, exceptional values, constant padding,
reordered passes, skipped taps and unchanged buffers on invalid calls.

## Sampling views

Keep `sample_into` and sampling plan `apply_into` signatures. Extend source
reads to positive element strides on YX and ZYX base NumPy arrays,
including stepped channels, crops, transposes and Fortran layouts.
Validate reachable byte extent against an owning contiguous NumPy allocation,
natural alignment, native dtype and signed address limits. Reject unprovable
owners, negative or broadcast strides and overlap between the reachable
span (including gaps) and writable storage. Coordinates, destinations and
scratch remain dense. No source repack. Spline coefficients retain their
existing storage. Preserve every dense dtype, order and boundary restriction.

Rust `resampling::resample_strided_into`
and `Spline::resample_strided_into` take a borrowed storage slice, its
logical shape and ZYX element strides. Both write a contiguous destination view. Validate the last reachable element using checked
arithmetic. Dense and strided calls share interpolation and rounding.
Use logical-index oracles, verify original pointers, guard channels, gaps,
read-only views, invalid ranges, overlap and dense timing. Defer writable
strides, negative strides and general filter layouts until each can
guarantee disjoint writes and measured benefit.
