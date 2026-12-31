# Rust numerical argument order for v0.2.0

After an optional receiver, pass sources, parameters, caller workspace,
then the destination or output group. This applies to public out-of-place
kernels. In-place calls, constructors, workspace queries and methods writing
to their receiver have no separate destination. Keep the existing Python,
.NET and private C calling conventions.

## Complete images

Use contiguous, zero-origin `View` and `ViewMut` values for the following
source and destination images. Ignore unused backing capacity. Validate
origins (`Bounds`), packing and required shape equality (`Layout`) before
mutation. Preserve existing scalar types, errors for invalid parameters,
scratch sizes, sampling coordinates and numerical rules. Use rank three unless specified.

### Automatic workspace

The short complete-image call borrows input and destination and obtains its
temporary storage internally. The explicit variant inserts `_with_workspace`
before `_into` or appends it to a method without that suffix. It accepts
scratch immediately before the destination. Both paths use the same numerical
kernel, with identical layout, boundary, rounding and output rules. Use
checked sizes and fallible reservation before writing. Zero-length scratch
requires no heap allocation. Window, plane, slab and FFT plan calls retain
their explicit buffers. Python and .NET keep their existing contracts.

| Short call | Scratch for the explicit variant |
|---|---|
| `median_into(src, radius, dst)`, `median_with_boundary_into(src, radius, boundary, dst)`, `median_output_into(src, radius, boundary, dst)` | Input elements from `median_preferred_scratch_len` for accelerated selection. Explicit buffers may use `median_scratch_len_for`. |
| `Ball`, `Neighborhood`, `Rectangle` methods such as `dilate(src, dst)` | Share `apply_with_workspace(src, op, work, dst)` for named operations. Use `required_workspace` input elements for apply, rank or ordered passes, `structured_workspace_len` for non-flat filters and `packed_workspace_len` UInt64 elements for packed balls. |
| `connected_components_into(src, dst)`, `label_into(src, connectivity, dst)`, `remove_small_objects(src, limit, dst)`, `fill_holes(src, limit, value, dst)` | ceil(N/2)+1 parents in the label type. Editing takes N UInt32 labels, UInt32 parents and one UInt64 size per parent. |
| `edt_into(src, dst)`, `signed_distance_into(src, radius, dst)` | One Float64 triple per position along the longest axis for EDT. Signed distance uses the two Float64 buffers from `distance_scratch_for` for full depth. |
| Gaussian passes and derivatives below | Use `required_workspace(shape)` for smoothing and floating partials. Floating partials also accept one longest line. Use up to one line for propagation and `required_integer_workspace(shape)` Float64 elements for integer partials. |
| `Operator::apply(src, components)`, `Spline::resample_into(src, mapping, dst)` and strided spline sampling | `required_workspace` elements in input precision for the operator or Float64 for the spline coefficient field. |
| `Pca::solve_into((values, rows))` | One Float64 square covariance matrix. |

### Whole-image signatures

| Module | Signatures and shape rules |
|---|---|
| `View` and `BinaryView` | `src.compare_into(rhs, comparison, dst)` accepts a scalar or another view. Use `mask.logic_into(rhs, op, dst)` for binary logic. Matching shapes of rank 1–4. Use a [binary view](binary-images.md) destination or a byte `ViewMut`. |
| Pixel conversion | `src.cast_into(dst)` and `src.saturating_cast_into(dst)` on `View` or `BinaryView` write a matching numeric `ViewMut`. |
| Pointwise intensity | `a.arithmetic_into(rhs, op, dst)`, `a.unary_into(op, dst)`, `a.clamp_into([lo, hi], dst)`, `a.stretch_into(input, output, dst)`, `a.range_into([lo, hi], dst)`, `a.mask_into(mask, outside, dst)`, `a.bitwise_into(b, op, dst)`. See [layouts and scalar operands](cpu-extension.md#local-kernels). |
| `Window` | `window.compare_into(level, comparison, dst)` writes a byte `ViewMut` at global coordinates. |
| `convolution` | `gaussian_into(src, sigma, radius, numerics, boundary, dst)`, `gaussian_lines_into(src, plan, axes, dst)`, `gaussian_propagate_into(src, params, dst)`. Matching shapes. |
| `derivatives` | On `GaussianPartial`, use `convolve(src, dst)` or `convolve_integer(src, dst)`. Matching shapes. |
| `derivatives` | `sobel_magnitude_into(src, rank, dst)`, `sobel_wide_into(src, rank, dst)`. Matching shapes. Keep spatial rank explicit for singleton axes. |
| `resampling` | `resample_plane_into(src, spacing, mode, dst)`, `resize_pair_into([lower, upper], spacing, fraction, mode, dst)`, `euler_plane_into(src, transform, mode, dst)`. YX views. Both source planes must match. Euler preserves shape. |
| `resampling` | `resample_into(src, mapping, options, dst)` and `Spline::resample_into(&self, src, mapping, dst)`. Destination determines output shape. |
| `resampling` | `resample_strided_into(src, shape, strides, mapping, options, dst)` and `Spline::resample_strided_into(&self, src, shape, strides, mapping, dst)`. Source remains a flat borrow with explicit ZYX element strides, including non-unit X. Destination is a view. |
| `types` | `complex_from_cartesian_into(real, imaginary, dst)` and `complex_from_polar_into(magnitude, phase, dst)` with equal lengths. |
| `fft` | `shift_into(src, dst)` with matching extents. |

## Windows and planes

| Module | Signatures and shape rules |
|---|---|
| `median` | `median_windowed_into(src, radius, scratch, dst)`, `median_with_boundary_windowed_into(src, radius, boundary, scratch, dst)`, `median_output_windowed_into(src, radius, boundary, scratch, dst)`. Destination retains global origin. |
| `median` | `median_plane_into(src, z, radius, scratch, dst)` takes a contiguous zero-origin YX `ViewMut` matching the plane. Z remains explicit. |
| `morphology` | `connected_components_windowed_into(src, parents, dst)`, `label_windowed_into(src, connectivity, parents, dst)` take contiguous zero-origin `ViewMut` covering the entire domain. |
| `morphology` | `label_plane_into(mask, previous, shape, used, parents, labels)`. Flat planes share one YX shape. |
| `morphology` | `signed_distance_slab_into(masks, domain, radius, first, field, line, outputs)`. For a combined read/write provider use `signed_distance_planes_into(planes, domain, radius, first, field, line)`. The provider is the in-place argument. |
| Crate root | `convolve_xy_plane_into(src, axis, taps, boundary, dst)`. Matching contiguous YX views at the origin. |
| `geometry` | `marching_tetrahedra_plane_into(planes, origin, iso, first_cell, dst)`, `surface_caps_plane_into(planes, origin, iso, face, first_cell, dst)`, `extrema_plane_into(src, z, first_cell, dst)`, `fast_extrema_plane_into(planes, shape, kind, threshold, indices)`, `scale_extrema_plane_into(lower, current, upper, shape, contrast, indices)`. The shape describes each source plane. |

## Transforms and reductions

| Module | Signatures |
|---|---|
| `fft` | `forward_into(src, dst)` and `inverse_into(src, dst)` for complex volumes. Real transforms add `_real` or `_real_destructive` before `_into`. |
| `fft::Plan` | `forward_real_into(&self, src, row, work, dst)`, `inverse_real_destructive_into(&self, src, work, dst)`, `forward_real_destructive_into(&self, src, work, dst)`, `forward_into(&self, src, work, dst)`, `inverse_into(&self, src, work, dst)`. Retain flat buffers and plan dimensions. |
| `linear_algebra::Pca` | `solve_into(&self, (values, rows))` groups the two outputs to prevent a silent swap of same-typed slices. |
| `statistics` | `merge_counts_into(counts, dst)` gives the reordered accumulator a distinct name so old calls with two mutable borrows cannot silently modify the source. |

Run the existing numerical, scratch, allocation, guard and binding tests
through these entry points. Check mismatched equal-length shapes, shifted
origins, pitches and tails. Old calls that could otherwise silently swap
scratch and destination must fail to compile.
