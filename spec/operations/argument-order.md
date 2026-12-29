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
scratch sizes, sampling coordinates and numerical rules. No packing or
allocation is introduced. Use rank three unless specified.

| Module | Signatures and shape rules |
|---|---|
| `View` and `BinaryView` | `src.compare_into(rhs, comparison, dst)` accepts a scalar or another view. Use `mask.logic_into(rhs, op, dst)` for binary logic. Matching shapes of rank 1–4. Use a [binary view](binary-images.md) destination or, for a scalar threshold, a byte `ViewMut`. |
| `Window` | `window.compare_into(level, comparison, dst)` writes a byte `ViewMut` at global coordinates. |
| `convolution` | `gaussian_with_boundary_into(src, plan, boundary, cval, work, dst)`, `gaussian_lines_into(src, plan, passes, cval, work, dst)`, `gaussian_propagate_into(src, params, work, dst)`. Matching shapes. |
| `derivatives` | `gaussian_partial_into(src, plan, boundary, (axis, sigma), work, dst)`, `gaussian_derivative_into(src, params, work, dst)`, `gaussian_integer_derivative_into(src, params, work, dst)`. Matching shapes. |
| `derivatives` | `sobel_magnitude_into(src, rank, dst)`, `sobel_wide_into(src, rank, dst)`. Matching shapes. Keep spatial rank explicit for singleton axes. |
| `resampling` | `resample_2d_into(src, spacing, mode, dst)`, `resize_pair_into([lower, upper], spacing, fraction, mode, dst)`, `euler_2d_into(src, transform, mode, dst)`. YX views. Both source planes must match. Euler preserves shape. |
| `resampling` | `resample_into(src, mapping, options, dst)` and `Spline::resample_into(&self, src, mapping, work, dst)`. Destination determines output shape. |
| `resampling` | `resample_strided_into(src, shape, strides, mapping, options, dst)` and `Spline::resample_strided_into(&self, src, shape, strides, mapping, work, dst)`. Source remains a flat borrow with explicit ZYX element strides, including non-unit X. Destination is a view. |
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
| `keypoints` | `strict_maxima_plane_into(planes, shape, threshold, indices)`, `strict_scale_extrema_plane_into(lower, current, upper, shape, contrast, indices)`. The shape describes each source plane. |

## Transforms and reductions

| Module | Signatures |
|---|---|
| `fft` | `forward_into(src, dst)` and `inverse_into(src, dst)` for complex volumes. Real transforms add `_real` or `_real_destructive` before `_into`. |
| `fft::Plan` | `forward_real_into(&self, src, row, work, dst)`, `inverse_real_destructive_into(&self, src, work, dst)`, `forward_real_destructive_into(&self, src, work, dst)`, `forward_into(&self, src, work, dst)`, `inverse_into(&self, src, work, dst)`. Retain flat buffers and plan dimensions. |
| `linear_algebra::Pca` | `solve_into(&self, scratch, (values, rows))` groups the two outputs to prevent a silent swap of same-typed slices. |
| `reductions` | `merge_counts_into(counts, dst)` gives the reordered accumulator a distinct name so old calls with two mutable borrows cannot silently modify the source. |

Run the existing numerical, scratch, allocation, guard and binding tests
through these entry points. Check mismatched equal-length shapes, shifted
origins, pitches and tails. Old calls that could otherwise silently swap
scratch and destination must fail to compile.
