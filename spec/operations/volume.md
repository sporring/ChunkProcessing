# Whole-volume Rust calls

Use the short Rust names with borrowed zero-origin `View` and
`ViewMut` values. Shape and strides come from the views. The functions
below retain the types, boundary rules, scratch units, rounding and errors
of the linked kernels. Each view is a complete image, including a depth
of one. The view and its singleton window must produce the same samples.
The output is the final argument. No offset or separate output extent
is needed for resize. Use the windowed functions for partial
output, nonzero origins and independently allocated chunks.

```rust
use chunkprocessing::{Shape, resampling::{self, Interpolation}, View, ViewMut};
let src = View::new(&[0u8, 10], Shape::new([1,1,2])?)?;
let mut dst = [99; 3];
resampling::resize_into(src, Interpolation::Linear, ViewMut::new(&mut dst, Shape::new([1,1,3])?)?)?;
assert_eq!(dst, [0,5,10]); // true
```

All calls return `Result<()>` unless a count is indicated. Require equal
input and output shapes except for crop, affine and resize. Reject shifted
views with Bounds and incompatible shapes or layouts with Layout before
mutation. Ignore pool tails. Pitched rows are valid unless specified.
Reuse the existing kernel with a singleton window or direct plane slices.
No internal scheduling, repacking or volume-sized index.

The [automatic workspace convention](argument-order.md#automatic-workspace)
applies to the short volume calls below. For free functions, insert
`_with_workspace` before `_into` to supply storage explicitly.
Prepared `Kernel`, `Gaussian`, `convolution::Box` and `StructureTensor`
also manage temporary storage in the short full-volume call. Use
`convolve_with_workspace(src, work, dst)` or `apply_with_workspace(src, work, dst)`
to supply it explicitly. Prepared windowed methods always accept caller storage.
Query `required_workspace` for the element count before pooling. Allocate
only the specified temporary storage, with no allocation for zero elements.
Report arithmetic overflow as `Overflow` and failed reservation or insufficient
storage as `Workspace`, before writing. Both paths must agree bit for bit.

For scalar comparisons the receiver selects the layout. Use
`view.compare_into(level, comparison, dst)` for the whole image and
`window.compare_into(level, comparison, dst)` for a region.
For other pairs in the same module, insert `_windowed`
before `_into`. For a prepared filter use `convolve_windowed` or
`apply_windowed` in place of `convolve` or `apply`, respectively. The workspace pair is
`morphology::DistanceWorkspace::signed_into` and `signed_windowed_into`.
Use extent `[N]` for a contiguous chunk of N samples.
A name qualified with `plane` still computes a single plane.
These are static entry points with no runtime layout dispatch added.

| Whole-image operation relative to `chunkprocessing` | Rules |
|---|---|
| `src.compare_into(level, comparison, dst)` on `View` or `Window` | [Threshold](threshold.md), ranks 1–4, same input and level type, byte output |
| `minimum_into(src, axes, dst)`, `maximum_into(src, axes, dst)`, `extrema_output_into::<D, MIN, T, U>(src, axes, dst)` | [Radius-one extrema](maximum.md), ranks 1–4. The destination selects `U: RankOutput<T>`. Preserve the source type or convert 8-, 16- or 32-bit integers to Float32 or Float64 after selection. |
| `convolve_into(src, kernel, dst)`, `correlate_into(src, kernel, dst)`, `correlate_wide_into(src, kernel, dst)` | [3D convolution](convolution-3d.md), ZYX, preserve respective accumulators |
| `convolve_axis_into(src, axis, taps, dst)` | [One-axis pass](axis-pass.md), zero exterior, odd finite taps reversed along the selected axis |
| `median::median_into(src, radius, dst)`, `median::median_with_boundary_into(src, radius, boundary, dst)`, `median::median_output_into(src, radius, boundary, dst)` | [Median](median.md), zero default, automatic preferred scratch or a borrowed buffer of at least `median_scratch_len_for` input elements |
| `gaussian_into(src, sigma, radius, numerics, boundary, dst)`, `Gaussian::convolve(src, dst)` | [Gaussian](gaussian-3d.md), one-call allocates coefficients and scratch, prepared reuses coefficients and needs `required_workspace(src.shape())` sample elements |
| `derivatives::partial_into(src, axis, order, dst)`, `derivatives::sobel_into(src, dst)` | [Float32 stencils](cpu-extension.md), axis index in ZYX order, zero exterior |
| `derivatives::gradient_into(src, boundary, dst)`, `derivatives::hessian_into(src, boundary, dst)`, `derivatives::laplacian_into(src, boundary, dst)` | [Plane stencils](stack-planes.md), contiguous Float32, three XYZ views, SymmetricMatrix3 or one view respectively. The selected [boundary rule](boundary.md) applies to XY. Z exterior stays zero. |
| `structure_tensor_into(src, sigma, rho, dst)`, `StructureTensor::apply(src, dst)` | [Tensor](cpu-extension.md), six independent Float32 views in SymmetricMatrix3, `required_workspace(src.shape(), src.region())` Float32 elements |
| `resampling::crop_into(src, offset, dst)`, `resampling::resize_into(src, mode, dst)`, `resampling::affine_into(src, rows, background, dst)` | [Geometry](geometry.md), ZYX offsets, endpoint resize, XYZ affine rows |
| `morphology::connected_components_into(src, dst) -> Result<u32>`, `morphology::label_into(src, connectivity, dst) -> Result<usize>` | [Labels](objects.md), UInt8 to UInt32 six-connected default or OrderedSample and Label with 1/2/3 connectivity. Contiguous output. Reserve ceil(N/2)+1 parents of label type. |
| `morphology::remove_small_objects(src, limit, dst)`, `morphology::fill_holes(src, limit, value, dst)` | [Object edits](objects.md), contiguous UInt8 destination, N UInt32 labels, parent-length UInt32 parents and UInt64 sizes |
| `morphology::signed_distance_into(src, radius, dst)`, `morphology::DistanceWorkspace::signed_into(src, dst)` | [Banded distance](stack-planes.md), UInt8 to Float32. Use morphology::distance_scratch_for with full output depth for both Float64 lengths or an existing workspace of sufficient depth. |

Verify bitwise equality against the window or plane implementation,
including guards, pitched rows, asymmetric shapes, singleton axes,
late label bridges, and preflight failure. Check zero heap allocations
on the borrowed paths. [Unsigned EDT and label boxes](dense-spatial.md) take complete
contiguous views only. Neither has a partial-window counterpart.
Dense FFT, sampling, rectangles and balls have separate contracts. Label replay, face merging and other scheduling
primitives remain explicit. This is a Rust convenience layer. Binding
availability is recorded separately in the [API guide](../../docs/API.md).

For paired access use `derivatives::{gradient_windowed_into,hessian_windowed_into,laplacian_windowed_into}`
with a Window, `types::Boundary` and the same output types. Reject other XY modes with `ImageError::Kernel` before writing. The target is a
contiguous full-XY interval, the required Z halo is one plane, and source
planes may belong to separate owners. `morphology::signed_distance_windowed_into`
takes a Window and the same scratch and output arguments as
`signed_distance_with_workspace_into`. These calls validate the complete interval before writing.

For one axis use `convolve_axis_windowed_into(src, axis, taps, dst)` with Window or
`convolve_axis_into` with View. Both bind directly as
`convolve_axis_into` (ZYX index) and `ConvolveAxis[Window]Into` (Axis).
Use one odd, one-dimensional array of matching coefficient precision.
For window bindings support 8/16/32-bit signed and unsigned integers and
Float32/64. Also support Int64 and UInt64 for ordering, threshold and
Python labeling, and NumPy bool for ordering, threshold, nearest resize,
labeling and signed distance. .NET connected components take byte masks.

## Source organization

Group entry points by the operation they compute. Keep complete-view,
windowed and plane variants together, with shared validation in the view
and window modules. Public Rust paths and binding entry points stay the
same. Organizing by operation must preserve the specialized traversal,
workspace, precision and boundary rules of each variant.

For example, endpoint-aligned linear resize is trilinear in 3D. A 2×2×2
input containing 8 at the high corner and zero elsewhere gives z·y·x
at each integer index of a 3×3×3 output. With matching spacing and Z
fraction, sampling the two planes must give the same middle section.
