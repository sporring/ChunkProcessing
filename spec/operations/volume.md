# Whole-volume Rust calls

Use `chunkprocessing::volume` with borrowed zero-origin `View` and
`ViewMut` values. Shape and strides come from the views. The functions
below retain the types, boundary rules, scratch units, rounding and errors
of the linked kernels. Each view is a complete image, including a depth
of one. The view and its singleton window must produce the same samples.
The output is the final argument. No offset or separate output extent
is needed for resize. Keep the existing window functions for partial
output, nonzero origins and independently allocated chunks.

```rust
use chunkprocessing::{geometry::Interpolation, volume, View, ViewMut};
let src = View::new(&[0u8, 10], [1,1,2])?;
let mut dst = [99; 3];
volume::resize_into(src, Interpolation::Linear, ViewMut::new(&mut dst, [1,1,3])?)?;
assert_eq!(dst, [0,5,10]);
```

All calls return `Result<()>` unless a count is indicated. Require equal
input and output shapes except for crop, affine and resize. Reject shifted
views with Bounds and incompatible shapes or layouts with Layout before
mutation. Ignore pool tails. Pitched rows are valid unless specified.
Reuse the existing kernel with one dense window or direct plane slices.
No internal scheduling, repacking, volume-sized index, or extra allocation.

| `volume::` operation | Rules |
|---|---|
| `threshold_into(src, level, comparison, dst)` | [Threshold](threshold.md), ranks 1–4, same input and level type, byte output |
| `minimum_into(src, axes, dst)`, `maximum_into(src, axes, dst)`, `extrema_output_into::<D, MIN, T, U>(src, axes, dst)` | [Radius-one extrema](maximum.md), ranks 1–4 and the existing RankStorage combinations |
| `convolve_into(src, kernel, dst)`, `correlate_wide_into(src, kernel, dst)` | [3D convolution](convolution-3d.md), ZYX, preserve respective accumulators |
| `convolve_axis_into(src, axis, taps, dst)` | [One-axis pass](axis-pass.md), zero exterior, odd finite taps in sampling order |
| `median_into(src, radius, work, dst)`, `median_with_boundary_into(src, radius, boundary, work, dst)`, `median_output_into(src, radius, boundary, work, dst)` | [Median](median.md), zero default, typed scratch from filters::median_scratch_len_for or median_preferred_scratch_len |
| `gaussian_into(src, sigma, radius, mode, dst)`, `Gaussian::apply_volume(src, work, dst)` | [Gaussian](gaussian-3d.md), one-call allocates coefficients and scratch, prepared uses Gaussian::workspace_len |
| `derivative_into(src, axis, order, dst)`, `sobel_into(src, dst)` | [Float32 stencils](cpu-extension.md), axis index in ZYX order, zero exterior |
| `gradient_into(src, boundary, dst)`, `hessian_into(src, boundary, dst)`, `laplacian_into(src, boundary, dst)` | [Plane stencils](stack-planes.md), contiguous Float32, three XYZ views, SymmetricMatrix3 or one view respectively. PlaneBoundary applies to XY, Z exterior stays zero. |
| `structure_tensor_into(src, sigma, rho, dst)`, `StructureTensor::apply_volume(src, work, dst)` | [Tensor](cpu-extension.md), six independent Float32 views in SymmetricMatrix3, same temporary allocation as the one-call window path or reuse StructureTensor::workspace_len(src.shape(), src.region()) |
| `crop_into(src, offset, dst)`, `resize_into(src, mode, dst)`, `affine_into(src, rows, background, dst)` | [Geometry](geometry.md), ZYX offsets, endpoint resize, XYZ affine rows |
| `connected_components_into(src, parents, dst) -> Result<u32>`, `label_into(src, connectivity, parents, dst) -> Result<usize>` | [Labels](objects.md), UInt8 to UInt32 six-connected default or OrderedSample and Label with 1/2/3 connectivity. Contiguous output. Reserve ceil(N/2)+1 parents of label type. |
| `edit_into(src, edit, labels, parents, sizes, dst)` | [Object edits](objects.md), contiguous UInt8 destination, N UInt32 labels, parent-length UInt32 parents and UInt64 sizes |
| `signed_distance_into(src, radius, field, line, dst)`, `DistanceWorkspace::signed_volume_into(src, dst)` | [Banded distance](stack-planes.md), UInt8 to Float32. Use objects::distance_scratch_for with full output depth for both Float64 lengths or an existing workspace of sufficient depth. |

Verify bitwise equality against the window or plane implementation,
including guards, pitched rows, asymmetric shapes, singleton axes,
late label bridges, and preflight failure. Check zero heap allocations
on the borrowed paths. Algorithms already accepting complete buffers or
views (including dense FFT, EDT, sampling, rectangles and balls) keep
their existing calls. Label replay, face merging and other scheduling
primitives remain explicit. This is a Rust convenience layer. Binding
availability is recorded separately in the [API guide](../../docs/API.md).

For paired access use `filters::{gradient_into,hessian_into,laplacian_into}`
with a Window, PlaneBoundary and the same output types. The target is a
contiguous full-XY interval, the required Z halo is one plane, and source
planes may belong to separate owners. `objects::signed_distance_into`
takes a Window and the same scratch and output arguments as the volume
function. These calls validate the complete interval before writing.

For one axis use `convolve_axis_into(src, axis, taps, dst)` with Window or
`volume::convolve_axis_into` with View. Both bind directly as
`convolve_axis_into` (ZYX index) and `ConvolveAxis[Window]Into` (Axis).
Use one odd, one-dimensional array of matching coefficient precision.
For window bindings support 8/16/32-bit signed and unsigned integers and
Float32/64. Also support Int64 and UInt64 for ordering, threshold and
Python labeling, and NumPy bool for ordering, threshold, nearest resize,
labeling and signed distance. .NET connected components take byte masks.
