# Python array and window interface

[Planar images](operations/planar.md) use two array axes, Y then X.
Single-plane ZYX retains rank three. Separate fields follow XY or XYZ
component order. `window(shape, slabs, first_y=y)` borrows contiguous YX
strips. Y denotes the first global row and each strip spans the full width.
For ZYX slabs use `first_z`. A YX disk uses zero exterior and a radius
from 0 to 32. The packed approximation follows the discrete directional
passes, including asymmetric anchors for even line lengths.

[PackedMask](operations/binary-images.md) is an opt-in whole-array wrapper.
The caller supplies UInt64 storage and a logical width or explicitly
allocates it with PackedMask.empty. Default mask results remain NumPy bool.
[Examples and memory requirements](../docs/API.md#packed-binary-images)

[HDF5 regions](operations/hdf5.md) use the separate `chunkprocessing_hdf5`
module. Supply a complete aligned, native-order, C-contiguous NumPy buffer
for each logical region. The caller retains its memory through the call.
This storage interface has no effect on whole-volume numerical dispatch.

[Local Zarr v3](operations/zarr.md) uses the separate `chunkprocessing_zarr`
module. Use `read_into(dst)` or `write(src, skip_fill=True)` on a resident
logical array, or the chunk methods on a full padded block. Both require
NumPy-owned C-contiguous data or a bounded contiguous view of such storage.
Reject memmaps, foreign buffers, casts, stepped layouts and read-only
destinations. Hosts retain lazy execution.

[TIFF and BigTIFF](operations/tiff.md) use the separate
`chunkprocessing_tiff` module. Its page API permits caller-owned NumPy
memmaps, explicit physical page selection and independent page buffers.
The computational interface below retains its whole-array rules.

[Integer derivatives, exceptional floats and sampling views](operations/qim3d-buffers.md) extend the dense defaults below.

[Int64 and UInt64](operations/integer64.md) work with `threshold_into`,
`minimum_into`, `maximum_into`, `median_into`, `label_into`, `edt_into`
and `sample_into` only. Require integer levels and same-type selected
samples. Point sampling supports orders 0 and 1, zero fill, constant or
nearest exterior and no prefilter. Keep the general dtype table unchanged.

[Array revision 2](operations/array-round-two.md) extends the original subset below with mixed-output filters, widened Sobel, per-axis extrema, integer splines and YX measurements.

Dense `label_into` validates connectivity against the original rank. Lend
YX to the 3D labeling entry point as (1, height, width) so X stays the
contiguous inner loop. Pass ZYX unchanged. Neither call moves samples.
Require identical first-occurrence labels for four/eight connectivity
and preserve the existing virtual-site convention of `edt_into`.

Whole-array calls take one NumPy source per image, including images with
a singleton dimension. For consecutive ZYX allocations use the explicit
[window interface](bindings.md#whole-volumes-and-z-windows). Keep qim3d
on its existing resident calls unless it opts in.

## Direct spatial calls

Use [paired operations](../docs/API.md#paired-operations) for the complete
cross-language mapping. The signatures below apply to the module and to
`open_backend()`. For local `w = cp.window(shape, slabs, first_z=0)` calls
replace `src` with global output `z`, as in `w.convolve_into(z, weights, out)`.
For `w.resize_into(output_shape, z, out, mode="linear")` give the full target.
For `w.edit_into` and `w.label_into` omit `src` and `z`. All work arrays below
are flat, writable, disjoint loans. No window writes past the active destination.

| Whole-volume operation | Arguments and semantics |
|---|---|
| `crop_into(src, offset, out)` | Nonnegative YX or ZYX offset from the global output origin |
| `affine_into(src, rows, background, out)` | Float32 inverse XY 2×3 or XYZ 3×4 map, [strict interpolation bounds](operations/geometry.md#affine-resampling) |
| `convolve_into(src, weights, out, *, boundary="zero", cval=0)`, `convolve_axis_into(src, axis, taps, out, *, boundary="zero", cval=0)` | Reverse all kernel axes, zero exterior by default, [typed accumulation](operations/convolution-3d.md), zero-based YX or ZYX index for one axis |
| `derivative_into(src, axis, order, out)`, `sobel2_into`, `sobel3_into` | Zero-exterior Float32 differences of order 1–6 or normalized Sobel magnitude |
| `gradient2_into`, `hessian2_into` | Two (X,Y) or three (XX,XY,YY) Float32 destinations. The default is zero exterior. |
| `disk_into(src, op, radius, out, *, approximate=False, scratch=None)` | Scalar YX only. Zero exterior. The optional work buffer holds one plane for multiple passes. |
| `box_into(src, radius, out, *, boundary="zero", cval=0, scratch=None)` | Uniform taps in X, Y, then Z if present. One YX plane, plus min(depth, 2rZ+1) planes for ZYX. |
| `gradient3_into(src, out, boundary="zero")`, `hessian3_into`, `laplacian_into` | Three, six or one Float32 destinations. Use any [boundary rule](operations/boundary.md) for XY. Z stays zero. |
| [`tensor_plan(dtype, sigma, rho, *, vectors="largest", method="centered4")`](operations/array-analysis.md) | Float32 or Float64 ZYX input. `apply_into(src, values, vectors, work=None)` returns three descending eigenvalue fields and the selected XYZ direction or full basis. |
| `structure_tensor_into(src, sigma, rho, scratch, out)` | Three (XX, XY, YY) or six Float32 outputs. Each scale is (sigma, radius). Size Float32 storage by `structure_tensor_workspace_len(shape, z, depth, sigma, rho)`. |
| `signed_distance_into(src, radius, field, line, out)` | Byte or Boolean to Float32. Query two Float64 counts with `signed_distance_workspace(shape, depth, radius)`. |
| `edit_into(src, limit, labels, parents, sizes, out, fill=0)` | UInt8, complete domain, UInt32 label and parent scratch, UInt64 sizes. Keyword `fill` selects removal (0) or hole filling (1–255). |


The [wheel](packages.md) loads the matching adjacent Rust shared library once. Source builds require `CHUNKPROCESSING_LIB`. An explicit override takes precedence and an invalid path fails before execution. Use its private C calling convention directly via ctypes. One synchronous native computation per operation, with the GIL released and strong array references alive. The caller prevents resizing, concurrent mutation and aliasing during the call. Rust retains no pointers and starts no threads. No compiled Python or C shim is required.

See [physical measures](operations/measures.md) for `length`, `surface_area` and `volume`.
See [geometry drawing](operations/drawing.md) for the in-place overlay supported by `draw_into`.

## Selecting a numerical backend

The public numerical interface is `chunkprocessing.API_REVISION = 11`,
independent of package version, private C ABI and array filter revision.
Consumers requiring this contract check
`getattr(package, "API_REVISION", 0) >= 11` and then call `open_backend()`.
ChunkProcessing owns [native compatibility](bindings.md#numerical-compatibility).
Use the [scalar type table](scalar-types.md) and operation contracts for
eligibility. There is no runtime operation discovery.

* `open_backend(path=None)` resolves an explicit filesystem path, otherwise
  the current `CHUNKPROCESSING_LIB`, otherwise the wheel asset. Source use
  requires a path or override. An empty override is an error. Accept text
  paths and path objects. Check pointer width, ABI, minimum API revision and the complete numerical
  symbol set before returning a backend. Raise `BackendUnavailableError`
  (a RuntimeError) on unavailable, wrong or incomplete builds. Never fall
  through from a bad selection. No destination is required to open a backend.
* Cache up to four successful selections by absolute path. Reopening a cached
  selection shares the backend and avoids symbol checks. Existing objects
  and their plans stay bound across later selections and cache eviction.
  Changes of path take effect on the next open. Restart after replacing a
  binary in place. Existing module calls retain their first successful
  default for the process. Import alone requires no native library.
* The returned object exposes the module's numerical operations, workspace
  queries and plan factories with identical signatures and ownership rules.
  A consumer may fall back on availability failure before execution. Never
  retry a failed write. Keep storage selection separate.
* `backend.validate_sampling_source(src)` and the module function of the
  same name return the original array or raise ValueError. Accept exactly the
  source layouts and dtypes of order-zero point sampling, including read-only
  YX and ZYX views. Check native dtype, rank, positive extents, alignment,
  owner, strides and reachable bytes using the sampling validator before any
  consumer reduction. No pixel scan, cast, allocation of pixel storage or
  retention of pointers. This does not certify interpolation options, other
  buffers or their disjointness. Sampling repeats its checks at execution.

For example, `backend = chunkprocessing.open_backend()` followed by
`backend.maximum_into(src, dst)` writes into the supplied array.

## Whole-array operations

These functions use the [scalar types and arithmetic rules](scalar-types.md). Dispatch once by source dtype. Use `threshold_into`, `maximum_into`, `minimum_into` and `correlate_into` for all supported dtypes. Require a Boolean destination for threshold and matching destinations for the other three. gaussian_zyx_into also accepts the new numeric types.

Follow the [qim3d dtype policy](scalar-types.md#qim3d-dtype-policy). For a valid public request with an unsupported dtype pair, qim3d should select its original implementation before native dispatch. Do not insert a cast before or after a kernel to make the pair fit. Direct binding calls reject unsupported pairs before writing.

| Python function | Contract |
|---|---|
| [`fft_plan(shape, *, real=True)`](operations/fft-plans.md) | Supply the original YX or ZYX shape. Real transforms use Float32 and packed complex64 with X width W // 2 + 1. Complex transforms use full complex64 arrays. Use the plan as a context manager. |
| [`symmetric_eigenvalues3_into(a, out)`, `symmetric_eigenvector3_into(a, index, out)`, `symmetric_eigensystem3_into(a, out)`](operations/batched-eigen.md) | Six Float32 ZYX arrays in XX, XY, XZ, YY, YZ, ZZ order. Pass separate arrays or a leading component axis. Supply 3, 3 or 12 output arrays respectively. Index 0 selects the largest algebraic eigenvalue. |
| `threshold_into(src, level, out)` | Strict greater-than, ranks 1–4 including empty, level in the input type, direct canonical bytes into NumPy bool. |
| `maximum_into(src, out)`, `minimum_into(src, out)` | YX or ZYX, centered side three, reflected edges, no scratch. |
| `median_into(src, radius, out, *, boundary="zero", cval=0, scratch=None, policy="total")` | [Odd median](operations/median.md) on YX and ZYX. Zero exterior by default. `boundary="reflect"` repeats the edge and must be requested explicitly in the private adapter. The minimum flat workspace is `(2r+1)^k` source elements for `k` nonsingleton axes, allocated when omitted. Floats also allow `policy="propagate"` for active NaNs. |
| `median_preferred_scratch_len(shape, dtype, radius)` | [Preferred source elements](operations/median.md#preferred-integer-workspace) per worker. Supplying this many allows UInt8 and UInt16 rolling histograms for 5³ and 7³ on three active axes. Slice a rental to the intended length. |
| `median_plan(dtype, size=None, footprint=None, origin=0, boundary="zero", cval=0, *, axes=None, policy="total")` | [Footprint median](operations/array-filters.md) on YX or ZYX. Count every active entry, including repeats on singleton axes. For even counts select the upper middle vote. Use `plan.workspace(shape)` elements of `plan.workspace_dtype`. |
| `resize_into(src, out, *, mode="linear")` | YX or ZYX, shape from destination. [Endpoint resize](operations/geometry.md), linear or nearest. |
| `correlate_into(src, weights, out, *, boundary="zero", cval=0)` | YX or ZYX numeric, finite odd matching-rank kernel in supplied order, zero exterior by default, [fused accumulation](scalar-types.md), no image scratch. Caller guarantees finite image values and representable sums. |
| `gaussian_zyx_into(src, sigma, out, *, order=0, radius=None, scratch=None, boundary="zero", cval=0, axes=None)` | 2D or 3D numeric, [ZYX smoothing](operations/gaussian-3d.md) with Float64 FMA at every radius. See [first partials](operations/dense-spatial.md#single-gaussian-partial) for order. Historical SciPy results can differ at integer truncation boundaries. Sigma and explicit radius are scalars, YX pairs or ZYX triples. Finite nonnegative sigma, default radius floor(4σ+0.5). Exact zero skips that axis. Use flat typed scratch of H×W×max(0,active axes−1) elements for the standard path. [Mixed precision and ordered axes](operations/dense-spatial.md#filter-axes) use one line. Allocate scratch if omitted. Coefficients are planned per call. |

Images are native-endian, aligned, C-order plain ndarrays without dtype metadata or negative strides. Require nonempty arrays of a supported rank. Allow read-only sources. Return the exact supplied writable disjoint output of the same shape and dtype unless stated otherwise. Check scratch including its unused tail for overlap. Reject unsupported arrays and arguments with ValueError before writes. Do not copy, coerce or assemble arrays. Failures after starting execution propagate and invalidate output. Host dispatch, warnings, tiny-sigma conventions, classes and fallback stay in qim3d.

FFT plans own native tables only. Use `forward_into` and `inverse_into` to
preserve the input. Real `inverse_consume` overwrites the packed spectrum,
saving one packed volume of scratch. Complex plans also offer
`forward_in_place` and `inverse_in_place`. Give each concurrent call
its own flat Float32 scratch from `plan.workspace_len(inverse, consume=...)`
or omit scratch for automatic allocation. See the [examples](../docs/API.md#fourier-transforms).

The [C header](../crates/chunkprocessing-ffi/include/chunkprocessing.h) uses checked element counts. The following full-volume filters take depth, height, width, source pointer and length. Extrema append destination and length. Resize appends output dimensions and interpolation (0 nearest, 1 linear). Correlation appends kernel dimensions, weights and length. Median appends radius and boundary (0 zero, 1 reflect). Gaussian appends three doubles and optional three UInt64 radii by pointer. Each ends with destination and length, followed for median and Gaussian by typed scratch and length. Empty Gaussian scratch uses null and zero.

See [whole-array filters](operations/array-filters.md) for YX and ZYX
neighborhood plans, grayscale morphology, additional Gaussian modes
and reflected Sobel magnitude.

[Dense derivatives and rectangles](operations/array-analysis.md) extend
the filter plans, integer Sobel and whole-array tensor analysis.

See [whole-volume segmentation and resampling](operations/dense-spatial.md) for labeling, boxes, EDT, sampling plans and filter axes.

The [whole-array extensions](operations/qim3d-extensions.md) describe
`shear_plan`, `float_bounds`, `gaussian_derivative_into`, `grey_plan(...,
structure=...)` and spline sampling with `prefilter=True`. A spline
plan's `workspace()` counts doubles. A grayscale plan's
`workspace(shape)` counts elements of `plan.workspace_dtype`.
The default uses the image type. [Wide integer morphology](operations/wide-morphology.md)
uses Int64. Use `plan.workspace_bytes(shape)` for the caller cache size. The private qim3d
adapter takes the matched library handle first.

## Stretch and XYZ fields

Use `stretch_into(src, in_lo, in_hi, out_lo, out_hi, out)` for the
[64 stretch pairs](operations/typed-spans.md#fused-intensity-stretch).
Use equal nonempty shapes of rank 1–4 with dense native scalar arrays.
The output dtype selects the final store. Boolean and 64-bit integer
arrays are excluded. No general cast or inferred range is supplied.

`cross3_into(a, b, out)` takes three XYZ triples of independent arrays
or arrays with a leading component axis. All nine components have the
same rank 1–4 shape and Float32 or Float64 dtype. Empty fields are valid.
Both calls return the supplied output, require writable disjoint outputs,
borrow aligned C-contiguous components synchronously, and allocate only
fixed-size Python call metadata. See [field arithmetic](operations/typed-spans.md#two-field-xyz-cross-product).
