# Synchronous CPU binding experiment

[Packed binary masks](operations/binary-images.md) add private v1 calls for
whole rows and volumes plus independently borrowed Z planes. Pair the
new wrappers with a matching native build. No changes to the byte ABI.

[HDF5 regions](operations/hdf5.md) use a separate [private ABI](../hdf5/include/hdf5.h)
with matching dtype, active byte length and rank checks. An unfinished
writer aborts on release. The host pins the buffer for one synchronous call.

[Local Zarr v3](operations/zarr.md) has a separate [private ABI](../zarr/include/zarr.h).
The optional Python module and .NET ZarrArray use one synchronous call per
physical block. Python additionally uses `cp_zarr_v1_read_volume` and
`cp_zarr_v1_write_volume` for one complete resident array per call.
Pair this wrapper with the extended storage binary. The .NET ABI is unchanged.
No Zarr exports are required in the numerical library.

[One-file TIFF I/O](operations/tiff.md) has its own optional
[private ABI](../tiff/include/tiff.h), shared by the Python module and
.NET handles. It does not change the required numerical exports.
Use the [separate build and interchange tests](../tiff/README.md).

[Whole-array extensions for qim3d](operations/qim3d-buffers.md) add private
v1 functions without changing any .NET entry point. Match the Python
wrapper with the extended native binary. Integer derivative scratch counts
Float64 elements, the query returns bytes. Strided sampling calls append
a pointer to three positive UInt64 element strides in ZYX order. The
input count covers the reachable storage span, including initialized gaps.
The caller holds the entire span immutable until return.

[64-bit image samples](operations/integer64.md) add typed entry points to
the same private C signatures. Use matching managed and native builds. Source pixels,
levels and sparse keys are fixed-width integers. Label capacity and
descriptor layout are unchanged.

P/Invoke and a ctypes adapter exercise a private, versioned [C interface](../crates/chunkprocessing-ffi/include/chunkprocessing.h) in the same release binary on 64-bit hosts. Only .NET currently exercises the binary line and component calls. The [local numerical packages](packages.md) pair both adapters with the same release binary. The host chooses production dispatch.

[Symmetric 3×3 eigenproblems](operations/batched-eigen.md) accept independent
component spans in Rust and .NET or full ZYX planes in Python.
[Prepared dense equalization](operations/equalization-noise.md#prepared-dense-replay-issue-3)
retains its ordered prefix and ranks in the calling application. Both families
operate synchronously with fixed internal storage.

[FFT plans](operations/fft-plans.md) add disposable native tables. The plan
retains no buffer addresses. Python exposes dense XYZ. .NET also exposes XY
and in-place Z over dense tiles or exclusive consecutive slabs. Both bindings
enable the Rust `fft` feature and require matching builds.

The [dense scalar contract](scalar-types.md) covers the generic whole-array functions in Python and typed spans in .NET. StackProcessing plane calls retain their client-specific scope.

See [StackProcessing plane and slab operations](operations/stack-planes.md) for explicit-spacing geometry, banded signed distance, Sobel magnitude, fused derivatives and additive counts.

## Matching builds

The wrapper, [C header](../crates/chunkprocessing-ffi/include/chunkprocessing.h) and native library form a versioned set. Keep the supported calls and limits fixed for each set and verify the exported functions with the [binding checks](../bindings/README.md) at build and packaging time. A client can select a route from the documented operation, dtype, layout and parameter rules. No runtime `supports(operation)` interface is needed.

### Numerical compatibility

Keep distribution identity, ABI generation and cumulative numerical API
revision independent. The private C queries are `uint32_t cp_v1_abi(void)`
and `uint32_t cp_v1_api_revision(void)`. Both are constant, synchronous
and allocation-free. The current native build reports 3 and 11 respectively.
Revision 11 adds [planar images](operations/planar.md), typed XY fields,
row-strip calls, disk filters and rank-aware stationary points. Use a matching
wrapper and native build. No existing ABI 3 descriptor changed size.
Revision 10 adds [physical measures](operations/measures.md) through
`cp_v1_length` and `cp_v1_binary_volume`. Python also binds `cp_v1_surface_area`.
Revision 9 adds [drawing](operations/drawing.md) through `cp_v1_draw`.
Revision 8 adds [subpixel extrema and Hessian sampling](operations/stationary.md),
matrix determinant and trace, batched intersections and affine vertex
transforms. Both bindings check all four additional exports at initialization.
The native critical point contains six Float64s (XYZ, descending eigenvalues)
followed by UInt64 kind. The stationary descriptor table has one whole
volume at Z=0 or four consecutive full XY planes. A null point requests
detection. A non-null XYZ point requests six Hessian entries. Intersection
progress uses a pair index and stationary progress uses a cell index.
Both use UInt64.MaxValue for completion.
Revision 7 adds the open isosurface and separate face caps through
`cp_v1_surface_plane`. Mode zero measures the open surface. Modes 1–6
select MinX, MaxX, MinY, MaxY, MinZ and MaxZ. Both input planes are real.
The managed API uses `MarchingTetrahedraPlaneInto` for open extraction and
`MarchingTetrahedraPaddedPlaneInto` for the revision 6 operation.
Revision 6 adds [streaming mesh extraction and area](operations/surface.md)
to .NET. Rust and .NET represent each
triangle as nine contiguous Float64 values in A, B, C order with XYZ at
each vertex. The private mesh batch stores two UInt64s (count, next cell)
with UInt64.MaxValue for completion.
ABI 3 rejects wrappers expecting the earlier sign for odd finite differences
and direct gradient components. Use the [positive ramp convention](operations/filters.md#derivatives)
in all three interfaces.
Revision 5 adds [physical boundary settings](operations/boundary.md)
including typed constant median fills and convolution and correlation
on volumes and windows. Wrappers select zero explicitly where an older ABI
entry point encodes reflection as zero. The selector values and C layouts stay the same. Rebuild both wrappers and the native library together.
Revision 4 corrects [convolution orientation](operations/convolution-3d.md#orientation)
and aligns standard correlation precision. The changed numerical meaning
requires a new compatibility boundary so older wrappers also reject the
new binary. ABI 2 also removes the two 32-bit saturating Sobel exports.
The remaining private `cp_v1_` symbols keep their names and C signatures.
Revision 4 also specifies [descending structure tensor eigenvalues](operations/array-analysis.md).
The dense analysis entry points reject the former ascending selectors 2 and 3.
Rebuild the library together with its Python wrapper.
Revision 3 adds [shared physical boundary rules](operations/boundary.md)
for Gaussian and median volumes and windows. It includes revision 2.
Revision 2 includes packed masks, mixed stretch and two-field cross products.
Publish the binding's contract via Python `API_REVISION` and .NET
`Native.ApiRevision`, independent of the selected binary.

Require **equal ABI**, **native revision ≥ binding revision**, a supported
pointer layout and **all** statically required exports for that binding.
A future revision on the same ABI must preserve earlier contracts. A
breaking change needs a separate compatibility boundary. Do not select
operations dynamically. Pre-query libraries cannot establish the required revision
and must fail. An installed historical wrapper retains its own checks.

Validate once per selected Python backend or managed type initialization.
Python raises `BackendUnavailableError` on a failed open. .NET reports
`Native.IsAvailable == false` with `Native.UnavailableReason` and preserves
the existing unavailable call behavior. No buffer is needed for negotiation.
Only benchmark drivers may use partially matched historical libraries.
Keep per-call buffer checks. After a kernel starts, propagate errors and
discard any partial result. Optional storage libraries remain independent.

Test same and later revisions, older revisions, missing query, wrong ABI,
missing operation even at a valid revision, cache reuse and untouched
destinations. An older wrapper that requires revision 1 and checks the
minimum may accept either 1 or 2 if its exports are present.

## Adapter signatures

For [zonohedral morphology](operations/binary-morphology.md), pair
managed and native binaries from the same build. Development erosion
uses reflected offsets and reverse line order. Query each pass for its
own support. The exact ball and histogram moment methods are Rust-only.

The [borrowed histogram contract](operations/statistics.md#borrowed-histogram-estimators)
adds `Native.OtsuThreshold`, `Native.MomentsThreshold` and `Native.Quantile` to the development
binding. Pair it with a native build exporting `cp_v1_histogram_estimate`.
The managed descriptor borrows its spans without copying. Rust checks
the current counts and coordinates on each query. The Python threshold
estimation policy remains in qim3d.

The [Python volume interface](python.md) is the target for new Python integrations. The optional [window calls](#whole-volumes-and-z-windows) accept consecutive Z owners. StackProcessing retains its plane and window interfaces.

The additional .NET contracts cover [Gaussian axis planning](operations/gaussian-3d.md#identity-and-pass-planning), [median support, typed scratch and plane output](operations/median.md#interfaces), [individual axis passes and their required planes](operations/axis-pass.md), [pointwise spans](operations/pointwise-bindings.md) and [ordered reductions with caller-owned state](operations/reduction-bindings.md). These additions require matching v1 binaries. Python Gaussian uses the reflected ZYX volume path and Python median offers reflected or zero exterior.

The [typed span contract](operations/typed-spans.md) extends statistics, projections and casts and adds accumulating left-edge histograms and fused stretch (64 pairs). It also defines `Cross3Into` for two independent XYZ fields in Float32 or Float64. Use the generated concrete overloads in [TypedSpans.g.cs](../bindings/dotnet/TypedSpans.g.cs).

[Equalization and noise](operations/equalization-noise.md) use the [generated replay overloads](../bindings/dotnet/Replay.g.cs). Prepare B+1 cumulative entries and B exclusive ranks per replay. Dense equalization supports signed and unsigned 8/16-bit pixels. Sparse and left-edge replay and all noise calls support the eight numeric types. Use finite parameters and one [RandomGenerator](operations/equalization-noise.md#caller-owned-random-generator) per worker, created once outside the span loop. The indexed overloads also support order-independent replay. The maximum Poisson rate is 2^40. See [measurements](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/REPLAY.md) before routing small spans.

For fixed, axis and median calls see the [full plane overloads and workspace query](numerics.md#interfaces-and-resource-bounds). Short forms remain available. For UInt8 and UInt16 median use the [optional typed workspace query](operations/median.md#preferred-integer-workspace) to opt into blocked or hierarchical histograms with a larger active span. The existing queries still return the minimum.

The [managed wrapper](../bindings/dotnet/Native.cs) exposes synchronous static methods on `ChunkProcessing.Native`. Check `IsAvailable` before calling and deploy the matching native build. In development sources, `Plane(ulong Z, byte[] Storage, int ByteOffset, int ByteLength)`
names an active byte interval. The existing three-argument constructor
starts at zero. Keep global Z independent of the owner and offset.
Require nonnegative offset and length, length at most storage size minus
offset, and correct element alignment and length. Pin for the call and
advance the data pointer before passing the original native descriptor.
Disjoint planes may share an owner. Include only active intervals in
alias checks, including writable distance planes and external descriptor
tables. Reject malformed or overlapping writable ranges before writing
results, and release all pins on failure. The caller must enforce rental
limits within physical capacity. For example, `Plane(7UL, slab, 128, 64)`
borrows bytes 128 through 191. No copying or per-plane allocation.
Dimensions and plane coordinates are in ZYX order. The method determines the sample type.

```csharp
void ThresholdInto(ReadOnlySpan<ushort> input, ushort level, Span<byte> output)
void MaximumPlaneInto(ulong depth, ulong height, ulong width, ulong z,
    ReadOnlySpan<Plane> planes, Span<ushort> output)
void ConvolvePlaneInto(ulong depth, ulong height, ulong width, ulong z,
    ReadOnlySpan<Plane> planes, ulong kz, ulong ky, ulong kx,
    ReadOnlySpan<float> weights, Span<float> output)
void ConvolvePlaneInto(ulong depth, ulong height, ulong width, ulong z,
    ReadOnlySpan<Plane> planes, ulong kz, ulong ky, ulong kx,
    ReadOnlySpan<float> weights, Span<ushort> output)
BinaryPass[] BinaryPlan(BinaryFilter filter, uint radius)
BinaryPass[] BinaryPlanXY(BinaryFilter filter, uint radius)
void MapRgbInto(ReadOnlySpan<byte> packed, ReadOnlySpan<byte> table, Span<byte> output)
void SplitRgbInto(ReadOnlySpan<byte> packed, Span<byte> r, Span<byte> g, Span<byte> b)
void JoinRgbInto(ReadOnlySpan<byte> r, ReadOnlySpan<byte> g, ReadOnlySpan<byte> b, Span<byte> packed)
void MagnitudeInto(ReadOnlySpan<float> x, ReadOnlySpan<float> y, ReadOnlySpan<float> z, Span<float> output)
void LogicInto(Logic op, ReadOnlySpan<byte> a, ReadOnlySpan<byte> b, Span<byte> dst)
void NotInto(ReadOnlySpan<byte> src, Span<byte> dst)
void SquaredMagnitudeInto(ReadOnlySpan<float> x, ReadOnlySpan<float> y, ReadOnlySpan<float> z, Span<float> dst)
void Project3Into(ReadOnlySpan<float> x, ReadOnlySpan<float> y, ReadOnlySpan<float> z,
    ReadOnlySpan<float> rows, Span<float> a, Span<float> b, Span<float> c)
void OuterProduct3Into(ReadOnlySpan<float> gx, ReadOnlySpan<float> gy, ReadOnlySpan<float> gz,
    Span<float> xx, Span<float> xy, Span<float> xz, Span<float> yy, Span<float> yz, Span<float> zz)
```

For each [binary pass](operations/binary-morphology.md#composition-and-net-contract) use `(ulong First, int Count) InputRange(ulong depth, ulong z)` to select the previous pass's planes. Call `void ApplyInto(ulong depth, ulong height, ulong width, ulong z, ReadOnlySpan<Plane> planes, Span<byte> output)` on that pass. Keep each owner alive through its final synchronous use. Radius zero returns an empty plan. The host forwards the input.

The [component contract](operations/cpu-extension.md#components-and-color) requires three packed bytes per RGB pixel. For .NET lookup, pass one 768-byte span containing the red, green and blue tables in that order. The adapter borrows each 256-byte table directly. Each vector component and scalar output has the same sample count. Disallow empty spans and writable overlap. Read-only components may share a buffer. No automatic split, join or normalization occurs.

Use the [Python module](python.md) or an explicit backend returned by `open_backend()`. The caller provides the output and receives the same array by identity. The host resolves defaults and fallback before dispatch.

```python
threshold_into(src, level, out)
maximum_into(src, out, *, policy="total")
minimum_into(src, out, *, policy="total")
```

The header defines the exact C prototypes. Status 0 means success. Invalid request (1) and overlap (2) map to ArgumentException or ValueError. A caught panic (3) invalidates the output and maps to InvalidOperationException or RuntimeError. Fallback is a host decision before execution.

## Behavior

For the optional StackProcessing integration checks load matching compiled `ChunkProcessing.dll` and `Chunk.Core.dll`. The current host threshold calls the same Rust library. Compare both routes to the independent UInt16 equality fixture. In a separate process with only the managed assemblies, require `Native.IsAvailable = false` and `Native.ThresholdInto` to throw `PlatformNotSupportedException` before writing. Verify guards, input and pool balance. Do not invoke the host threshold as a missing-runtime fallback.

- [Threshold](operations/threshold.md) accepts an active contiguous span of any supported numeric type and an equally long disjoint byte span. Empty spans succeed. .NET uses inclusive comparison and u8 values 0/1. Python uses strict comparison and writes 0/1 directly to a writable NumPy bool destination. Require a native, aligned C-contiguous ndarray, rank 1–4, and a level in the source range. Python also accepts Boolean input. An unavailable library raises `BackendUnavailableError`. Invalid arrays and levels raise `ValueError` before writes. Fallback belongs to the caller.
- [Maximum](windows.md#maximum-binding-subset) accepts clipped UInt16 source planes through the same descriptor convention. The dense Python path passes the entire volume in one call. Rust checks the complete output for overlap before writing.
- [Convolution](operations/convolution-3d.md) emits one XY plane for [all six StackProcessing types](numerics.md). Require ZYX dimensions and weights, full contiguous XY planes tagged by global Z, in order with exactly the clipped halo. For more than 64 inputs pass the workspace returned by Native.PlaneWorkspaceBytes. For f32 the caller guarantees finite image data and representable sums. Validate weights, lengths, coverage, alignment and destination disjointness including the descriptor table before writes. Each plane may have a separate owner. No halo assembly or result copy. The UInt16 kernel has a fixed stack accumulator. Invalid arguments fail before mutation. An unexpected native failure invalidates the destination.
- The host keeps all storage alive, inputs immutable and the destination exclusive until synchronous return. Rust cannot establish allocation provenance from pointers. .NET uses active byte lengths, retains the actual pooled owners in the F# caller and pins for the call only. Python holds strong references while ctypes releases the GIL. No concurrent mutation, asynchronous pointer use, or retry after execution starts.
- Verify shared fixture values, equality at the threshold, output addresses, native dispatch, unsupported input fallback, immutable sources, oversized rentals, split planes, physical ends and a missing interior neighbor. Check aliasing, length, alignment and shape failures with guarded destinations. Exercise pin cleanup and balanced F# references on success, exceptions and cancellation between calls. Keep timings outside routine tests.

## Batched maximum and typed convolution

- Fixed and axis Int32 calls retain Float32 coefficients and now accumulate in Float64. The [type table](operations/convolution-3d.md#rust-calls) also covers the Rust-only UInt32 and Float64 plane calls.
- `cp_v1_convolve_u16` matches `cp_v1_convolve` with cp_plane_u16 inputs and uint16_t output. Weights remain Float32. The managed overload infers the type from the destination. Apply the [UInt16 fixed plane](operations/convolution-3d.md#uint16-fixed-plane) rules. Release all pins on partial setup, rejection and success.
- `cp_v1_maximum_volume_u16(depth,height,width,src,len,dst,dst_len)` takes one whole volume. `cp_v1_maximum_slabs_u16(depth,height,width,z_start,slabs,count,dst,dst_len)` takes ordered cp_plane_u16 records. Each record describes a full XY slab starting at its global Z. Derive each slab depth and output depth from exact positive multiples of height × width. All dimensions, origins and counts are u64. Inputs are const and output is writable UInt16. Preserve the original single-plane C entry point.
- The C slab call takes a local array of descriptors. The Python module uses the dense entry point for arrays and the region entry point for explicit windows. Use aligned native C-order 3D UInt16 arrays with positive extents. Require a disjoint writable destination. Allow read-only sources. Emit exactly the requested full XY group starting at z_start. Check abutting order, bounds, no gaps and clipped radius-one coverage before writing. Extra coverage is allowed. In Python return out by identity. Invalid direct calls raise ValueError. The wrapper uses one native call per supported volume.
- Apply radius one on all axes with reflection at physical edges. Check dense, singleton and uneven groups against shared fixtures and SciPy. One call borrows every source without pixel staging. The caller supplies one descriptor per local owner and bounds that count independently of global depth. Native application uses constant workspace for dense and slab inputs, with at most three active slab views and no heap allocation. Validate the entire table before the first output write, including extra owners outside the requested support. No internal scheduling.

## Byte logic and three-component transforms

StackProcessing 05a9e98d supplies equally located active spans. LogicInto, NotInto, SquaredMagnitudeInto and Project3Into wrap the [existing numerical kernels](operations/cpu-extension.md) with no scheduling, packing, per-call allocation or image scratch. Each C call takes a pointer followed by a uint64 element count for every span in managed order. Except for the coefficient table all lengths must equal the same positive N. Inputs may repeat. Disallow even partial writable overlap with any other span, including the coefficient table. Validate every span and operation code before writing any output. Use the existing v1 statuses and managed exceptions. Retain no pointer beyond the synchronous call.

| Native method and C export | Rule | Reference |
|---|---|---|
| LogicInto · cp_v1_logic_u8 | Leading int32 code 0 And, 1 Or, 2 Xor, 3 Difference. First three are bitwise for all bytes. Difference returns 1 for nonzero A and zero B, otherwise 0. Reject any other code. | StackChunk.fs maskAnd/Or/Xor and StackBinaryMorphology.fs binaryDifferenceStage |
| NotInto · cp_v1_not_u8 | Return 1 for zero and 0 for every other byte. | StackChunk.fs maskNot |
| SquaredMagnitudeInto · cp_v1_squared_magnitude_f32 | Sum the three squared Float32 samples in component order. Avoid a square root and its extra rounding. | Chunk.fs vectorMagnitudeSquaredFloat32 |
| Project3Into · cp_v1_project3_f32 | Supply nine Float32 weights in row-major order. Compute three row dot products with XYZ, writing one separate component per row. The host converts its basis once. | StackChunk.fs projectVectorBasisFloat32 |

For projection and squared magnitude use finite Float32 samples and weights with representable products and sums. Keep separate Float32 multiply and add rounding. Check exact results on simple cases, including (3,4,0) → 25 and a nonsymmetric matrix. Exercise all byte pairs, repeated inputs, singleton and irregular tails, guard bytes, invalid sizes, late overlap, parallel disjoint calls and release after failure. The scheduler retains both branches through Difference and owns each result.

### Symmetric outer product of three Float32 components

The adapter maps XX, XY, XZ, YY, YZ, ZZ to Rust
[`SymmetricMatrix3`](operations/cpu-extension.md#named-symmetric-matrices)
once per call. This also applies to the Hessian plane outputs, tensor
and Hessian responses and batched symmetric eigenproblems. The Rust
struct has no ABI layout guarantee. Keep the existing private C pointer
and length arguments or pointer tables and validate before borrowing.

StackProcessing `d1cda8f1`, StackChunk.fs `structureTensorOuterProductFloat32`,
already owns the gradients and schedules later smoothing. Use
`Native.OuterProduct3Into(gx, gy, gz, xx, xy, xz, yy, yz, zz)`.
The private `cp_v1_outer_product3_f32` export takes nine pointer and UInt64
element-count pairs in that order. Pin only for the synchronous call.
Require equal positive counts. Inputs may overlap one another, including
partially. Reject any destination overlap with any other active span.
Check all lengths, ranges and aliases before writes. Return v1 invalid
or overlap status, surfaced as ArgumentException. Ignore unused rental
capacity. The caller retains and releases all owners.

The [Rust product contract](operations/cpu-extension.md#symmetric-outer-product)
includes nonfinite samples. Require identical products on singleton, odd,
partitioned and concurrent disjoint calls. Verify guards, atomic rejection
and zero warmed managed allocations. Benchmark one worker against the
StackProcessing F# Vector loop on small and large planes with reused
buffers. Include pinning, first call, warm medians and allocation counts.
Keep the streamed pipeline comparison in StackProcessing.

## Additional Python exports

[Whole-array filters](operations/array-filters.md) specify the additional
Python-only private exports and scratch requirements.

See [dense analysis](operations/array-analysis.md) for private component
tables, rectangle descriptors and promoted Sobel outputs.

[Whole-volume segmentation and resampling](operations/dense-spatial.md) extends the private Python ABI. Labeling returns a count and boxes return three output arrays.

For a complete ZYX mask, .NET exposes
`int Native.ConnectedComponentsInto(Shape3 shape, ReadOnlySpan<byte> src, Span<uint> parents, Span<uint> dst)`.
Use `Native.LabelParentLength(shape)` for the minimum number of parents.
Both .NET routes use `cp_v1_region` with connectivity 1 and UInt32 labels.
Require disjoint buffers and exact source and destination lengths N.
Python retains its existing signed label width selection. No extra heap storage.
See [whole-volume six-connectivity](operations/objects.md#whole-volume-six-connectivity).
The Python equivalents remain `label_into(src, 1, labels, parents)` and
`resize_into(src, out, mode=...)`. The existing .NET `ResizeInto` takes
the two explicit shapes.

See [qim3d extensions](operations/qim3d-extensions.md) for private
`cp_v1_spline_*`, `cp_v1_derivative_volume_*`, `cp_v1_structured_volume_*`
and `cp_v1_float_bounds_*` entries. The original `cp_v1_sample_*` signature
is unchanged. Operation 4 takes nine row-major doubles in the first
mapping pointer for integer shear amplitudes. Convert this descriptor to
the same affine mapping as operation 2 before sampling. Keep the .NET resampling,
Gaussian and binary morphology profiles separate.

[Widened integer morphology](operations/wide-morphology.md) adds
`cp_v1_structured_wide_volume_*` for all six integer pixel types.
The separate symbols take Int64 heights and Int64 scratch. Existing
`cp_v1_structured_volume_*` calls retain Float64 heights and image-typed
scratch. Rebuild the matched native and Python adapter together.

### Tensor keypoints

[Float32 keypoint contract and examples](operations/keypoints.md).
The private ABI adds cp_v1_convolve_xy_f32 (zero=0, replicate=1),
cp_v1_stencil_f32 op 4 (gradient with replicated XY),
cp_v1_tensor_response3_f32 and cp_v1_strict_maxima_plane_f32.
Plane and span lengths count elements. Maxima writes a disjoint UInt64
count on success only. Empty index storage may be null for narrow planes.

For [Hessian, LoG and DoG](operations/keypoints.md#hessian-log-and-dog),
stencil codes 5 and 6 replicate XY for Hessian and Laplacian respectively.
`cp_v1_hessian_response3_f32` takes six components, kind 0/1/2 for
Blob/Tube/Sheet, Float64 sigma and a separate output.
`cp_v1_strict_scale_extrema_plane_f32` takes a flat descriptor table
ordered lower, current, upper with absent triples omitted. Presence bits
0 and 1 designate lower and upper. Current is required. Maxima count
and offset rules apply. See the [declarations](../crates/chunkprocessing-ffi/include/chunkprocessing.h).

### Python array revision 2

Use `_native.load_matched(path)` and `_native.ARRAY_FILTER_REVISION >= 2`.
[Filter and measurement rules](operations/array-round-two.md) cover
`cp_v1_sobel_wide_volume_*`, mixed typed derivative, Gaussian, extrema,
median, neighborhood and rectangle exports and `cp_v1_boxes_yx_*`.
The rectangle descriptor can append three ordered axis IDs and three
mode codes to its two Int32 triples of sizes and anchors. YX measurement
calls use a trailing singleton, distinct from filter layout.
[Integer spline exports](operations/qim3d-extensions.md#prefiltered-splines)
share the floating spline signature with typed source and destination.

### Six-connected slab labels

[Local scans, face joins and ordered replay](operations/slab-labels.md)
use the private cp_v1_slab_parent_len, cp_v1_label_plane_{u32,u64},
cp_v1_merge_label_faces_{u32,u64}, cp_v1_compact_labels_{u32,u64} and
cp_v1_remap_labels_{u32,u64} exports. The scan returns the total
provisional count via a separate disjoint UInt64. On status 0, count
at least the parent length means insufficient space and no span writes.
All other failures use the usual status codes. The .NET wrapper pins
active spans only for each call. Label replay is exclusive to Rust and .NET. Python window labeling still needs the entire domain.

## .NET numerical memory accounting

Ship [ChunkProcessing.Memory.csv](../bindings/dotnet/ChunkProcessing.Memory.csv)
as an assembly resource of that name and a standalone file in the core NuGet
package. Each public numerical method on Native, BinaryPass and FftPlan
has one entry across its overloads. Load once at planning time. The resource
requires no native call or source checkout. Storage codecs have separate
lifetimes and are outside this table.

Count the incremental live **heap payload** requested by one successful
call after runtime initialization. Borrowed inputs, outputs, descriptors,
caller workspace and previously held plans contribute zero here. Budget
them once in StackProcessing. Account for stack reservation, runtime handle
tables, object headers, allocator overhead and pool slack separately.
The result is a numerical payload model, unsuitable as a bound on RSS.

For each operation multiply the two byte columns by the unit count with
checked arithmetic. Peak includes the part retained on return. A plan's
retained payload stays live until its last user releases it. Use the maximum
for serial calls with disjoint lifetimes and sum simultaneously live calls.
A missing entry, unsupported model or unknown cost must never mean zero.
Only use estimates for forecasting. Use bounds for admission control.

The CSV uses ASCII identifiers, one header, no quoting and the following fields.

| Field | Meaning |
|---|---|
| operation | Type.Method within ChunkProcessing |
| phase | query, plan, apply or release |
| quality | exact requested payload, upper bound or unknown |
| units | See below |
| peak_bytes_per_unit | Additional peak heap payload, including any result retained |
| retained_bytes_per_unit | Portion still live after success |
| loan_query | Optional existing sizing helpers separated by +. These identify excluded loans, never additional internal allocations. A dash means no helper listed. |

- `one` uses count 1. This includes zero-cost cases.
- `axis_taps` uses the nonidentity Float32 tap count from PlanGaussianAxis.
  Use zero at zero sigma. Otherwise take the explicit odd width or round
  ceil(2 sigma + 1) up to odd.
- `keypoint_taps` uses 2 ceil(3 sigma) + 1. For `tensor_taps` sum the
  counts for sigma and rho for PlanTensorKeypoints. For StructureTensorInto,
  StructureTensorWindowInto and StructureTensorWorkspaceLength, use the
  explicit radii. Each positive scale contributes 3 × (2r + 1) Float64
  taps, zero scale contributes none. These calls retain no coefficients.
- `zyx_taps` sums 2r + 1 over axes with positive sigma. Use the supplied
  radius or floor(4 sigma + 0.5). GaussianZyxInto holds Float64 weights
  during the call. For sigma [0,1,2] and default radii the peak is 208
  bytes and retained storage is zero, independent of voxel type and shape.
- `box_taps` sums `2r + 1` across all YX or ZYX axes for `BoxInto`,
  including axes with zero radius. Each Float64 coefficient contributes
  eight bytes of temporary heap payload. For example, radii [0, 0] require
  16 bytes, while [0, 1, 2] require 72 bytes. The separately supplied
  sample scratch is a caller-owned loan and is not included in these counts.
- `binary_lines` uses 13 for BinaryPlan or 12 for BinaryPlanXY, doubled
  for opening and closing. The managed BinaryPass array has 20 bytes per
  element on supported targets. After planning use its actual length.
- `opaque` has blank byte fields. FFT planner tables and transient planning
  memory depend on backend and factorization. Reserve separately before
  scheduling. The execution scratch lengths are Float32 element counts.

For example, a UInt32 label scan with a borrowed parent span adds zero
image heap bytes. Use LabelParentLength for worst-case capacity, or budget
a possible retry with old and new rentals simultaneously live. A typical
component count is unsafe as a capacity guarantee. For signed distance,
the caller provides 8 × FieldLength + LineBytes. The line count in bytes
already includes external descriptors. For other large plane tables consult
PlaneWorkspaceBytes. Up to 64 descriptors and pin handles use bounded stack
storage (32 bytes per pair on 64-bit targets). Worker stack headroom also
covers compiler frames and fixed local arrays.

## Whole volumes and Z windows

The [volume contract](operations/volume.md) applies to both adapters.
A dense call goes straight to the Rust volume operation. The matching
window call lends increasing, consecutive full-XY slabs (one or more
planes each) to the window operation in one native call. A single slab
can cover a proper subregion. Pass the global input shape, owners, first
output Z and contiguous destination. For resize pass the logical output
shape too. For crop and affine the destination supplies XY and depth.
The caller supplies halos. Rust checks coverage and physical boundaries.
There is no concatenation, plane loop or numerical fallback in either host.

For [planar images](operations/planar.md), use a separate YX descriptor
in the public interface. The private region request encodes rows as
[height,1,width] with the first output row in the Z slot. Dense rank-neutral
calls that run the existing three-axis kernels instead use [1,height,width]
with no active Z support. The opcode selects the interpretation. Packed
directional filtering adds four to the volume operation code for a plane.
Planar gradient and Hessian outputs are X,Y and XX,XY,YY respectively.
For disk, rectangle and offset filters `arg[2]=1` queries scratch in
sample elements. Rectangle metadata is height, width, row anchor and
column anchor. Explicit neighborhoods borrow signed Int32 YX pairs.
Field operations with no slab table use the weights and metadata slots
as the second and third read-only fields. They need no descriptor scratch.

Python uses `cp.window(shape, slabs, first_z=0)` with a sequence of ZYX
ndarrays. Call e.g. `w.resize_into(output_shape, z, out, mode="linear")`,
`w.maximum_into(z, out)` or `w.label_into(connectivity, labels, parents)`.
Resident `cp.resize_into`, `cp.maximum_into` and `cp.label_into` stay
unchanged. The explicit window API has the same numerical conventions
as the corresponding default resident call, including strict threshold,
total order, zero exterior for median and ZYX smoothing. Keep Python's
existing scale-space analysis methods distinct from the direct Float32
stencils (`gradient3_into`, `hessian3_into`, `laplacian_into`, `sobel3_into`).
.NET uses `Native.ResizeWindowInto<T>(shape, slabs, output, z, dst, ...)`
and similarly named methods. Each Plane gives the initial Z and the active
byte interval of a slab. Preserve inclusive threshold and UInt32 labels.
Both label calls and object edits require full source and output coverage.
For crop and affine .NET takes the global target shape after Z. Python
infers the local extent and uses Z for the first global output plane.
The slab replay primitives remain separate.

Test dense, singleton and split versions directly, including partial
destinations, missing halos, wrong lengths, gaps, byte offsets and
overlaps. Recheck all array properties at call time. Loan metadata for
large owner lists via Native.WindowWorkspaceBytes(count) in .NET.
Python creates owner metadata when numerical scratch is supplied. Gaussian and tensor calls also prepare native coefficients.
Clear externally loaned pointer tables on return. A matching native build
is required. No runtime capability negotiation or automatic scheduling.

### Private region descriptor

The [C header](../crates/chunkprocessing-ffi/include/chunkprocessing.h)
defines `cp_region`. Use `cp_v1_region_bytes(count)` to size the native
view table, aligned to eight bytes. Up to 16 owners need no external
view loan. The managed `WindowWorkspaceBytes` includes the additional
pin table beyond 64 owners. No pixel or numerical scratch is included.
The request, source, table and weights are immutable. Destination, scratch
and external metadata must be mutually disjoint and separate from all
immutable ranges. All slots use byte lengths except slab descriptors,
which count typed elements. The return is a nonnegative result or a
negated status. Use the same binary as the adapter.

| Operation | Integer arguments | Real values | Additional storage |
|---|---|---|---|
| Resize | 0 nearest or 1 linear | — | Output shape is global |
| Minimum, maximum | — | — | Matching destination |
| Threshold | Level bits in native scalar representation, inclusive flag | — | Byte destination |
| Median, propagating median | Radius, median boundary code, typed fill bits | — | Typed rank scratch |
| Gaussian | ZYX radii, all UINT64_MAX selects defaults | ZYX sigmas, array boundary code, fill | Typed scratch |
| Crop | ZYX offsets | — | Matching destination |
| Affine | Float32 background bits | Three XYZ rows | Float32 destination |
| Convolve, correlate | Kernel ZYX shape | Median boundary code, fill | Borrowed weights |
| Axis convolution | X/Y/Z = 0/1/2 | Median boundary code, fill | Borrowed taps |
| Derivative | X/Y/Z = 0/1/2, order | — | Float32 destination |
| Sobel | — | — | Float32 destination |
| Gradient, Hessian, Laplacian | XY boundary code | Fill | 3, 6 or 1 Float32 destinations |
| Dense analysis | Method, kind (gradient or Hessian), median boundary code | Sigma, fill | Float32/64 scratch and 3 or 6 outputs |
| Gaussian partial | ZYX axis, radius-present flag, median boundary code | Reserved, fill, three sigmas, optional three radii | Typed scratch |
| Tensor, tensor length | Smoothing and integration radii | Sigma and rho | Six destinations and one Float32 loan for execution. The length query takes the local output extents and global Z. |
| Label | Connectivity, 32 or 64 label bits | — | Parents and labels with matching widths |
| Distance | Band radius | — | Float64 field and line |
| Edit | Size limit, zero for removal or a nonzero fill byte | — | UInt32 labels and parents, UInt64 sizes |

See [boundary encodings](operations/boundary.md#bindings-and-numerical-api-revision-5) for the three code tables.

Use ordinary 8/16/32-bit signed or unsigned samples and Float32/64 for
scalar windows. Additional Int64/UInt64 support covers threshold, rank and
Python labels. Boolean Python windows support nearest resize, rank,
threshold, labeling and signed distance. Float32 stencils, tensors and
affine maps, UInt8 edits, mask distance and .NET six-connected byte
labels retain the narrower types specified above. The existing Python
whole-array extensions for mixed dtypes, per-axis modes, propagation
and sampling strides remain separate.
