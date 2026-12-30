# Cubic median on borrowed data

StackProcessing `ebe272f4` calls `Native.MedianPlaneInto` in
`src/Chunk/NativeKernels.fs` on clipped independent planes. The earlier
C++ reference at `cfdd1b93` used `median_nth_slab`. The [qim3d median](filters.md#median-and-extrema)
has separate defaults and footprint options.

See [dense scalar coverage](../scalar-types.md) for numeric types and
Boolean majority. Rust, .NET and standalone Python default to zero exterior. Python accepts `boundary="reflect"` and the .NET dense overload accepts `Boundary.Reflect`. Request reflection explicitly for qim3d callers that need it. See the [boundary measurements](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/MEDIAN.md#boundary-default).

## Numerical contract

ChunkProcessing collapses singleton spatial axes. For radius r ≥ 0 take radius zero on each **logical domain** axis of length one and r elsewhere. A singleton list, one-plane owner, or one-plane output region has no effect on the radius. For k axes of length greater than one the neighborhood contains N = (2r+1)^k samples. Return sample N/2 (integer division, zero based) in sorted order. The result on a single voxel preserves its bits. A 1×H×W image gets a 2D filter. Radius zero is identity.

The standalone defaults use numeric zero (+0 for floats) outside active axes. The center of 1…27 in a 3³ image is 14 and corners are zero. `median_with_boundary_into` accepts all six [physical boundary rules](boundary.md) on active axes. Preserve repeated votes. A constant contributes one typed vote per missing sample. Missing neighbors inside the image are coverage errors. This intentionally changes the experimental v1 plane result for singleton dimensions. The historical StackProcessing C++ reference used the whole zero-extended cube.

Integers use their ordinary order. Floats use Rust total_cmp. In increasing order, negative NaNs precede −∞, negative numbers, −0, +0, positive numbers, +∞ and positive NaNs. Retain the selected sample's bits, including the total order of NaN encodings. For thirteen ones, thirteen twos and one positive quiet NaN, expect 2 in every permutation. With a negative quiet NaN expect 1. This default ranks NaNs as samples. Python callers can explicitly request
[NaN propagation](qim3d-buffers.md#exceptional-floats) for floating inputs.
The [Python footprint plan](array-filters.md) has its own support, border
and workspace rules.

Total ordering is a ChunkProcessing definition. Only finite Float32 has a StackProcessing compatibility target, with exact numeric equality and interchangeable zero signs. The C++ comparator establishes no general NaN policy. The client must know its inputs are eligible before selecting that route. No preliminary image scan. Keep the original route for unverified semantics.

## Interfaces

The [plane window](../windows.md#full-xy-plane-windows) can cover multiple output requests. Use its logical dimensions for scratch queries. See the [worked example in three languages](../../docs/API.md#median-filter).

```rust
median::median_plane_into<T: MedianSample>(src: PlaneWindow<T>, z: usize,
    radius: usize, scratch: &mut [T], dst: ViewMut<T, 2>)
    -> Result<(), ImageError>
median::median_into<T: MedianSample>(src: View<T, 3>, radius: usize,
    dst: ViewMut<T, 3>) -> Result<(), ImageError>
median::median_with_workspace_into<T: MedianSample>(src: View<T, 3>, radius: usize,
    work: &mut [T], dst: ViewMut<T, 3>) -> Result<(), ImageError>
median::median_windowed_into<T: MedianSample>(src: Window<T, 3>, radius: usize,
    scratch: &mut [T], dst: ViewMut<T, 3>) -> Result<(), ImageError>
median::median_with_boundary_windowed_into<T: MedianSample>(src: Window<T, 3>, radius: usize,
    boundary: Boundary, scratch: &mut [T], dst: ViewMut<T, 3>) -> Result<(), ImageError>
median::median_output_windowed_into<T: MedianSample, U: MedianOutput<T>>(src: Window<T, 3>,
    radius: usize, boundary: Boundary, scratch: &mut [T], dst: ViewMut<U, 3>)
    -> Result<(), ImageError>
median::median_preferred_scratch_len<T: MedianSample>(shape: Shape<3>, radius: usize)
    -> Result<usize, ImageError>
median::median_scratch_len_for(shape: Shape<3>, radius: usize) -> Result<usize, ImageError>
median::median_scratch_len(radius: usize) -> Result<usize, ImageError>
```

The whole-image calls use the preferred scratch length. A single vote uses
local storage. For repeated calls, provide a buffer of at least the minimum
length to `median_with_workspace_into`, `median_with_boundary_with_workspace_into`
or `median_output_with_workspace_into`. The latter two accept the boundary
rule immediately after the radius.

For `median_plane_into` supply a complete contiguous zero-origin YX
destination matching the plane dimensions. The windowed functions
accept globally positioned three-dimensional destination views.

`median_output_into` ranks in the input type and converts only the selected
sample. In addition to same-type output, Rust supports `f32` or `f64`
destinations for signed and unsigned 8-, 16- and 32-bit integer inputs.
The dense Python `median_into` and .NET `MedianInto` use same-type output.

`MedianSample` provides in-place median selection for primitive integer and floating types. The general path uses standard-library selection on the active scratch prefix. Reject checked size overflow, insufficient scratch or incomplete coverage before changing either writable buffer. Rust takes dense, singleton, any-axis slab or grid inputs, pitched rows, arbitrary covered output boxes and one output owner per call. Required support is the output expanded by r on each side in ZYX, intersected with the global domain.

```csharp
public readonly record struct Shape3(ulong Depth, ulong Height, ulong Width);
(ulong First, int Count, int ScratchLength) Native.MedianRequirements(ulong depth, ulong z, uint radius)
(ulong First, int Count, int ScratchLength) Native.MedianRequirementsFor(Shape3 shape, ulong z, uint radius)
int Native.MedianPreferredScratchLength<T>(Shape3 shape, uint radius) where T : unmanaged
void Native.MedianPlaneInto(Shape3 shape, ulong z, ReadOnlySpan<Plane> src, uint radius,
    Span<T> dst, Span<T> scratch)
void Native.MedianInto(Shape3 shape, ReadOnlySpan<T> src, uint radius, Span<T> dst,
    Span<T> scratch, Boundary boundary = Boundary.Zero)
```

```python
median_preferred_scratch_len(shape, dtype, radius)
median_into(src, radius, out, *, boundary="zero", scratch=None, policy="total")
```

The managed plane overloads accept byte, ushort, int, float, long and ulong.
The [dense overloads](../scalar-types.md) also accept sbyte, short, uint
and double. The [Python interface](../python.md) takes a complete volume
and returns the supplied destination. A Boolean median is majority voting.

The [private v1 C ABI](../../crates/chunkprocessing-ffi/include/chunkprocessing.h) uses cp_v1_median_requirements(depth,z,radius,triple) and cp_v1_median_{u8,u16,i32,f32,i64,u64}(depth,height,width,z,planes,count,radius,dst,len,scratch,scratch_len). The triple contains three UInt64 values in the managed return order. Radius is UInt32. Counts are UInt64 elements. Use [existing statuses and pinning rules](../bindings.md).

C and .NET accept feasible UInt32 radii. For more than 64 active Z planes supply [descriptor workspace](../numerics.md) as the last managed argument. Require positive extents, z < depth and exactly the ascending interval [max(0,z−r), min(depth,z+r+1)). Each descriptor has a global Z and exactly height × width active samples. X is fastest. Inputs can be independent oversized rentals. Emit one full XY plane into the supplied exact-length span. Validate checked lengths, alignment, coverage, aliases and limits before writes. The two writable spans must be disjoint from each other, all inputs and the descriptor table. Repeated read-only addresses are valid. Release all pins after success or failure.

## Workspace and checks

Use `median_scratch_len_for` and `MedianRequirementsFor` (C `cp_v1_median_requirements_for(depth,height,width,z,radius,triple)`) for the minimum length. The radius-only Rust and depth-only managed queries still return the conservative cube size. Validate the radius before computing effective support.

One reusable scratch span of at least N elements per worker. With minimum storage only the first N may change. The optional workspace contract below governs larger active spans. Leave output padding, scratch tails and unused rental capacity intact. No heap allocation in the kernel, halo image, full-volume conversion, retained pointers or internal parallelism. Resolve neighboring row spans once per output row when contiguous and within a fixed stack table. Preserve a bounded general path for wider supports and fragmented rows.

Check against a full-sort oracle on asymmetric volumes, repeated and extreme values, signed zero, infinities, distinct NaNs, physical borders, oversized support and faces, edges and corners across partitions. Vary output groups independently. Check invalid calls, pin cleanup, disjoint concurrent workers and allocations. Independently compare the four historical types to the original C++ exports on finite samples. Time one worker with identical clipped input windows, one output per call, pinning and rotation of the live planes. Report first call, warm medians, scratch and retained capacity separately from correctness tests.

## Boundary and interior checks

A run may use direct X indexing only when every required sample is
available from the borrowed rows. At physical Y or Z edges, map each
offset according to the selected rule. Repeated mappings still contribute
separate votes. Zero and Constant supply positive zero. A missing row
contributes a whole row of zeros even when the rolling histogram skips
updates for that row. A singleton physical axis contributes only its
center. Neither a partial destination nor a slab seam is a physical edge.

Check the transition from mapped to direct access in both directions,
including a support wider than a row, discontinuous X storage and a partial
output starting inside the volume. Compare against full sorting for each
rule, including Float32 NaN payloads, signed zero, repeated values and
integer extrema. Require identical output bits with minimum and preferred
scratch, no new scratch or heap allocations and unchanged input and guards.
Measure positions near a physical face separately from central output
planes. Keep only changes that improve representative timings.

## Float32 sliding selection

For three nonsingleton axes, sides 3, 5 and 7 and directly borrowed
complete XY planes, use the same Rust, C, Python total-order and .NET
entry points and the same N-element Float32 scratch prefix. This includes
reflected and zero borders. Keep general selection for other radii, partial
XY output, fragmented support and singleton dimensions. Explicit NaN
propagation retains its own policy.

Keep K faces of K² ordered unsigned keys in a fixed stack ring, N = K³
(108, 500 or 1,372 bytes plus K² borrowed row slices and scalar state).
Invert all bits of a negative encoding and flip only the sign bit of a
nonnegative encoding. This bijection gives exactly the Float32 total order,
including NaN payloads. Replace just the departing face on each X step.
Start each row independently. Never persist state across calls.

The previous median, two nearby keys and the center predict pivots only.
Count strict smaller and greater votes across **all** N for each pivot.
Return a pivot only if neither side exceeds floor(N/2). Otherwise exclude
the pivot and the side proven too small or too large in value. Keep the
tightest interval, subtract the number below it from the desired rank and
select exactly within the interval in caller scratch. Never interpolate,
assume monotonic data or take a median of medians. A poor predictor may
increase work but cannot change the selected bits.

See the [stage timings and measured alternatives](../../benchmarks/median/FLOAT.md).

## Preferred integer workspace

For a full packed XY output and individually contiguous XY inputs, the
following specializations share the existing entry points. They include
dense volumes, independently borrowed Z slabs and one-plane calls. Z is
global. Each output plane uses at most seven borrowed plane references.
No rolling state crosses output planes. Zero and half-sample reflection contribute
the same votes as selection. Integer-to-float outputs convert once after
ranking. Singleton axes, other integer types, fragmented rows, partial XY
outputs and other radii retain the general path.

| Type and side | Algorithm | Minimum elements | Preferred elements | Preferred bytes |
|---|---|---:|---:|---:|
| UInt8 or UInt16, 3³ | Lane-wise selection network | 27 | 27 | 27 or 54 |
| UInt8, 5³ | 60 outputs + 4 halo columns | 125 | 16,384 | 16,384 |
| UInt8, 7³ | 58 outputs + 6 halo columns | 343 | 16,384 | 16,384 |
| UInt16, 5³ | Two-level histogram, two fine counters per word | 125 | 32,768 | 65,536 |
| UInt16, 7³ | Two-level histogram, word counters | 343 | 65,536 | 131,072 |

Keep the 27-element admission check even though the network uses stack
wires. UInt8 column counts never exceed 49 and the rolling total uses
16-bit counts. The UInt16 hierarchy uses 256 coarse and 65,536 fine
counts. A 5³ cube contains only 125 votes, so byte updates cannot carry
or borrow between packed counters. At 7³ even 343 equal votes must fit.
Keep the UInt8 total or UInt16 coarse table on the stack (at most 512 bytes)
to avoid crossing common power-of-two pool buckets.
All counters start from known state per plane. No image-sized workspace.

- Rust `median::median_preferred_scratch_len::<T>(shape, radius)` returns
  a checked element count. Fall back to the minimum on unspecialized shapes.
- .NET `Native.MedianPreferredScratchLength<T>(Shape3 shape, uint radius)`
  returns an Int32 count. Use `MedianRequirementsFor` as before for the
  clipped interval, minimum and independent descriptor planning.
- Python `median_preferred_scratch_len(shape, dtype, radius)` takes a ZYX
  shape and returns the length for a flat array in the source dtype.
  Omitting scratch from `median_into` still allocates only the minimum.
- Private `cp_v1_median_preferred_scratch_len(d,h,w,radius,kind,out)`
  returns one UInt64 count. Kind 0 requests general scratch, 1 UInt8 and
  2 UInt16. Reject invalid kind, shape and overflow before touching out.

**Active length matters.** Passing at least the preferred length opts in.
Only the preferred prefix may then change. This revises the previous
oversized-scratch guarantee. To preserve everything after N, pass only
the N-element prefix of a pool rental. Between minimum and preferred,
only N may change. Below minimum, fail before mutation. Check aliases
over the entire submitted span. Results must be bit-identical regardless
of scratch length, dirty contents, partition or output order.

Example for an existing UInt16 plane call at radius 2.

```csharp
int count = Native.MedianPreferredScratchLength<ushort>(shape, 2);
Native.MedianPlaneInto(shape, z, planes, 2, dst, rental.AsSpan(0, count));
```

Check complete results against full sorting and both border conventions.
Include narrow domains, odd widths, extreme bins, strip seams, repeated
maxima, dirty and short scratch, guards, no kernel allocations and arbitrary
Z order. See [production measurements](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/median/PRODUCTION.md)
and the [pre-change trials](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/median/README.md).
