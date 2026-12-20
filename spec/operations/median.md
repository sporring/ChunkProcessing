# Cubic median on borrowed data

StackProcessing cfdd1b93 exposes medianUInt8, medianUInt16, medianInt32 and medianFloat32 in StackProcessing.fs. StackMedian.fs supplies neighboring planes and calls lowlevel.cpp median_nth_slab. Its public result is one typed image with zero exterior. The [qim3d median](filters.md#median-and-extrema) at ace1b37 delegates to SciPy or Dask with different borders and footprint options. Keep that adapter unchanged.

The [dense overloads](../scalar-types.md) cover the eight numeric types and Boolean majority. The .NET plane calls below retain the four StackProcessing types. Rust, .NET and standalone Python default to zero exterior. Python accepts `mode="reflect"` and the .NET dense overload accepts an explicit reflect flag. The private qim3d adapter keeps reflection when its caller omits the mode. See the [boundary measurements](../../benchmarks/MEDIAN.md#boundary-default).

## Numerical contract

ChunkProcessing collapses singleton spatial axes. For radius r ≥ 0 take radius zero on each **logical domain** axis of length one and r elsewhere. A singleton list, one-plane owner, or one-plane output region has no effect on the radius. For k axes of length greater than one the neighborhood contains N = (2r+1)^k samples. Return sample N/2 (integer division, zero based) in sorted order. The result on a single voxel preserves its bits. A 1×H×W image gets a 2D filter. Radius zero is identity.

The standalone defaults use numeric zero (+0 for floats) outside active axes. The center of 1…27 in a 3³ image is 14 and corners are zero. `median_with_boundary_into` also supports half-sample reflection on active axes. Preserve repeated votes. Neither policy invents NaNs or omits genuine samples. Missing neighbors inside the image are coverage errors. This intentionally changes the experimental v1 plane result for singleton dimensions. The historical StackProcessing C++ reference continues to use the whole zero-extended cube. Check consumer dispatch separately.

Integers use their ordinary order. Floats use Rust total_cmp. In increasing order, negative NaNs precede −∞, negative numbers, −0, +0, positive numbers, +∞ and positive NaNs. Retain the selected sample's bits, including the total order of NaN encodings. For thirteen ones, thirteen twos and one positive quiet NaN, expect 2 in every permutation. With a negative quiet NaN expect 1. A median neither skips nor automatically propagates a NaN.

Total ordering is a ChunkProcessing definition. Only finite Float32 has a StackProcessing compatibility target, with exact numeric equality and interchangeable zero signs. The C++ comparator establishes no general NaN policy. The client must know its inputs are eligible before selecting that route. No preliminary image scan. Keep the original route for unverified semantics.

## Interfaces

```rust
filters::median_plane_into<T: MedianSample>(shape: Shape<3>, z: u64,
    planes: &[impl AsRef<[T]>], radius: usize, dst: &mut [T], scratch: &mut [T])
    -> Result<(), ImageError>
filters::median_into<T: MedianSample>(src: Window<T, 3>, radius: usize,
    dst: ImageViewMut<T, 3>, scratch: &mut [T]) -> Result<(), ImageError>
filters::median_with_boundary_into<T: MedianSample>(src: Window<T, 3>, radius: usize,
    boundary: Boundary, dst: ImageViewMut<T, 3>, scratch: &mut [T]) -> Result<(), ImageError>
filters::median_scratch_len_for(shape: Shape<3>, radius: usize) -> Result<usize, ImageError>
filters::median_scratch_len(radius: usize) -> Result<usize, ImageError>
```

MedianSample provides in-place median selection for primitive integer and floating types. Use standard-library selection on the active scratch prefix. Reject checked size overflow, insufficient scratch or incomplete coverage before changing either writable buffer. Rust takes dense, singleton, any-axis slab or grid inputs, pitched rows, arbitrary covered output boxes and one output owner per call. Required support is the output expanded by r on each side in ZYX, intersected with the global domain.

```csharp
public readonly record struct Shape3(ulong Depth, ulong Height, ulong Width);
(ulong First, int Count, int ScratchLength) Native.MedianRequirements(ulong depth, ulong z, uint radius)
(ulong First, int Count, int ScratchLength) Native.MedianRequirementsFor(Shape3 shape, ulong z, uint radius)
void Native.MedianPlaneInto(Shape3 shape, ulong z, ReadOnlySpan<Plane> src, uint radius,
    Span<T> dst, Span<T> scratch)
```

Provide concrete byte, ushort, int and float overloads. The [private v1 C ABI](../../crates/chunkprocessing-ffi/include/chunkprocessing.h) uses cp_v1_median_requirements(depth,z,radius,triple) and cp_v1_median_{u8,u16,i32,f32}(depth,height,width,z,planes,count,radius,dst,len,scratch,scratch_len). The triple contains three UInt64 values in the managed return order. Radius is UInt32. Counts are UInt64 elements. Use [existing statuses and pinning rules](../bindings.md).

C and .NET accept feasible UInt32 radii. For more than 64 active Z planes supply [descriptor workspace](../numerics.md) as the last managed argument. Require positive extents, z < depth and exactly the ascending interval [max(0,z−r), min(depth,z+r+1)). Each descriptor has a global Z and exactly height × width active samples. X is fastest. Inputs can be independent oversized rentals. Emit one full XY plane into the supplied exact-length span. Validate checked lengths, alignment, coverage, aliases and limits before writes. The two writable spans must be disjoint from each other, all inputs and the descriptor table. Repeated read-only addresses are valid. Release all pins after success or failure.

## Workspace and checks

Use `median_scratch_len_for` and `MedianRequirementsFor` (C `cp_v1_median_requirements_for(depth,height,width,z,radius,triple)`) for the exact length. The radius-only Rust and depth-only managed queries still return the conservative cube size. Validate the radius before computing effective support.

One reusable scratch span of at least N elements per worker. Only the first N may change. Leave output padding, scratch tails and unused rental capacity intact. No heap allocation in the kernel, halo image, full-volume conversion, retained pointers or internal parallelism. Resolve neighboring row spans once per output row when contiguous and within a fixed stack table. Preserve a bounded general path for wider supports and fragmented rows.

Check against a full-sort oracle on asymmetric volumes, repeated and extreme values, signed zero, infinities, distinct NaNs, physical borders, oversized support and faces, edges and corners across partitions. Vary output groups independently. Check invalid calls, pin cleanup, disjoint concurrent workers and allocations. Independently compare all four supported types to the original C++ exports on finite samples. Time one worker with identical clipped input windows, one output per call, pinning and rotation of the live planes. Report first call, warm medians, scratch and retained capacity separately from correctness tests.
