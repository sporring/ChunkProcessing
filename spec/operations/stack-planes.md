# StackProcessing plane and slab operations

Reference is StackProcessing 0bc45a1e, [requirements §§6–8](https://github.com/sporring/stackProcessing/blob/0bc45a1e578d0364c2e57a564b6ff391f2fb8520/docs/CHUNKPROCESSING_REQUIREMENTS.md), ChunkFunctions.fs and lowlevel.cpp. These additions to the private .NET interface are synchronous. Rust performs the computation. StackProcessing owns the stream, padding policy, metadata, worker count, pooling, retention, smoothing and cancellation between calls. No change to Python or its endpoint resize.

## Plane geometry

```csharp
record struct Shape2(ulong Height, ulong Width);
enum Interpolation { Nearest = 0, Linear = 1 }
void Resample2DInto(Shape2 input, Shape2 output, double sx, double sy,
    Interpolation mode, ReadOnlySpan<T> src, Span<T> dst);
void ResizePairInto(Shape2 input, Shape2 output, double sx, double sy,
    double zFraction, Interpolation mode, ReadOnlySpan<T> lower, ReadOnlySpan<T> upper, Span<T> dst);
void Euler2DInto(Shape2 shape, double cx, double cy, double radians, double dx, double dy,
    bool inverse, Interpolation mode, ReadOnlySpan<T> src, Span<T> dst);
```

Generate concrete Native overloads for the [eight numeric types](../scalar-types.md). The six native reference types exclude UInt32 and Float64. Canonical mask bytes can use nearest. Rust `resampling::resample_2d_into(src, [sx,sy], mode, dst)`, `resize_pair_into([lower,upper], [sx,sy], z_fraction, mode, dst)` and `euler_2d_into(src, Euler2D { center, radians, translation, inverse }, mode, dst)` take contiguous zero-origin YX views.

* Positive finite spacing, finite parameters, fraction in [0,1], positive extents up to Int32.MaxValue and exact length H×W. Use a single borrowed XY plane or two, which may coincide. One disjoint output plane. No pixel allocation or scratch. The host chooses the pair including repeated end planes.
* Sample (x sx, y sy) without endpoint adjustment, including singleton dimensions. For Euler map p to R(angle)(p−center)+center+translation, or R(−angle)(p−center−translation)+center for inverse. Use radians and ordinary XY rotation, mapping output to input. Compute sine and cosine once. Keep operations in native order. The M1 reference uses fused binary64 multiply-add for interpolation and the X term of both rotation coordinates. Reject nonfinite mappings before writes.
* Nearest rounds each coordinate by floor(p+0.5) before testing bounds, selects upper when fraction ≥ 0.5. Linear tests closed [0,W−1] and [0,H−1] before sampling. Both return zero outside. Linear clamps the second index at the last sample, computes a+(b−a)t in binary64 along X then Y then Z and converts once. Saturate integers, nearest even with NaN to zero. Floating results use the destination precision. Require finite samples and representable intermediates for compatibility testing. Exact integers, Float32 absolute plus relative tolerance 1e−6 each. Check both directions, off-center rotations, half ties, repeated sources, anisotropy and edges against the native exports.

## Banded signed distance

```csharp
record struct DistanceScratch(int FieldLength, int LineBytes, int LineAlignment);
DistanceScratch DistanceScratchFor(Shape3 shape, uint maxOutputDepth, uint radius);
void SignedDistanceSlabInto(Shape3 shape, uint radius, ReadOnlySpan<Plane> masks,
    ReadOnlySpan<Plane> outputs, Span<double> field, Span<byte> lineScratch);
```

Rust morphology::distance_scratch_for(shape, max_output_depth, radius) returns checked counts in doubles for the field and line. `signed_distance_slab_into(masks, shape, radius, first_z, field, line, outputs)` takes ordered slices of borrowed byte slices, disjoint mutable Float32 slices and two mutable double slices. Keep DistanceWorkspace for reusable owned Rust windows. Use positive radius r, positive batch B and checked B+2r ≤ Int32.MaxValue. Shape3 is global D,H,W. With d=min(D,B+2r) budget dHW doubles and 3 max(d,H,W) doubles aligned to 8 bytes. The .NET query returns line size in bytes and rejects spans exceeding Int32 limits. An actual call needs only its clipped interval. Oversized scratch is allowed. No clearing by the caller. Use independent scratch per simultaneous call.

Output descriptors specify consecutive global Z starting at z, with exact active HW Float32 samples each. Input descriptors must cover exactly [max(0,z−r),min(D,z+B+r)) in order. Supply actual planes only. Virtual background beyond physical Z ends has the same effect as StackChunk.fs zero planes. No virtual XY frame. Exclude padding descriptors when adapting a padded stream. For raw unpadded C++ calls there is no implicit exterior, so compare using identical physical support.

Use the [signed distance definition](objects.md#signed-distance-band). Nonzero mask is foreground. Reuse one squared-distance field for two Euclidean transforms. Write directly to scattered destinations. Negative inside, positive outside, NaN when no opposite sample or at or beyond r. Round the squared value to Float32 for square root and compare the resulting Float32 distance against the Float32 radius. This aligns the cutoff with the native stage. Compare the exact NaN mask and finite values within 1e−6 absolute plus relative error. Check stride one, multi-output and short tails, absent interior planes, all background/foreground, threshold equality and independent parallel calls. No image-size allocation in execution. Rust can also read descriptors lazily through DistancePlanes and signed_distance_planes_into. The .NET wrapper holds up to 64 combined descriptors and handles on the stack. For larger batches DistanceScratchFor includes 32 bytes per active input and output in LineBytes, using the worst-case count d+min(B,D). This extra caller storage avoids managed and native heap allocation during the call. The private C query reports only the numerical line. The adapter clears its pointer table on success or error.

## Float32 stencils

```csharp
void SobelMagnitudePlaneInto(Shape3 shape, ulong z, ReadOnlySpan<Plane> src, Span<float> dst);
void GradientPlaneInto(Shape3 shape, ulong z, ReadOnlySpan<Plane> smoothed,
    Span<float> dx, Span<float> dy, Span<float> dz);
void HessianPlaneInto(Shape3 shape, ulong z, ReadOnlySpan<Plane> smoothed,
    Span<float> xx, Span<float> xy, Span<float> xz, Span<float> yy, Span<float> yz, Span<float> zz);
void LaplacianPlaneInto(Shape3 shape, ulong z, ReadOnlySpan<Plane> smoothed, Span<float> dst);
```

For C and .NET use exactly the clipped radius-one interval of global Z, full XY Float32 inputs and separate full XY outputs. Zero exterior only at physical edges. Bind derivatives::sobel_into with its existing Z then Y/X and X then Y smoothing order and positive difference. Rust derivatives::{gradient_plane_into,hessian_plane_into,laplacian_plane_into} take `(src, z, dst)`, a [plane window](../windows.md#full-xy-plane-windows) covering the interval, global output Z and caller-owned outputs. The Hessian takes a [named](cpu-extension.md#named-symmetric-matrices) `SymmetricMatrix3<&mut [f32]>` for both boundary variants. Gradient and Laplacian use arrays of 3 and 1 output slices respectively. For finite Float32 inputs and representable intermediates, use fused multiply-add in tap order. Sobel also accumulates squared components in X, Y, Z order by fused multiply-add before taking the square root. Integer intermediates would change derivative meaning. No additional smoothing. In convolution order use first taps [0.5,0,−0.5], second [1,−2,1]. A positive unit ramp gives +1 in the interior. Compute XY as X then Y, XZ as X then Z and YZ as Y then Z with first pass rounded to Float32 before the second. Laplacian is (xx+yy)+zz. Exact component comparison against axis composition on ordinary finite values, Sobel magnitude tolerance 1e−6 absolute plus relative. One native call per operation, bounded local state and no intermediate planes. Resolve each required derivative plane once per application, including when evaluating the edges. Check impulses, polynomial cross terms, asymmetric ramps, singleton dimensions, corners, missing planes, mixed rounding and trace.

## Accumulating dense counts

Native.AccumulateHistogramInto(ReadOnlySpan<T> src, Span<ulong> bins) and Rust reductions::accumulate_histogram_into(samples, bins) increment in sample order with checked addition. Use byte/sbyte (256 bins), ushort/short (65536 bins), index sample minus type minimum. Wider dense tables cost at least 32 GiB per 32-bit accumulator and floats need explicit binning. Empty sources preserve counters. No clearing, partial tables, allocation or parallelism. HistogramInto still overwrites. Overflow is an execution failure (status 4, OverflowException). Discard the partial accumulator. Check seeded counts, concatenation, signed limits, tails, invalid sizes and aliases.

## Validation and delivery

Use the private C header for exact pointer order and element counts. Native-endian contiguous active ranges only. All writable ranges including scratch must be exclusive, aligned, live, disjoint from one another and from all input and descriptor storage. Reject layout, coverage, parameter and workspace errors before writing. Retain owners and release pins even on failure. No runtime capability queries. Compare release builds separately from routine tests with reused buffers, warm-up, whole-output checks and per-worker memory accounting.
