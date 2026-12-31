# 3D convolution

## Orientation

For kernel index k, let d = k − floor(kernel shape / 2) in ZYX coordinates.
For each output position p, sum the following products over the kernel.

| Operation | Product |
|---|---|
| Convolution | weight[k] × sample[p − d] |
| Cross-correlation | weight[k] × sample[p + d] |

Both visit input neighbors in ascending ZYX order with X fastest. Convolution
therefore reads coefficients in reverse along every axis. Reverse indices
only, without copying coefficients or changing the order of the input planes.
This applies to fixed, axis, XY, separable, prepared and windowed calls in
all three interfaces. Reversing the supplied coefficients on every axis
turns one operation into the other, including the floating-point summation order.

The original StackProcessing convention was correlation. To preserve a
sampling-order stencil, use correlation or reverse the kernel once when
preparing it for convolution. The [partial derivative stencils](filters.md#derivatives) use
convolution order and give a positive first derivative on an increasing ramp. Symmetric smoothers are unchanged.

## Float32 fixed plane dispatch

For a full contiguous XY plane and X kernel width 3 or 5 fitting the row,
the generic x86-64 build may select AVX + FMA once per output plane.
The same rule applies to dense YX, ZYX and independently borrowed planes
that reach the Float32 plane loop. Preserve ascending input order, one
Float32 fused rounding per tap, clipped support and zero caller workspace.
Keep the portable loop for unavailable features and other widths.

## Prepared fixed and separable kernels

`Kernel::new(kernel)?` borrows a finite odd ZYX kernel view.
`Kernel::separable(kernels)` borrows three one-dimensional kernels in
**execution order X, Y, Z**. Pass `[kx, ky, kz]`, where each slice has an
odd number of finite coefficients. The lengths may differ.
For one direction use `Kernel::axis(axis, taps)?`. Choose a [boundary](boundary.md)
with `.boundary(rule)` or `.boundaries([z, y, x])`. The default is constant zero.
All prepared kernels offer `convolve(src, dst)` and `correlate(src, dst)`
for a complete image. The corresponding `_with_workspace` and `_windowed`
methods use the same domain and workspace conventions. After validating the
views, allocate exactly `required_workspace(src.shape())?` sample elements
when nonzero, releasing them on return. For caller storage use
`convolve_with_workspace(src, work, dst)` or `convolve_windowed(src, work, dst)`.
Preparation and both explicit forms allocate nothing. All three forms
borrow the destination and produce identical samples. The fixed form
uses zero scratch and the existing full-kernel operation. The separable
form takes full XY output slabs and needs the clipped Z radius on each
side, or the full Z axis when periodic support wraps. It uses one XY temporary and min(depth, kz.len()) rolling XY planes.
Use checked size arithmetic and reject insufficient coverage or scratch
before mutation. Passes extend each input independently, follow the single-axis fused ordering
and store in the image type after **each** pass, even for one-tap kernels.
This can differ from one outer-product convolution with a single store.
Test asymmetric kernels, wide supports, seams, integer ties, invalid kernels
and guard storage against independent sums and sequential axis calls.

## Rust calls

The crate exports `ConvolutionSample` with an associated `Weight` type.
All calls take samples and a disjoint destination of the same type.
The free functions below use zero exterior and run synchronously without
allocating, copying a halo or converting an image. The sample type selects arithmetic at compile time.

```text
convolve_into<T: ConvolutionSample>(src: View<T, 3>, kernel: View<T::Weight, 3>,
    dst: ViewMut<T, 3>) -> Result<(), ImageError>
convolve_windowed_into<T: ConvolutionSample>(src: Window<T, 3>, kernel: View<T::Weight, 3>,
    dst: ViewMut<T, 3>) -> Result<(), ImageError>
convolve_plane_into<T: ConvolutionSample>(src: PlaneWindow<T>, z: usize,
    kernel: View<T::Weight, 3>, dst: &mut [T]) -> Result<(), ImageError>
convolve_axis_plane_into<T: ConvolutionSample>(src: PlaneWindow<T>, z: usize,
    axis: Axis,
    taps: &[T::Weight], dst: &mut [T]) -> Result<(), ImageError>
```

| T | Weight | Fused accumulator |
|---|---|---|
| u8, i8, u16, i16, f32 | f32 | f32 |
| u32, i32 | f32 | f64 |
| f64 | f64 | f64 |

Rust `correlate_into` and `correlate_windowed_into` have the corresponding
convolution signatures and use the same type table. Python and .NET
correlation also use this table. At 5 × 0.1f32 a UInt8 result now rounds to
0 in both operations. The older binding correlation profile produced 1.

Use `correlate_wide_into` for explicitly requested Float64 arithmetic
regardless of sample type. For example, 5u8 multiplied by 0.1f32
rounds to 0 with Float32 accumulation and 1 with Float64 accumulation.
See [scalar types](../scalar-types.md) for the binding contract.
The existing Rust plane names forward to the generic plane implementation.
The existing C and .NET Int32 fixed and axis calls adopt widened accumulation.
The additional UInt32 and Float64 plane types are Rust-only.

```rust
use chunkprocessing::{Shape, convolve_into, View, ViewMut};
let shape = Shape::new([1, 1, 3]).unwrap();
let src = View::new(&[10u16, 20, 30], shape).unwrap();
let kernel = View::new(&[1f32, 2., 3.], shape).unwrap();
let mut dst = [0u16; 3];
convolve_into(src, kernel, ViewMut::new(&mut dst, shape).unwrap()).unwrap();
assert_eq!(dst, [40, 100, 120]); // true
```

## Client behavior

[StackProcessing.convolve](https://github.com/sporring/stackProcessing/blob/291d7e53f7540de3c8618dc178d4aeae9e080af4/src/StackProcessing/StackProcessing.fs#L761) takes a fixed Float32 kernel indexed by X, Y, Z and consumes a stream of equally sized XY planes. The result preserves dimensions, order and sample type. [Kernel validation](https://github.com/sporring/stackProcessing/blob/291d7e53f7540de3c8618dc178d4aeae9e080af4/src/StackProcessing.Core/StackConvolve.fs#L53) requires positive odd sizes on all three axes. Singleton axes are valid. An even extent raises an argument error during stage construction. qim3d 1.7.0 has no corresponding general 3D kernel entry point in its public filters. Its [Gaussian](gaussian-3d.md) is a separate operation.

## Numerical contract

Outside the physical volume the sample is zero. Omit exterior taps without
renormalizing. The historical [StackProcessing loop](https://github.com/sporring/stackProcessing/blob/291d7e53f7540de3c8618dc178d4aeae9e080af4/lowlevel/lowlevel.cpp#L806)
is a comparison for correlation.

Use fused multiply-add in the precision above. Convert samples and weights directly to the accumulator type. Keep floating results in their original precision. For integer results, round once per output to nearest with ties to even and saturate to the sample range. See the [complete contraction and conversion rules](../numerics.md). Require exact integer results. Require exact agreement with a scalar fused reference, including cancellation cases. For floating outputs, nonfinite data and overflow of the floating accumulator remain outside the subset.

**Axis check.** Two singleton kernel dimensions define a one-dimensional fixed pass. The dedicated [axis pass](axis-pass.md) shares the same arithmetic for every type. For [10,20,30] and weights [1,2,3], convolution gives [40,100,120] and correlation gives [80,140,80]. Check X, Y and Z individually before using these passes in Gaussian smoothing.

## Region and memory contract

For both `convolve_plane_into` and `convolve_into`, vectorization may group adjacent output pixels and reuse partial sums across X taps. Keep the per-pixel ZYX sample order with a single rounding per multiply-add. Require byte-identical results across dense planes, partitions and clipped row spans. Cover asymmetric weights, odd widths, short tails, kernels wider than the row and non-cubic kernels.

For one output box, expand each side by r and clip to the global domain. Read actual neighbors across every internal seam. Use dense native-endian X-contiguous input or an ordered window of individually borrowed XY planes. Write only the valid box, directly into disjoint caller storage. Reject bad dimensions, overflow, overlap, inconsistent planes and missing interior coverage before mutation.

For B consecutive full output planes, borrow at most B + 2rZ input planes and write B outputs. Retain the immutable weights once. Target one pass, constant accumulator space per worker, no pixel scratch and reusable plane descriptors. Do not concatenate adjacent allocations or allocate physical padding. The host budgets live owners and reuses overlaps as the window advances.

For [grid execution](../../DESIGN.md#multidimensional-chunk-neighborhoods), cover the expanded box with borrowed cells on all three axes. Use the asymmetric fixture split into single-voxel cells to check diagonal taps and axis orientation. Preserve accumulation order across cell boundaries.

## Plane validation

`convolve_plane_into` takes a [plane window](../windows.md#full-xy-plane-windows), global output Z, a contiguous origin-zero kernel view and a caller destination. The kernel view specifies the active weights and excludes any trailing buffer capacity. The window must cover the clipped Z range for this plane. A full dense slab can lend plane slices. Reject incorrect sizes, missing planes, invalid kernel dimensions and nonfinite weights before touching the destination. The caller supplies finite input and non-overflowing sums. The kernel neither allocates nor performs I/O.

The [Rust tests](../../crates/chunkprocessing/tests/convolution.rs) exercise ordering, guards, singleton and invalid windows. The [benchmark](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/CONVOLUTION.md) measures borrowed and staged windows in memory and through a [sequential reader and writer](raw-stream.md). The [asymmetric kernel sweep](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/SWEEP.md) checks the general Float32 tolerance with signed fractional inputs, non-cubic volumes and kernels up to 11³.

Blocked loops use at most 512 bytes of partial sums (128 Float32 or 64 Float64)
plus scalar state. The Float32 window shortcut may also borrow up to 11
plane descriptors. Larger odd kernels use general traversal. Check every
type against an independent asymmetric stencil, including seams, a short
last block, pitched storage, ties, high bits and invalid inputs. A one-tap
identity preserves all integer samples. Require identical results over
dense, slab, grid and corresponding plane calls.

## Evidence

The [cases](../../tests/fixtures/convolution-3d.json) store the original correlation under `expected` and the corrected convolution under `convolution`. They cover direction, halfway rounding, both saturation limits and an asymmetric 3 × 3 × 3 kernel on a 3 × 2 × 4 volume. The [F# checker](../../reference/stackprocessing/filters.fsx) runs with one and two workers, including the final single-plane tail. The [Python checker](../../reference/qim3d/filters.py) independently evaluates these small cases with SciPy correlation and explicit conversion. The [binding checks](../../bindings/README.md) cover ownership. The [allocation test](../../crates/chunkprocessing/tests/window_allocations.rs) counts heap allocations during application.

## UInt16 fixed plane

Target the [StackProcessing integration request](https://github.com/sporring/stackProcessing/blob/597b5a66010c9bdd5abf0784d4d67d7f027ea151/docs/CHUNKPROCESSING_REQUIREMENTS.md). Use `convolve_plane_into` with `PlaneWindow<u16>`, Float32 weights and a UInt16 destination.

Use the same zero exterior, ZYX order, exact active lengths and required support as the Float32 plane call. Require positive odd kernel extents and finite weights. Validate shape, products, kernel and window before writing. In .NET use caller descriptor workspace for more than 64 borrowed planes. Each 1D pass uses two singleton extents and produces typed samples before the next pass.

The observed Apple arm64 release of `sp_convolve_uint16_slices` contracts each multiply-add. For samples [1,7,10] and weights [−0.5, Float32(1/7), 0] the middle output is 1 in the historical correlation. Supply [0, Float32(1/7), −0.5] to obtain the same result with convolution. Rounding the product first would give 0. Use Float32 fused multiply-add in tap order, then round ties to even once and saturate to UInt16. Map nonpositive and NaN sums to zero and positive overflow to 65535. Nonfinite weights are rejected even though the low-level reference accepts them. Verify the contraction case on each target before enabling client dispatch. Record differences against other C++ builds without changing integer arithmetic by platform.

One synchronous call borrows independent immutable XY inputs and fills one disjoint XY destination. At most 128 Float32 partial sums on the stack per worker. No heap, converted plane, halo assembly or destination copy. Require exact fixtures and comparison against native C++ for signed fractional, singleton-axis, non-cubic and 3³ through 11³ kernels.

## StackProcessing axis compatibility limit

Sixth differences use [1,−6,15,−20,15,−6,1]. For the historical Y and Z samples from the [axis probe](../../reference/README.md#float32-axis-probe), verify the separately rounded legacy result and require the fused result in the current fixed, axis and derivative calls. These cases exceed the old 10⁻⁶ + 10⁻⁶ × |reference| compatibility tolerance. The difference is intentional. Check X, truncated support, singleton dimensions, seams and full chains on each target.

### Acceptance for additional x86 FMA dispatch

Select hardware outside the sample loop only with AVX and FMA available.
The Float32 Y/Z plane passes and UInt16, Int32 and Float64 fixed kernels
must match the portable traversal bit for bit for non-NaN outputs.
Preserve NaN classification. Visit physical samples in increasing ZYX
order with reversed convolution taps, skipping clipped support. Keep the
existing accumulator widths, fused steps, nearest-even saturated integer
stores, bounded block storage and validation before writing. A split
inside a block must give the same result as contiguous input. This adds
no dispatch to short X or to the existing Float32 fixed kernel.
