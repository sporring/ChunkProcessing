# 3D convolution

**Status** — Reference tested. The [Rust prototype](../../crates/chunkprocessing/src/convolution.rs) implements Float32 planes and [borrowed windows](../windows.md). The [UInt16 plane kernel](#uint16-fixed-plane) is available in Rust and .NET. The [dense correlation profiles](../scalar-types.md) cover eight numeric types through Python and .NET. The UInt16 dense profile accumulates in binary64, while the plane profile uses fused Float32.

## Client behavior

[StackProcessing.convolve](https://github.com/sporring/stackProcessing/blob/291d7e53f7540de3c8618dc178d4aeae9e080af4/src/StackProcessing/StackProcessing.fs#L761) takes a fixed Float32 kernel indexed by X, Y, Z and consumes a stream of equally sized XY planes. The result preserves dimensions, order and sample type. [Kernel validation](https://github.com/sporring/stackProcessing/blob/291d7e53f7540de3c8618dc178d4aeae9e080af4/src/StackProcessing.Core/StackConvolve.fs#L53) requires positive odd sizes on all three axes. Singleton axes are valid. An even extent raises an argument error during stage construction. qim3d 1.7.0 has no corresponding general 3D kernel entry point in its public filters. Its [Gaussian](gaussian-3d.md) is a separate operation.

## Numerical contract

Preserve the StackProcessing name and orientation. The [native loop](https://github.com/sporring/stackProcessing/blob/291d7e53f7540de3c8618dc178d4aeae9e080af4/lowlevel/lowlevel.cpp#L806) computes **cross-correlation**. For an output coordinate p and radius vector r = floor(kernel shape / 2), compute

```text
out[p] = convert(sum over k of weight[k] × sample[p + k − r])
```

Outside the physical volume the sample is zero. Keep the weights in their supplied order, with no border renormalization. Traverse Z outermost, then Y, then X. Fixtures store both image and kernel in ZYX order with X fastest. The F# checker maps these indices to kernel[x,y,z] explicitly.

Accumulate in Float32. Keep Float32 results. For UInt16, saturate to [0,65535] and round to nearest with ties to even in the normal rounding environment, once per output. Require exact integer results. All current Float32 examples use exactly representable sums and must match exactly. For future general Float32 cases use absolute error ≤ 10⁻⁶ + 10⁻⁶ × |reference|, reviewing cancellation and fused operations before extending coverage. For the Float32 output path, nonfinite data and overflow of the floating accumulator remain outside the subset.

**Axis check.** The same rule with two singleton kernel dimensions defines a one-dimensional pass. For [10,20,30] and weights [1,2,3], the first sum is 0 + 20 + 60 = 80 and the last is 20 + 60 + 0 = 80. Check X, Y and Z individually before using these passes in Gaussian smoothing.

## Region and memory contract

For both `convolve_f32_plane_into` and `convolve_into`, vectorization may group adjacent output pixels and reuse partial sums across X taps. Keep the existing per-pixel ZYX addition order and separate Float32 multiply and add rounding. Require byte-identical results to the original Rust loop for this optimization. Cover asymmetric weights, odd widths, short tails, kernels wider than the row and non-cubic kernels.

For one output box, expand each side by r and clip to the global domain. Read actual neighbors across every internal seam. Use dense native-endian X-contiguous input or an ordered window of individually borrowed XY planes. Write only the valid box, directly into disjoint caller storage. Reject bad dimensions, overflow, overlap, inconsistent planes and missing interior coverage before mutation.

For B consecutive full output planes, borrow at most B + 2rZ input planes and write B outputs. Retain the immutable weights once. Target one pass, constant accumulator space per worker, no pixel scratch and reusable plane descriptors. Do not concatenate adjacent allocations or allocate physical padding. The host budgets live owners and reuses overlaps as the window advances.

For later [grid execution](../../DESIGN.md#multidimensional-chunk-neighborhoods), cover the expanded box with borrowed cells on all three axes. Use the asymmetric fixture split into single-voxel cells to check diagonal taps and axis orientation. Preserve accumulation order across cell boundaries.

## Rust prototype

`convolve_f32_plane_into` takes global shape, output Z, a borrowed slice of independent planes, kernel shape, flat weights and a caller destination. The input is exactly the clipped Z range for this plane. A full dense slab can lend plane slices. Reject incorrect sizes, missing planes, invalid kernel dimensions and nonfinite weights before touching the destination. The caller supplies finite input and non-overflowing sums. The kernel neither allocates nor performs I/O.

The [Rust tests](../../crates/chunkprocessing/tests/convolution.rs) exercise ordering, guards, singleton and invalid windows. The [benchmark](../../benchmarks/CONVOLUTION.md) measures borrowed and staged windows in memory and through a [sequential reader and writer](raw-stream.md). The [asymmetric kernel sweep](../../benchmarks/SWEEP.md) checks the general Float32 tolerance with signed fractional inputs, non-cubic volumes and kernels up to 11³.

## Evidence

The [cases](../../tests/fixtures/convolution-3d.json) cover direction, halfway rounding, both saturation limits and an asymmetric 3 × 3 × 3 kernel on a 3 × 2 × 4 volume. The [F# checker](../../reference/stackprocessing/filters.fsx) runs with one and two workers, including the final single-plane tail. The [Python checker](../../reference/qim3d/filters.py) independently evaluates these small cases with SciPy correlation and explicit conversion. The [binding checks](../../bindings/README.md) cover ownership. The [allocation test](../../crates/chunkprocessing/tests/window_allocations.rs) counts heap allocations during application.

## UInt16 fixed plane

Target the [StackProcessing integration request](https://github.com/sporring/stackProcessing/blob/597b5a66010c9bdd5abf0784d4d67d7f027ea151/docs/CHUNKPROCESSING_REQUIREMENTS.md). The Rust interface is

```rust
pub fn convolve_u16_plane_into(
    shape: [usize; 3], z: usize, planes: &[&[u16]],
    kernel_shape: [usize; 3], weights: &[f32], dst: &mut [u16],
) -> Result<(), ConvolutionError>
```

Use the same zero exterior, ZYX order, exact active lengths and clipped plane count as the Float32 plane call. Require positive odd kernel extents and finite weights. Validate shape, products, kernel and window before writing. The binding caps kernel depth at 11. Each 1D pass uses two singleton extents and produces typed samples before the next pass.

The observed Apple arm64 release of `sp_convolve_uint16_slices` contracts each multiply-add. For samples [1,7,10] and weights [−0.5, Float32(1/7), 0] the middle output is 1. Rounding the product first would give 0. Use Float32 fused multiply-add in tap order, then round ties to even once and saturate to UInt16. Map nonpositive and NaN sums to zero and positive overflow to 65535. Nonfinite weights are rejected even though the low-level reference accepts them. Preserve the existing Float32 output path. Verify the contraction case on each target before enabling client dispatch. A different C++ build may require a separate arithmetic profile.

One synchronous call borrows independent immutable XY inputs and fills one disjoint XY destination. At most 128 Float32 partial sums on the stack per worker. No heap, converted plane, halo assembly or destination copy. Require exact fixtures and comparison against native C++ for signed fractional, singleton-axis, non-cubic and 3³ through 11³ kernels.

## StackProcessing axis compatibility limit

Keep the v1 Float32 fixed-plane contract unchanged. A singleton-axis kernel with mathematically identical weights can disagree with an optimized native axis pass. In particular, sixth differences use [1,−6,15,−20,15,−6,1]. Check separate rounding and fused multiply-add independently for the recorded Y and Z samples from the [axis probe](../../reference/README.md#float32-axis-probe). Require the original 10⁻⁶ + 10⁻⁶ × |reference| tolerance for any proposed replacement. Keep failing configurations on the host. The separate [axis profile](axis-pass.md) needs verification of X, truncated support and intermediate passes on each target before deployment.
