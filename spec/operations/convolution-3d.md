# 3D convolution

**Status** — Reference tested. The [Rust prototype](../../crates/chunkprocessing/src/convolution.rs) implements Float32 planes and [borrowed windows](../windows.md). UInt16 conversion remains specified for a later port. No new Python API.

## Client behavior

[StackProcessing.convolve](https://github.com/sporring/stackProcessing/blob/291d7e53f7540de3c8618dc178d4aeae9e080af4/src/StackProcessing/StackProcessing.fs#L761) takes a fixed Float32 kernel indexed by X, Y, Z and consumes a stream of equally sized XY planes. The result preserves dimensions, order and sample type. [Kernel validation](https://github.com/sporring/stackProcessing/blob/291d7e53f7540de3c8618dc178d4aeae9e080af4/src/StackProcessing.Core/StackConvolve.fs#L53) requires positive odd sizes on all three axes. Singleton axes are valid. An even extent raises an argument error during stage construction. qim3d 1.7.0 has no corresponding general 3D kernel entry point in its public filters. Its [Gaussian](gaussian-3d.md) is a separate operation.

## Numerical contract

Preserve the StackProcessing name and orientation. The [native loop](https://github.com/sporring/stackProcessing/blob/291d7e53f7540de3c8618dc178d4aeae9e080af4/lowlevel/lowlevel.cpp#L806) computes **cross-correlation**. For an output coordinate p and radius vector r = floor(kernel shape / 2), compute

```text
out[p] = convert(sum over k of weight[k] × sample[p + k − r])
```

Outside the physical volume the sample is zero. Keep the weights in their supplied order, with no border renormalization. Traverse Z outermost, then Y, then X. Fixtures store both image and kernel in ZYX order with X fastest. The F# checker maps these indices to kernel[x,y,z] explicitly.

Accumulate in Float32. Keep Float32 results. For UInt16, saturate to [0,65535] and round to nearest with ties to even in the normal rounding environment, once per output. Require exact integer results. All current Float32 examples use exactly representable sums and must match exactly. For future general Float32 cases use absolute error ≤ 10⁻⁶ + 10⁻⁶ × |reference|, reviewing cancellation and fused operations before extending coverage. Nonfinite data and overflow of the floating accumulator are outside this first subset.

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

The [cases](../../tests/fixtures/convolution-3d.json) cover direction, halfway rounding, both saturation limits and an asymmetric 3 × 3 × 3 kernel on a 3 × 2 × 4 volume. The [F# checker](../../reference/stackprocessing/filters.fsx) runs with one and two workers, including the final single-plane tail. The [Python checker](../../reference/qim3d/filters.py) independently evaluates these small cases with SciPy correlation and explicit conversion. This checks the arithmetic only. Add allocation instrumentation and binding lifetime tests before integration.
