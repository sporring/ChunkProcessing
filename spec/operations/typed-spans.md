# Typed reductions and intensity spans

Target the [remaining StackProcessing requests at 37b8a8a7](https://github.com/sporring/stackProcessing/blob/37b8a8a7/docs/CHUNKPROCESSING_REQUIREMENTS.md#remaining-chunkfunctions-bindings). This extends the [ordered reductions](reduction-bindings.md) and [pointwise bindings](pointwise-bindings.md). No change to qim3d dispatch, selection or population variance.

Use contiguous active native-endian pixels from 1–4D images, excluding halos and unused capacity. No border handling, callbacks, retained pointers, hidden scans for sample eligibility, image temporaries or heap allocations. One synchronous call per span, O(1) private state. StackProcessing controls sampling, pooling, scheduling, split order and disjoint worker state. Pass only matched wrapper and native builds. T and U denote concrete UInt8, Int8, UInt16, Int16, UInt32, Int32, Float32 and Float64 overloads. Defer 64-bit integer conversions pending a precision contract.

```csharp
Statistics StatisticsOf(ReadOnlySpan<T> src)
void AccumulateProjection(ReadOnlySpan<T> plane, Projection op, Span<float> sum)
void AccumulateBinnedInto(ReadOnlySpan<T> src, ReadOnlySpan<double> leftEdges, Span<ulong> counts)
void CastInto(ReadOnlySpan<T> src, Span<U> dst)  // T != U
void StretchInto(ReadOnlySpan<T> src, double inLo, double inHi, double outLo, double outHi, Span<T> dst)
```

Private v1 C symbols use cp_v1_ followed by stats_T, projection_T, accumulate_binned_T, cast_T_U or stretch_T with Rust primitive type names. Pass each span as a pointer followed by its UInt64 element count. Statistics writes one final record pointer. As in the original calls, require aligned, live spans and outputs disjoint from all inputs. Reject invalid codes, shapes, bounds and overlap before writing. Reject empty casts, stretches and projections at the ABI. Empty statistics and binned samples are valid. Keep existing status codes.

## Numerical rules

* Rust `reductions::Statistics::of(&[T])` returns the existing 48-byte record. Keep `from_samples(&[f32])` and ordered `merge`. Use exact counts and extrema, widen directly to Float64 or use exact integer block sums. Empty partials are neutral, singleton variance is zero. Compute sample variance with centered moments, including at large offsets. Float64 moments may center on the first sample. For floating statistics count every sample, include infinities in extrema and ignore NaNs for extrema (empty extrema if all NaN). NaN propagates to sum and mean, nonfinite samples invalidate centered moments. Require finite representable intermediates for meaningful variance. Compare ordinary finite moments with 1e-10 absolute plus relative tolerance. Check cancellation with a centered oracle. Merged means have the precision of the stored Float64 records.
* Rust `reductions::accumulate_projection(&[T], Projection, &mut [f32])` requires equal lengths. Use one XY sum plane or aligned subrange. For each Z in order compute identity, absolute, square, sqrt(abs) or ln(1+abs) in Float64. Round the term to Float32 before its Float32 addition, including for square. Use IEEE special values. Require exact ordered sums for simple fixtures and 1e-6 absolute plus relative tolerance for transcendental results.
* Rust `reductions::accumulate_binned_into(&[T], &[f64], &mut [u64])` increments existing counts. Require B > 0 equal-length counts and finite strictly increasing edges, even on empty input. Skip nonfinite samples, use the greatest left edge ≤ sample, clamp tails to the end bins. A single bin receives every finite sample. Validate edges once per call, O(B), then search in O(log B) per sample. On checked overflow report status 4 (OverflowException) and discard the partial. Keep the existing Float64 binned_into overwrite behavior and ordered MergeCounts.
* Rust `intensity::saturating_cast_into(&[T], &mut [U])` converts all distinct pairs in one loop. Clamp integer conversions exactly without Float32. Use nearest-even for float to integer, saturating infinities and mapping NaN to zero. Floating targets use IEEE conversion, including signed zeros and nonfinite values. No NaN payload guarantee. Same-type copies stay on the host.
* Rust `intensity::stretch_into(&[T], [inLo, inHi], [outLo, outHi], &mut [T])` fuses the scalar stage into one pass. Require finite endpoints representable as finite Float32, strictly increasing input both before and after narrowing, finite Float32 input width and finite narrowed scale. Allow inverted and constant outputs. Compute scale in Float64 as (outHi−outLo)/(inHi−inLo) and narrow once. Use Float32 samples and endpoints for every type, including Float64, as in StackProcessing. Clamp at both input endpoints (including infinities). For interior x use Float32 FMA (x−inLo) × scale + outLo and clamp to the output interval. Propagate sample NaN. Round and saturate only at the final integer store. Reject reversed input instead of inheriting divergent scalar and vector results. Explicit FMA can change old half ties. Test the final integer exactly.

```fsharp
let counts = Array.zeroCreate<uint64> 3
let edges = [|0.; 5.; 10.|]
Native.AccumulateBinnedInto(ReadOnlySpan [|0us; 5us; 20us|], ReadOnlySpan edges, counts.AsSpan())
// Reuse counts for the next chunk. The first call leaves [1;1;1].
```
