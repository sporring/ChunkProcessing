# Typed reductions and intensity spans

Target the [remaining StackProcessing requests at 37b8a8a7](https://github.com/sporring/stackProcessing/blob/37b8a8a7/docs/CHUNKPROCESSING_REQUIREMENTS.md#remaining-chunkfunctions-bindings). This extends the [ordered reductions](reduction-bindings.md) and [pointwise bindings](pointwise-bindings.md). No change to qim3d dispatch, selection or population variance.

Use contiguous active native-endian pixels from 1–4D images, excluding halos and unused capacity. No border handling, callbacks, retained pointers, hidden scans for sample eligibility, image temporaries or heap allocations. One synchronous call per span, O(1) private state. StackProcessing controls sampling, pooling, scheduling, split order and disjoint worker state. Pass only matched wrapper and native builds. T and U denote concrete UInt8, Int8, UInt16, Int16, UInt32, Int32, Float32 and Float64 overloads. Defer 64-bit integer conversions pending a precision contract.

```csharp
Statistics StatisticsOf(ReadOnlySpan<T> src)
void AccumulateProjection(ReadOnlySpan<T> plane, Projection op, Span<float> sum)
void AccumulateBinnedInto(ReadOnlySpan<T> src, ReadOnlySpan<double> leftEdges, Span<ulong> counts)
void CastInto(ReadOnlySpan<T> src, Span<U> dst)  // T != U
void StretchInto(ReadOnlySpan<T> src, double inLo, double inHi, double outLo, double outHi, Span<U> dst)
```

Private v1 C symbols use cp_v1_ followed by stats_T, projection_T, accumulate_binned_T, cast_T_U, stretch_T (same type), stretch_T_U (different types) or cross3_T with Rust primitive type names. Pass each span as a pointer followed by its UInt64 element count. Statistics writes one final record pointer. As in the original calls, require aligned, live spans and outputs disjoint from all inputs. Reject invalid codes, shapes, bounds and overlap before writing. Reject empty casts, stretches and projections at the ABI. Empty statistics and binned samples are valid. Keep existing status codes.

## Numerical rules

* Rust `reductions::Statistics::of(&[T])` returns the existing 48-byte record. Use ordered `merge`. Use exact counts and extrema, widen directly to Float64 or use exact integer block sums. Empty partials are neutral, singleton variance is zero. Compute sample variance with centered moments, including at large offsets. Float64 moments may center on the first sample. For floating statistics count every sample, include infinities in extrema and ignore NaNs for extrema (empty extrema if all NaN). NaN propagates to sum and mean, nonfinite samples invalidate centered moments. Require finite representable intermediates for meaningful variance. Compare ordinary finite moments with 1e-10 absolute plus relative tolerance. Check cancellation with a centered oracle. Merged means have the precision of the stored Float64 records.
* Rust `reductions::accumulate_projection(&[T], Projection, &mut [f32])` requires equal lengths. Use one XY sum plane or aligned subrange. For each Z in order compute identity, absolute, square, sqrt(abs) or ln(1+abs) in Float64. Round the term to Float32 before its Float32 addition, including for square. Use IEEE special values. Require exact ordered sums for simple fixtures and 1e-6 absolute plus relative tolerance for transcendental results.
* Rust `reductions::accumulate_binned_into(&[T], &[f64], &mut [u64])` increments existing counts. Rust `binned_into` accepts the same arguments and replaces counts after checking the edges. Require B > 0 equal-length counts and finite strictly increasing edges, even on empty input. Skip nonfinite samples, use the greatest left edge ≤ sample, clamp tails to the end bins. A single bin receives every finite sample. Validate edges once per call, O(B), then search in O(log B) per sample. On checked overflow report status 4 (OverflowException) and discard the partial. Keep the existing Float64 binned_into overwrite behavior and ordered MergeCounts.
* Rust `View::saturating_cast_into(self, dst: ViewMut<U, D>)` converts all distinct pairs in one loop. Clamp integer conversions exactly without Float32. Use nearest-even for float to integer, saturating infinities and mapping NaN to zero. Floating targets use IEEE conversion, including signed zeros and nonfinite values. No NaN payload guarantee. Same-type copies stay on the host.
* `View::cast_into(self, dst)` uses `U: From<T>`. Both view casts require contiguous views at the origin with identical shapes of rank 1–4. Reject unequal shapes or striding with Layout and shifted origins with Bounds before writing. Ignore unused backing capacity. The bindings continue to validate their existing active spans.
* `BinaryView::cast_into(self, dst)` and `BinaryView::saturating_cast_into(self, dst)` write `U: From<bool>` to a matching numeric view. Both store exactly 0 or 1 for numeric destinations. Packed inputs skip high row padding and arbitrary nonzero bytes count as true. These casts require no scratch, conversion pass or heap allocation. Use `View::compare_into` for numeric-to-mask selection and `BinaryView::copy_into` to change mask storage.

## Fused intensity stretch

Rust `View::stretch_into(self, input: [f64; 2], output: [f64; 2], dst: ViewMut<U, D>)` supports every pairing of the eight scalar types. Read and transform each sample once and store directly into the caller's destination. Require matching nonempty shapes, contiguous views at the origin and ignore unused capacity. Reject invalid ranges or layouts before any store. The private C, .NET and Python interfaces expose the entire matrix on nonempty spans.

`BinaryView::stretch_into(input, output, dst)` applies the same mapping to logical UInt8 values 0 and 1. Every nonzero byte means foreground. Read packed rows directly and ignore padding. Map both levels once using the numeric stretch rules, then select the corresponding result per pixel. With input [0,1], output [255,0] and bytes [0,2,255], expect [255,0,0]. Neither method needs a temporary image or heap allocation.

* Use Float64 throughout when **either** type is UInt32, Int32 or Float64. Version 0.1.0 narrowed these samples and bounds to Float32, losing adjacent levels above 2²⁴ and rejecting some distinct input bounds. This correction intentionally changes those results.
* For pairs drawn from UInt8, Int8, UInt16, Int16 and Float32, keep the Float32 path. All samples of these types fit exactly in Float32. Compute the scale (end−start)/(hi−lo) from the supplied Float64 endpoints, then round the endpoints and scale once to Float32. Closely spaced bounds may coincide after rounding.
* Require finite endpoints, positive finite input width and finite scale in working precision. Allow reversed and constant output ranges. Map x ≤ lo to start and x ≥ hi to end, including infinities. Otherwise evaluate `(x - lo).mul_add(scale, start)` in working precision and clamp to the output interval. Arithmetic follows IEEE rounding, including underflow and loss of small differences at extreme offsets. For integer pairs with nonzero scale, the two endpoint comparisons may be omitted when the clamped expression at hi and end store the same integer. The affine map, clamp and final rounded, saturating store are monotone, so both tails then store the correct values.
* Convert only the final value. Round integer destinations to nearest even and saturate, mapping NaN to zero. Floating destinations preserve NaN classification and use IEEE conversion. No intermediate quantization to S or separate conversion image. Require exact integer fixtures, exact representable floating fixtures and identical outputs across span splits.

For example, mapping UInt32 [4294967293, 4294967294, 4294967295] from [4294967293, 4294967295] into UInt8 [0, 255] gives [0, 128, 255]. The midpoint is 127.5 before the final store.

### Full-range integer stores

For finite nonzero scale, if the ordered output interval contains the entire
integer destination domain and the unbounded affine expression at the upper
input boundary stores exactly the requested endpoint, saturation alone can
clip the result. The lower input boundary maps to the starting endpoint
exactly. Monotonicity then fixes both exterior tails, including infinities.
The integer store maps NaN to zero. Retain the checked path if any of these
conditions fail, including a scale rounded to zero. No scan is needed.

### Fusion conditions

Compare the one-pass result with `stretch<S,S>` followed by the
saturating `CastInto<S,D>`. Both stages must be valid. NaNs are compared by
classification. Preserve the staged calculation unless equivalence is proven.

* Same type, Float64 source, and Float32 to any 8- or 16-bit integer
  are safe. The floating intermediate already has the working precision.
* For integer S and D with identical working precision, conversion is
  nearest-even followed by clipping. The two routes agree if D's range
  is contained in S's, or if the rounded mapped values are representable
  in S. Checking both mapped endpoints suffices for the latter. In particular
  UInt16 to UInt8 is safe, even for inverted or saturated output.
* For integer S and floating D at unchanged working precision, require
  integral mapped values in S's range, including the correct zero sign
  for floating output. An intermediate integer drops fractions and signed zero.
* A small source (8/16-bit integer or Float32) mapped to Int32, UInt32 or
  Float64 switches from Float32 to Float64 arithmetic. Neither validity
  of the narrowed bounds nor agreement near ties is automatic. Exact
  operations in both precisions plus lossless intermediate storage suffice.
  Do not infer this from the endpoints alone.

Check [0,2] to [0,1] at UInt8 1 (direct Float32 0.5, staged 0),
[0,1] to [0,500] at UInt8 1 (direct UInt16 500, staged 255), and
[0,1] to [0,0.50000001] at Float32 1 (direct Int32 1, staged 0).
Validate partitions, poisoned destinations, active lengths and byte overlap.

## Two-field XYZ cross product

Rust `linear_algebra::cross_fields_into(a: Vector3<&[T]>, b: Vector3<&[T]>,
dst: Vector3<&mut [T]>) -> Result<(), ImageError>` uses XYZ order. The
constant-reference `cross_into` retains its existing call and validation.

```csharp
void Cross3Into(ReadOnlySpan<T> ax, ReadOnlySpan<T> ay, ReadOnlySpan<T> az,
                ReadOnlySpan<T> bx, ReadOnlySpan<T> by, ReadOnlySpan<T> bz,
                Span<T> cx, Span<T> cy, Span<T> cz)
```

Use one common Float32 or Float64 type across all nine spans. Each C
`cp_v1_cross3_f32` or `cp_v1_cross3_f64` argument is a pointer followed
by its own UInt64 length. All lengths must match. Nine empty spans are
a successful no-op, including null pointers with zero counts. Read-only
components may alias. Validate every range and all writable separation
before any store. Rust borrowing enforces separation for safe callers.
Each sample reads six scalars and writes three, without heap, workspace,
packing or synchronization. No neighborhood or state spans calls.

Use `cx = ay*bz - az*by` with cyclic permutations for Y and Z. Round
each product and then the difference separately in T, with no FMA.
This matches StackProcessing `52315878`, `src/Chunk/Chunk.fs`,
`vectorCross3D` for Float64. Require exact finite bits including signed
zeros, infinity signs and NaN classification. Products may underflow or
overflow before subtraction. Test cancellation with (1+e)(1−e)−1 for
e = 2⁻¹³ or 2⁻²⁷ respectively. It rounds to zero. Test basis orientation,
swapped operands, collinear fields, tails, invalid lengths and overlaps.

## Accumulation example

```fsharp
let counts = Array.zeroCreate<uint64> 3
let edges = [|0.; 5.; 10.|]
Native.AccumulateBinnedInto(ReadOnlySpan [|0us; 5us; 20us|], ReadOnlySpan edges, counts.AsSpan())
// Reuse counts for the next chunk. The first call leaves [1;1;1].
```
