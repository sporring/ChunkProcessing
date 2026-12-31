# Pointwise bindings

StackProcessing cfdd1b93 requirements §5. Preserve flat active regions for single planes and thick chunks. All functions are static on Native, accept synchronous disjoint caller destinations, use constant scratch and preserve read-only inputs. Input spans may coincide. Pass equally located regions with equal lengths. Reject writable overlap, misalignment, invalid codes or mismatched lengths before writes. Empty spans are invalid except for threshold, pairwise comparison, two-field cross product and extended clamp, which accept equal empty spans. No scalar expansion, heap allocations or eligibility scans. The [C header](../../crates/chunkprocessing-ffi/include/chunkprocessing.h) uses explicit int32 codes and u64 element counts. Keep unsupported types, metadata, paired releases and scalar conversion in the client.

```csharp
enum Arithmetic { Add=0, Subtract=1, Multiply=2, DivideIeee=3, Minimum=4, Maximum=5 }
enum Unary { Abs=0, Square=1, Sqrt=2, Log=3 }
enum Relation { Equal=0, NotEqual=1, Less=2, LessEqual=3, Greater=4, GreaterEqual=5 }
void ArithmeticInto(Arithmetic op, ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> dst)
void ArithmeticInto(Arithmetic op, ReadOnlySpan<float> a, float b, Span<float> dst)
void ArithmeticInto(Arithmetic op, float a, ReadOnlySpan<float> b, Span<float> dst)
void UnaryInto(Unary op, ReadOnlySpan<float> src, Span<float> dst)
void ShiftScaleInto(ReadOnlySpan<float> src, float shift, float scale, Span<float> dst)
void ClampInto(ReadOnlySpan<float> src, float lo, float hi, Span<float> dst)
void ClampExtendedInto(ReadOnlySpan<float> src, float lo, float hi, Span<float> dst)
void CompareInto(Relation op, ReadOnlySpan<T> a, ReadOnlySpan<T> b, Span<byte> dst)
void RangeInto(ReadOnlySpan<float> src, float lo, float hi, Span<byte> dst)
void ThresholdInto(ReadOnlySpan<byte> src, byte level, Span<byte> dst)
void CastInto(ReadOnlySpan<T> src, Span<U> dst)
void StretchInto(ReadOnlySpan<T> src, double inLo, double inHi, double outLo, double outHi, Span<U> dst)
```

`CompareInto` accepts `byte`, `ushort`, `float`, `long` and `ulong` inputs.
The binding maps `Relation.LessEqual` and `Relation.GreaterEqual` to Rust's
[`Comparison::LessOrEqual` and `Comparison::GreaterOrEqual`](threshold.md#rust-comparisons).
The other four operators have identical names. Threshold entry points
use a separate flag where 0 means strict greater and 1 means greater or equal.

See [typed spans](typed-spans.md) for all 56 distinct cast pairs and all 64 stretch pairs. The three arithmetic layouts use pairs or one explicit scalar side. The C unary entry also accepts codes 4 ShiftScale and 5 Clamp with parameters in signature order. These codes are private to the parameterized calls.

* Rust [intensity kernels](cpu-extension.md#local-kernels) keep checked Divide. Use separate DivideIeee with signed infinities and NaNs, plus MinimumRight and MaximumRight selecting a only on strict less/greater, otherwise b including equality, signed zeros and unordered pairs. Do not silently use the earlier Rust minimum and maximum on these inputs.
* Float32 shift then scale is (x+shift)×scale. The strict .NET clamp requires ordered finite bounds. Use the StackProcessing clamp rule (`View::clamp_into` after the binding checks the bounds). Propagate NaN. Take the greater of the lower bound and x, then the lesser of the result and the upper bound. For zero ties the greater is +0 and the lesser is −0 when signs differ. Recheck scalar and SIMD behavior on each target before dispatch. Log and sqrt follow IEEE special values. Use 1e-6 absolute plus 1e-6 relative tolerance for finite transcendental outputs.
* Range includes both endpoints. Byte threshold uses ≥, with the level already converted by the host. Return exact byte 0/1 for comparisons, ranges and thresholds. Compare Float32 with IEEE relations. Do not implicitly widen images.
* Narrow Float32 with nearest-even saturation, NaN to zero. Widen unsigned inputs exactly. Check actual client casts on short and long inputs, scalar tails, half ties and extremes. Compare result types, active addresses, guards, aliases, invalid parameters, zero divisors and the two scalar orders.

## Extended Float32 clamp

StackProcessing `36d54f54`, `StackChunk.fs` function `clampFloat32`,
uses a vector callback for reversed or nonfinite bounds. Replace that
route with a single synchronous span call after the host verifies dispatch,
indexed chunks and pooled lifetimes. No changes to Python or to the strict
`ClampInto` opcode 5. The existing invalid unary opcode 6 stays invalid.

* Rust `View::clamp_into(self, [lo, hi]: [f32; 2], dst: ViewMut<f32, D>)` on Float32 images. Use contiguous views at the origin with matching shapes. Both binding routes use this method. Only the strict binding checks for ordered finite bounds. Rust accepts the full domain described below.
* Private C `int32_t cp_v1_clamp_extended_f32(const float *src, uint64_t n, float lo, float hi, float *dst, uint64_t len)`.
* .NET `Native.ClampExtendedInto(ReadOnlySpan<float> src, float lo, float hi, Span<float> dst)`.
  For example, `Native.ClampExtendedInto(src, 0f, float.PositiveInfinity, dst)`
  implements a lower limit while preserving NaN.

For the extended binding, all ranks flatten to equal active lengths. Equal empty spans succeed
without touching either pointer. Validate lengths and nonempty spans
before writes, including for constant results. Reject mismatches and
any writable overlap with the usual binding statuses and ArgumentException.
No halo, workspace, conversion, allocation, retained pointers or workers.
Process exactly the active region once or fill it when a bound is NaN.

1. Propagate NaN when any of x, lo or hi is NaN. Only classification
   is specified for NaN results.
2. When lo > hi return hi bit for bit for every other x.
3. Otherwise take max(lo,x), then min(result,hi), including infinities.
   For zero ties order −0 below +0. The comparison lo > hi treats
   signed zeros as equal. Thus [+0,−0] yields −0, whereas [−0,+0]
   preserves an input zero's sign. Finite ordered cases match
   `ClampInto` exactly.

The deliberate exceptional rules replace hardware-dependent selection
of unordered operands in the former vector and tail paths. Compare all
non-NaNs by bits across scalar, unevenly split and whole calls. Use
guarded oversized buffers, widths adjacent to common SIMD widths,
overlap and rejection checks, and warmed allocation counters. Time the
ordinary ordered path separately against the existing API.
