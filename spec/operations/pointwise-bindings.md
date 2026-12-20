# Pointwise bindings

StackProcessing cfdd1b93 requirements §5. Preserve flat active regions for single planes and thick chunks. All functions are static on Native, accept synchronous disjoint caller destinations, use constant scratch and preserve read-only inputs. Input spans may coincide. Pass equally located regions with equal lengths. Reject writable overlap, misalignment, invalid codes or mismatched lengths before writes. Empty spans are invalid except for threshold, which accepts equal empty spans. No scalar expansion, heap allocations or eligibility scans. The [C header](../../crates/chunkprocessing-ffi/include/chunkprocessing.h) uses explicit int32 codes and u64 element counts. Keep unsupported types, metadata, paired releases and scalar conversion in the client.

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
void CompareInto(Relation op, ReadOnlySpan<T> a, ReadOnlySpan<T> b, Span<byte> dst)
void RangeInto(ReadOnlySpan<float> src, float lo, float hi, Span<byte> dst)
void ThresholdInto(ReadOnlySpan<byte> src, byte level, Span<byte> dst)
void CastInto(ReadOnlySpan<T> src, Span<U> dst)
void StretchInto(ReadOnlySpan<T> src, double inLo, double inHi, double outLo, double outHi, Span<T> dst)
```

CompareInto has concrete byte, ushort and float overloads. See [typed spans](typed-spans.md) for all 56 distinct cast pairs and the eight stretch overloads. The three arithmetic layouts use pairs or one explicit scalar side. The C unary entry also accepts codes 4 ShiftScale and 5 Clamp with parameters in signature order. These codes are private to the parameterized calls.

* Rust [intensity kernels](cpu-extension.md#local-kernels) keep checked Divide. Use separate DivideIeee with signed infinities and NaNs, plus MinimumRight and MaximumRight selecting a only on strict less/greater, otherwise b including equality, signed zeros and unordered pairs. Do not silently use the earlier Rust minimum and maximum on these inputs.
* Float32 shift then scale is (x+shift)×scale. Clamp requires ordered finite bounds. Use the StackProcessing clamp rule (Rust Unary::ClampIeee). Propagate NaN. Take the greater of the lower bound and x, then the lesser of the result and the upper bound. For zero ties the greater is +0 and the lesser is −0 when signs differ. Recheck scalar and SIMD behavior on each target before dispatch. Preserve the existing Rust Unary::Clamp semantics. Log and sqrt follow IEEE special values. Use 1e-6 absolute plus 1e-6 relative tolerance for finite transcendental outputs.
* Range includes both endpoints. Byte threshold uses ≥, with the level already converted by the host. Return exact byte 0/1 for comparisons, ranges and thresholds. Compare Float32 with IEEE relations. Do not implicitly widen images.
* Narrow Float32 with nearest-even saturation, NaN to zero. Widen unsigned inputs exactly. Check actual client casts on short and long inputs, scalar tails, half ties and extremes. Compare result types, active addresses, guards, aliases, invalid parameters, zero divisors and the two scalar orders.
