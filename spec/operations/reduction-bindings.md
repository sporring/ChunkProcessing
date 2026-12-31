# Ordered reduction bindings

StackProcessing cfdd1b93 requirements §6. The numerical rules follow [statistics and projection](statistics.md#statistics-and-projection) and [covariance](statistics.md#covariance-and-pca). Pass only active, emitted pixels, excluding halos and pool tails. The host chooses sampling, partition boundaries, merge order, replay and worker count. Use independent partials for concurrent work. No retained inputs, locks, heap state or scheduler. State and accumulator storage belong to the caller. Require finite values and representable intermediate results.

## Native calls

```csharp
Statistics StatisticsOf(ReadOnlySpan<T> src)
Statistics Merge(Statistics earlier, Statistics later)
void HistogramInto(ReadOnlySpan<T> src, Span<ulong> bins)
void AccumulateHistogramInto(ReadOnlySpan<T> src, Span<ulong> bins)
void AccumulateBinnedInto(ReadOnlySpan<T> src, ReadOnlySpan<double> leftEdges, Span<ulong> counts)
void MergeCounts(Span<ulong> counts, ReadOnlySpan<ulong> partial)
enum Projection { Identity=0, Abs=1, Square=2, SqrtAbs=3, LogAbs=4 }
void AccumulateProjection(ReadOnlySpan<T> plane, Projection op, Span<float> sum)
void UpdateCovariance3(ref Moments3 state, ReadOnlySpan<float> x, ReadOnlySpan<float> y, ReadOnlySpan<float> z)
void Covariance3Into(in Moments3 state, Span<double> rows)
```

See [typed spans](typed-spans.md) for statistics, projections and binned accumulation across all eight numeric types. All calls are static on Native. Use [v1 status codes](../bindings.md), native-endian contiguous spans, explicit element counts and sequential value records. Validate counts, alignment, products and writable overlap before mutation. Reject count overflow before changing state. Allow empty statistics and histogram samples and all-empty covariance updates. Other buffer lengths must be positive. Empty spans may have a null address. No workspace beyond fixed scalar state and the caller buffers.

* Statistics is a 48-byte record with UInt64 Count followed by Float64 Min, Max, Sum, Mean and Centered (sum of squared deviations). StatisticsOf uses Rust Statistics::of and Merge uses its ordered merge. Empty partials are identities with infinite extrema. Sample Variance = Centered/(Count−1) for Count > 1, otherwise zero. StdDev is its square root. Compare finite statistics with 1e-10 absolute plus relative tolerance on ordinary fixtures. Different vector grouping in StackProcessing can affect low bits. Check conditioning before broad dispatch.
* [AccumulateHistogramInto](stack-planes.md#accumulating-dense-counts) increments seeded bins with checked addition and preserves them on empty input. Discard partial state after overflow.
* HistogramInto has concrete byte, sbyte, ushort and short overloads. Overwrite 256 or 65536 counters indexed from the type minimum, including zero bins. Reserve 2 or 512 KiB per partial. MergeCounts does checked elementwise addition on equally long, identically indexed partials. Test overflow in the last bin without changing the first.
* The host initially zeros one Float32 XY accumulator. Apply each plane in Z order. Use the existing Rust accumulate_projection. Transform in f64, round to f32, then add to the f32 accumulator. LogAbs computes log(1+abs(x)). No plane-sized scratch. Compare with 1e-6 absolute plus relative tolerance.
* Moments3 is an 80-byte record with UInt64 Count followed by Float64 X, Y, Z, XX, XY, XZ, YY, YZ and ZZ sums. Start zeroed. Rust statistics::Moments3::update(Vector3([x,y,z])) reads equal-length f32 components in traversal order. Inputs may repeat. Accumulate in f64 without regrouping. covariance_into(rows) requires Count > 0 and nine f64 outputs. Write symmetric row-major **population** covariance E[ab]−E[a]E[b]. Empty finalization fails. No per-block centering or independent reduction of the nine entries. For (0,0,0) and (2,4,−2) expect rows [1,2,−1], [2,4,−2], [−1,−2,1]. Check uneven splits, constant data, repeated components and failure atomicity.
