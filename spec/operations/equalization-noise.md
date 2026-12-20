# Histogram replay and seeded noise

Implements the [StackProcessing requests at b9f7a42b](https://github.com/sporring/stackProcessing/blob/b9f7a42b/docs/CHUNKPROCESSING_REQUIREMENTS.md#ordered-equalization). StackProcessing owns both sweeps, sampling, stage lifetimes, logical ordering, offsets, seeds and all buffers. No Python dispatch change. The qim3d synthetic gradient fields are a different operation.

## Interfaces

```csharp
void PrepareEqualization(ReadOnlySpan<ulong> counts, Span<ulong> prefix, Span<ulong> rank)
void EqualizeDenseInto(ReadOnlySpan<T> src, ReadOnlySpan<ulong> counts, ReadOnlySpan<ulong> prefix, Span<ulong> rank, Span<T> dst)
void EqualizeKeysInto(ReadOnlySpan<T> src, ReadOnlySpan<T> keys, ReadOnlySpan<ulong> counts, ReadOnlySpan<ulong> prefix, Span<ulong> rank, Span<T> dst)
void EqualizeBinsInto(ReadOnlySpan<T> src, ReadOnlySpan<double> leftEdges, ReadOnlySpan<ulong> counts, ReadOnlySpan<ulong> prefix, Span<ulong> rank, Span<T> dst)
void AddNormalInto(ReadOnlySpan<T> src, double mean, double stddev, ulong seed, ulong firstSample, Span<T> dst)
void AddPoissonInto(ReadOnlySpan<T> src, double lambda, ulong seed, ulong firstSample, Span<T> dst)
void SaltAndPepperInto(ReadOnlySpan<T> src, double probability, double pepper, double salt, ulong seed, ulong firstSample, Span<T> dst)
```

Static Native methods with the [eight numeric types](../scalar-types.md), except dense which takes signed or unsigned 8/16-bit pixels. Rust functions in `equalization` are `prepare_equalization`, `equalize_dense_into`, `equalize_keys_into` and `equalize_bins_into`. In `noise` use `add_normal_into`, `add_poisson_into` and `salt_and_pepper_into`. Same arguments in order, as slices, mutable slices, f64 and u64. Return Result<(), ImageError>. The [v1 C ABI](../bindings.md) uses cp_v1_prepare_equalization and cp_v1_{equalize_dense,equalize_keys,equalize_bins,add_normal,add_poisson,salt_and_pepper}_T with Rust suffixes. Each span becomes a pointer and a UInt64 element count.

Use active, aligned, contiguous native-endian regions of 1–4D images, excluding halos. Equal source and destination sizes. As with other pointwise calls pass nonempty pixels at the ABI. Writable spans must be disjoint from all other active spans. Borrow synchronously, with O(1) private state, no retained pointers, additional images, heap allocation or worker threads. Validate lengths, alignment, products, overlaps, parameters and model before writes. Count and final sample index overflow report status 4. Discard mutable state and output after unexpected execution failure.

## Ordered replay

1. Compute or estimate the histogram with existing [reductions](reductions.md). The host supplies sorted map entries for sparse replay, or every original left edge and count for binned replay, including empty bins. Preserve binning metadata. Dense accumulation may return a sparse map.
2. Prepare once before the second sweep. For B > 0 UInt64 counts require B+1 prefix entries, prefix[0] = 0, prefix[i+1] = prefix[i]+counts[i], checked nonzero total. Zero B ranks. Counts and prefixes stay immutable, ranks are exclusive to one enumeration. Storage including counts is 24B+8 bytes plus keys or edges. Reuse the prefix and clear ranks on a fresh replay. Restart on cancellation. No image traversal during preparation.
3. Apply spans sequentially in logical order. Tiling must preserve that order, including across X splits. Each call checks the supplied state and domain in O(B). For count c>0 and prefix p use mass p+rank+½ and increment rank modulo c. For zero counts require rank zero and use mass p. Compute scale=(high−low)/total and use Float64 FMA mass × scale + low, clamped to the domain. Use nearest-even saturation only at integer storage. This intentionally removes the dense Float32 rounding step, including in the Rust convenience Equalizer with explicit bounds. Counts and ranks remain exact above 2^53, though adjacent masses can then coincide in Float64.
4. Dense uses the full pixel domain, indexed from the type minimum. Keys and edges must be finite, strictly increasing with a finite extent. Map to the first and last coordinate. A singleton maps all finite samples to its coordinate. Preserve nonfinite source bits without advancing ranks. For bins, select the last left edge ≤ sample with clamped tails. For sparse keys, only exact matches consume ranks. Missing values interpolate linearly between the mapped masses p+c/2 of adjacent keys using Float64 FMA. Clamp outside samples to the nearest representative. Treat signed zeros as equal. Both searches are O(log B).

For [0,10] with counts [2,2] and input [0,5,0], sparse outputs [1.25,5,3.75], bins [1.25,3.75,1.25]. The binned UInt16 result is [1,4,1].

```fsharp
let prefix, rank = Array.zeroCreate<uint64> (counts.Length+1), Array.zeroCreate<uint64> counts.Length
Native.PrepareEqualization(ReadOnlySpan counts, prefix.AsSpan(), rank.AsSpan())
// For each ordered span in the second sweep
Native.EqualizeBinsInto(ReadOnlySpan pixels, ReadOnlySpan edges, ReadOnlySpan counts,
                        ReadOnlySpan prefix, rank.AsSpan(), output.AsSpan())
```

## Stateless noise

Use one host-selected UInt64 seed per independent operation and run. For each sample use its absolute logical index firstSample+i, X fastest. For noncontiguous tiles call once per contiguous row at its global offset. A chunk number alone is insufficient. Verify firstSample+n−1 without wrapping. Adjacent spans can run on different workers in any order. Seeds reproduce results across splits on a given build. Platform math libraries may differ for logarithms, cosine and rejection decisions. No claim of historical Random.Shared parity or cross-platform bit identity of transcendental results.

Use [Philox4x32-10](https://www.thesalmons.org/john/random123/papers/random123sc11.pdf) for simulation. Key words are seed low then high, counter words are index low, index high, per-sample block number starting at zero, distribution (0 replacement, 1 normal, 2 Poisson). Combine consecutive output words high first. Use the high 52 bits with a half-unit offset divided by 2^52 for two open-interval uniforms. Retry draws stay local to each sample.

* Require finite parameters even for identity calls. Nonpositive standard deviation, lambda or probability copies the input bitwise, including nonzero mean with zero deviation. Use Float64 arithmetic, nearest-even final integer saturation, NaN to integer zero. Preserve unchanged samples exactly.
* Normal adds mean + stddev × Z with an explicit FMA, Z from cosine Box–Muller. Salt and pepper replaces when the first uniform is below min(probability,1). Select pepper if the second is below ½, otherwise salt. Host chooses levels.
* Poisson adds an independent count with constant lambda. Use the product method below 10 and [Hörmann's PTRS](https://research.wu.ac.at/ws/portalfiles/portal/18953249/document.pdf) from 10 through 2^40. Reject larger rates to keep sub-unit proposal offsets well resolved in binary64. This replaces the old Gaussian approximation at 30. Evaluate the acceptance test in log space. No draw buffer or work proportional to large lambda.

Check seeded exact partitions, independent replay, nonfinite values, invalid state and guards. Use deterministic seeds and 120,000 samples. Require mean error below six standard errors and sample variance within 4%. At lambda 30 check the third central moment against 30 with absolute tolerance 9 to distinguish the historical rounded Gaussian. Benchmark ordered spans, small and large lambda and allocation counts separately from CI.
