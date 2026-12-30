# Histogram replay and seeded noise

Implements the [StackProcessing requests at b9f7a42b](https://github.com/sporring/stackProcessing/blob/b9f7a42b/docs/CHUNKPROCESSING_REQUIREMENTS.md#ordered-equalization). StackProcessing owns both sweeps, sampling, stage lifetimes, logical ordering, generator lifetime and all buffers. No Python dispatch change. The qim3d synthetic gradient fields are a different operation.

## Interfaces

```csharp
void PrepareEqualization(ReadOnlySpan<ulong> counts, Span<ulong> prefix, Span<ulong> rank)
void EqualizeDenseInto(ReadOnlySpan<T> src, ReadOnlySpan<ulong> counts, ReadOnlySpan<ulong> prefix, Span<ulong> rank, Span<T> dst)
void EqualizePreparedDenseInto(ReadOnlySpan<T> src, ReadOnlySpan<ulong> prefix, Span<ulong> rank, Span<T> dst)
void EqualizeKeysInto(ReadOnlySpan<T> src, ReadOnlySpan<T> keys, ReadOnlySpan<ulong> counts, ReadOnlySpan<ulong> prefix, Span<ulong> rank, Span<T> dst)
void EqualizeBinsInto(ReadOnlySpan<T> src, ReadOnlySpan<double> leftEdges, ReadOnlySpan<ulong> counts, ReadOnlySpan<ulong> prefix, Span<ulong> rank, Span<T> dst)
void AddNormalInto(ReadOnlySpan<T> src, double mean, double stddev, RandomGenerator rng, Span<T> dst)
void AddPoissonInto(ReadOnlySpan<T> src, double lambda, RandomGenerator rng, Span<T> dst)
void SaltAndPepperInto(ReadOnlySpan<T> src, double probability, double pepper, double salt, RandomGenerator rng, Span<T> dst)
```

Static Native methods with the [eight numeric types](../scalar-types.md), except dense which takes signed or unsigned 8/16-bit pixels. Rust uses the borrowed `statistics::HistogramView` methods below.

In Rust the three operations borrow `noise::RandomGenerator` through
`&mut self`. Each takes an input slice, distribution parameters in Float64
and an equally long mutable destination slice of the same scalar type.
Each returns `Result<(), ImageError>`.

```rust
rng.add_normal_into(src, mean, stddev, dst)?;
rng.add_poisson_into(src, lambda, dst)?;
rng.salt_and_pepper_into(src, probability, pepper, salt, dst)?;
```

The [v1 C ABI](../bindings.md) uses cp_v1_prepare_equalization and cp_v1_{equalize_dense,equalize_prepared_dense,equalize_keys,equalize_bins,add_normal,add_poisson,salt_and_pepper}_T with Rust suffixes. Each span becomes a pointer and a UInt64 element count.

Use active, aligned, contiguous native-endian regions of 1–4D images, excluding halos. Equal source and destination sizes. Both dense replay calls and all noise calls accept empty pixel spans. Pass nonempty pixels for the other operations. Writable spans must be disjoint from all other active spans. Borrow synchronously, with O(1) private state, no retained pointers, additional images, heap allocation or worker threads. Validate lengths, alignment, products, overlaps and parameters before writes. Validate the full model up front except in prepared dense replay, which checks each visited bin. Count and final sample index overflow report status 4. Discard mutable state and output after unexpected execution failure.

## Ordered replay

Rust stores coordinates and counts together. Construct a borrowed
`statistics::HistogramView`, then call `h.prepare_equalization(prefix, rank)?`.
Reuse the same view to choose the mapping explicitly. Each checked method
takes `(src, prefix, rank, dst)` and validates all ranks before mutation.
In Rust, `src` is a `View<T, D>` and `dst` is a `ViewMut<T, D>` of the same
shape, including for prepared replay and `Equalizer::apply(src, dst)`.
Pair pixels by local index in X-fastest order, independently of global
origins and strides. Skip padding and excess capacity. Check the shape
before any writes, returning `ImageError::Layout` on mismatch.
Validate the model once per call, never per row. Carry ranks across rows
without copying or allocating. Flat slices are internal to interop,
which continues to accept empty dense spans.

* `HistogramView::dense::<T>(counts)?` is the integer histogram starting
  at the minimum of T with exactly one bin per value. Use
  `h.equalize_dense_into` for the whole output range or
  `h.equalizer([low, high])?` for a reusable plan with owned state.
  Reject incorrect origins, sample widths and noninteger bin models.
* `HistogramView::explicit(keys, counts)?` borrows typed keys for
  `h.equalize_keys_into`. Compare and interpolate 64-bit keys exactly.
  Float64 histograms retain the statistical queries and binned replay.
* `h.equalize_bins_into` uses Float64 edges from explicit, uniform or
  consecutive integer coordinates. Compare generated coordinates directly,
  including exact edge ties. Do not materialize an edge array.
* The prepared dense path below accepts only the prefix and ranks as
  histogram state, so it remains callable after dropping counts.

1. Compute or estimate the histogram with the [histogram functions](statistics.md#histograms). The host supplies sorted map entries for sparse replay, or every original left edge and count for binned replay, including empty bins. Preserve binning metadata. Dense accumulation may return a sparse map.
2. Prepare once before the second sweep. For B > 0 UInt64 counts require B+1 prefix entries, prefix[0] = 0, prefix[i+1] = prefix[i]+counts[i], checked nonzero total. Zero B ranks. Counts and prefixes stay immutable, ranks are exclusive to one enumeration. Storage including counts is 24B+8 bytes plus keys or edges. Reuse the prefix and clear ranks on a fresh replay. Restart on cancellation. No image traversal during preparation.
3. Apply spans sequentially in logical order. Tiling must preserve that order, including across X splits. Fully checked calls validate state and domain in O(B). Prepared dense replay checks only the visited bins after constant-time preflight. For count c>0 and prefix p use mass p+rank+½ and increment rank modulo c. For zero counts require rank zero and use mass p. Compute scale=(high−low)/total and use Float64 FMA mass × scale + low, clamped to the domain. Use nearest-even saturation only at integer storage. This intentionally removes the dense Float32 rounding step, including in the Rust convenience Equalizer with explicit bounds. Counts and ranks remain exact above 2^53, though adjacent masses can then coincide in Float64.
4. Dense uses the full pixel domain, indexed from the type minimum. Keys and edges must be finite, strictly increasing with a finite extent. Map to the first and last coordinate. A singleton maps all finite samples to its coordinate. Preserve nonfinite source bits without advancing ranks. For bins, select the last left edge ≤ sample with clamped tails. For sparse keys, only exact matches consume ranks. Missing values interpolate linearly between the mapped masses p+c/2 of adjacent keys using Float64 FMA. Clamp outside samples to the nearest representative. Treat signed zeros as equal. Both searches are O(log B).

For [0,10] with counts [2,2] and input [0,5,0], sparse outputs [1.25,5,3.75], bins [1.25,3.75,1.25]. The binned UInt16 result is [1,4,1].

```fsharp
let prefix, rank = Array.zeroCreate<uint64> (counts.Length+1), Array.zeroCreate<uint64> counts.Length
Native.PrepareEqualization(ReadOnlySpan counts, prefix.AsSpan(), rank.AsSpan())
// For each ordered span in the second sweep
Native.EqualizeBinsInto(ReadOnlySpan pixels, ReadOnlySpan edges, ReadOnlySpan counts,
                        ReadOnlySpan prefix, rank.AsSpan(), output.AsSpan())
```

## Caller-owned random generator

Use `noise::RandomGenerator::new()` (also `Default`) or
`RandomGenerator::seeded(seed: u64)` in Rust. In .NET construct
`new RandomGenerator()` or `new RandomGenerator(ulong seed)`. Automatic
initialization chooses a simulation seed once per generator. No security
or uniqueness guarantee. Construction may initialize runtime randomness.
Applications borrow the generator and perform no heap allocation.

```rust
use chunkprocessing::noise::RandomGenerator;
let mut rng = RandomGenerator::new();
rng.add_poisson_into(&[1u16, 2], 3.0, &mut [0u16; 2])?;
```

All three distributions advance the same sequence by one position per
active sample on success, including pixels left unchanged by a salt and
pepper draw. Empty and identity operations consume nothing. Validate
parameters, lengths and capacity before mutation. Errors never advance
the generator. Discard output after a mid-call sampling failure. Allow
all 2⁶⁴ positions exactly once, then reject further draws with overflow.
Never wrap. No public mutable position or automatic reseeding per span.

The same seed, ordered samples, parameters and distribution calls reproduce
the same realization on a given build, including any consecutive subdivision
of a call. Separate workers own separate generators. Different scheduling
or traversal can change the realization while preserving its distribution.
Use distinct seeds or automatic initialization for independent workers.
Retain generated samples if overlapping windows must see identical values.
Reject concurrent use of one managed generator. Rust requires an exclusive
borrow. Math library differences can affect logarithms, cosine and Poisson
acceptance across platforms.

For explicitly indexed, out-of-order jobs use `RandomGenerator::seeded_at(seed,
first_sample)` or the existing .NET overloads taking `ulong seed, ulong
firstSample`. These follow the same sequence starting at the requested
position. This preserves StackProcessing's deterministic worker scheduling
option. The private synchronous C functions continue to take seed and
position values. The managed generator commits its position only after
a successful call. Neither a native handle nor a retained pointer is needed.

Use [Philox4x32-10](https://www.thesalmons.org/john/random123/papers/random123sc11.pdf) for simulation. Key words are seed low then high, counter words are index low, index high, per-sample block number starting at zero, distribution (0 replacement, 1 normal, 2 Poisson). Combine consecutive output words high first. Use the high 52 bits with a half-unit offset divided by 2^52 for two open-interval uniforms. Retry draws stay local to each sample.

* Require finite parameters even for identity calls. Nonpositive standard deviation, lambda or probability copies the input bitwise, including nonzero mean with zero deviation. Use Float64 arithmetic, nearest-even final integer saturation, NaN to integer zero. Preserve unchanged samples exactly.
* Normal adds mean + stddev × Z with an explicit FMA, Z from cosine Box–Muller. Salt and pepper replaces when the first uniform is below min(probability,1). Select pepper if the second is below ½, otherwise salt. Host chooses levels.
* Poisson adds an independent count with constant lambda. Use the product method below 10 and [Hörmann's PTRS](https://research.wu.ac.at/ws/portalfiles/portal/18953249/document.pdf) from 10 through 2^40. Reject larger rates to keep sub-unit proposal offsets well resolved in binary64. This replaces the old Gaussian approximation at 30. Evaluate the acceptance test in log space. No draw buffer or work proportional to large lambda.

Check continuous streams, seeded replay across consecutive splits, indexed replay in reverse order, independent generators, exhaustion, nonfinite values, invalid state and guards. Use deterministic seeds and 120,000 samples. Require mean error below six standard errors and sample variance within 4%. At lambda 30 check the third central moment against 30 with absolute tolerance 9 to distinguish the historical rounded Gaussian. Benchmark ordered spans, small and large lambda and allocation counts separately from CI.

## Prepared dense replay (issue #3)

Use `h.prepare_equalization(prefix,rank)` or
`Native.PrepareEqualization` once. It checks a positive non-overflowing
UInt64 sum, writes B+1 cumulative offsets and resets B ranks. B is 256
for UInt8/Int8 and 65,536 for UInt16/Int16. Keep that prefix immutable.
Counts are no longer needed. Each enumeration owns a fresh zeroed rank
array. Pass spans in logical order. No implicit reset between chunks.

Rust `HistogramView::equalize_prepared_dense_into(src,prefix,rank,dst)` and
.NET `Native.EqualizePreparedDenseInto(ReadOnlySpan<T> src, ReadOnlySpan<ulong>
prefix, Span<ulong> rank, Span<T> dst)` use the four dense pixel types.
Private C `cp_v1_equalize_prepared_dense_{u8,i8,u16,i16}` takes these four
pointers, each followed by its UInt64 element count. No Python replay
state is needed for the current whole-volume adapter.

Preflight all lengths, disjoint writable spans, prefix[0]=0 and total
prefix[B]>0, even for empty spans. Empty pixel buffers may be null.
For every sample use bin i = sample − minimum. Check start ≤ end ≤ total
at prefix[i..i+2]. Count c = end − start. If c=0 require rank=0 and
map mass=start. Otherwise require rank<c, use mass=Float64(start+rank)+0.5
and advance rank modulo c. Use the same Float64 FMA, clamp and ties-even
conversion as fully checked dense replay. No unchecked addition can wrap
even when total is UInt64.MaxValue. Example counts [2,0,...,1] with
UInt8 samples [0,0,0,1] give [42,128,42,170] and rank[0]=1.

Structural errors leave state and destination untouched. An invalid
accessed entry may be detected mid-call. Discard the destination and
replay state, restore the model and restart the enumeration. Never retry
from the failing span with partially advanced ranks. Unvisited corruption
cannot be diagnosed in O(samples). Use the existing fully checked API for
untrusted models. Preparation is O(B), application O(samples) with fixed
local storage. No heap allocation, retained pointers or internal scheduling.

Require bit-identical pixels and final ranks against checked replay for
all valid streams, including arbitrary partitions across 8192, sparse and
sampled counts, zero bins, extreme counts and signed endpoints. Verify
invalid entries, overlaps, untouched guards and allocation counts.
