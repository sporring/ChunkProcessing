# Statistics, distributions and correction

**Status** — Draft from StackCore, StackChunk, StackBias, StackIO, ChunkFunctions (K) and the [public API](../stackprocessing.md). See the [common rules](../README.md#family-specifications). The original F# probes cover Otsu, moments and quantiles. The [ordered reduction bindings](reduction-bindings.md) have [separate stage comparisons](../../reference/README.md#axis-and-pointwise-compatibility).

## Statistics and projection

Reduce the valid samples exactly once, excluding overlap and pool tails. StackProcessing computeStats merges count (u64), min, max, sum, mean, variance and standard deviation. Preserve f64 accumulation and **sample variance**. For states with counts a,b and means u,v, combine centered sums of squares by adding the two sums and (v−u)²ab/(a+b). Divide by n−1 for n>1 and return zero variance for a singleton. An empty partial is the identity. K 1374 uses ±infinity for empty extrema. Freeze the final empty-stream behavior separately.

StackChunk 1763 delegates sum and prod to sequential folds in the sample type with identities zero and one. minMax and getMinMax start from the first value, update on strict comparisons and reject empty spans. For [2,3,4] expect 9, 24 and (2,4). Keep constant accumulator storage. Check typed overflow, floating order and NaNs at both ends before parallelizing.

For [0,2,4] expect count 3, sum 6, mean 2, sample variance 4. Split after each sample and compare merged results. qim3d features.mean_std_intensity selects **positive** intensities after preparation and optional masking. With [2,4] selected, NumPy's population standard deviation is 1. Preserve empty-selection warnings and NaNs. Keep list-based stats and histogram wrappers in StackCore distinct from image reducers.

Sum projection reduces depth-one slices in source order into one XY f32 accumulator. Reject varying plane sizes or unsupported transforms. StackChunk 1953 accepts identity, absolute, square, sqrt(abs(x)) and log(1+abs(x)) plus normalized aliases. Check [−3,4] at one pixel → 1, 7 or 25 for the first three transforms. Budget one accumulator per output tile plus emission storage.

## Histograms

### Counting the samples of a Rust view

For any 1D–4D `View<T, D>`, count the active pixels once in logical row
order, regardless of origin. Skip gaps between rows, planes or volumes and
ignore trailing capacity. A positioned view includes everything within its
own shape, so callers should exclude overlapping halos. Use a single borrowed
span when contiguous and one borrowed X row at a time otherwise. No copies,
heap storage or caller scratch are required beyond the output bins.

* `view.histogram_into(&mut bins)` replaces the counts with one UInt64
  bin per representable value in ascending order. Supply exactly 256 bins
  for UInt8 or Int8 and 65,536 for UInt16 or Int16.
* `view.binned_into(edges, &mut bins)` accepts samples convertible to
  Float64. Supply one finite, strictly increasing left edge per counter.
  Ignore nonfinite samples. Include the lower tail in the first bin and
  the upper tail in the last bin.
* `view.accumulate_histogram_into(&mut bins)` and
  `view.accumulate_binned_into(edges, &mut bins)` add to the existing
  counts with checked addition. Discard partial counts on overflow.

Check lengths and edges before changing any counts. Only the internal binding adapter accepts empty spans. For example, a 2×3
view containing rows [0,1,1] and [2,1,2] produces counts [1,3,2] followed
by zeros, even if the buffer contains extra values after each row.

| Route | Counts and validation |
|---|---|
| Sparse exact | Keep ordered typed keys and u64 counts. Storage grows with distinct keys. Bound it or decline before dispatch. Pin nonfinite key ordering separately. |
| Dense | For u8/i8 and u16/i16 use 256 or 65,536 u64 bins, offset signed values by the type minimum. Budget 2 KiB or 512 KiB per worker plus the merge target. |
| Left edges | Require finite strictly increasing nonempty edges. Skip nonfinite samples. Select the greatest left edge ≤ value, clamping underflow to bin zero and overflow to the last bin. |
| Fixed bins | Require B > 0. For one bin use the first edge. Otherwise generate B left edges from first through last using step (last−first)/(B−1). Apply left-edge validation. |

Preserve binning metadata, key order and key/count correspondence through histogram2pairs, histogramCounts and pairs2floats. Merge only identical domains. Check count overflow. For edges [0,5,10], samples [−1,0,4,5,10,20] give [3,1,2]. Check empty partials, zero bins, edge equality, signed extremes and conversion above 2⁵³. Python threshold estimation owns its histogram conventions.

## Sampling, quantiles and equalization

- **Estimate.** API 329 defaults to DKWAndHoldout, confidence 0.95 and target error 0.02. Retain the requested maximum slices, selected indices, stopping condition, error fields and estimated histogram. histogramEstimateMap extracts the histogram. Freeze slice selection and stopping traces on the pinned client. Keep scheduling and file access in the wrapper. Budget the running and holdout counts separately. qim3d coarseness strides samples within axes and can select a different population.
- **Quantiles.** Ignore zero counts, sort by numeric value and preserve query order. Reject empty mass, nonfinite probabilities and values outside [0,1]. For each q choose the first cumulative count ≥ max(1,ceil(qN)). The checked histogram {0:3,10:3} gives [0,0,10] for q = [0,½,1]. Preserve signed dense bin coordinates. State is proportional to occupied keys or bins.
- **Equalization is order dependent.** K 3862–4120 stores a per-bin occurrence counter. For a populated bin with count c, preceding mass p and zero-based occurrence j, use minimum + (p + j mod c + ½) × scale. Scale is the selected output range divided by total mass. Preserve each model's domain and conversion. Empty dense/edge bins use the CDF endpoint. Absent finite exact keys interpolate representative values. Reject zero total. Check repeated identical samples across a plane seam, absent keys, signed data and a constant exact histogram. Compare the second occurrence against the first. A simple value lookup loses the rank.

For equalization, read or compute the histogram, then revisit the source in reference order. Keep counts, prefixes and seen counters across calls in one job. For parallel execution require per-bin exclusive prefixes in that same order. Budget O(bins) per state. The [ordered replay contract](equalization-noise.md) requires fresh rank state per enumeration and exposes three separate numerical mappings.

## Borrowed histogram estimators

Rust `statistics::HistogramView::new(bins: Bins<'a>, counts: &'a [u64])`
returns a checked, copyable view. Constructors below take the same borrowed
counts last. The view caches the checked positive UInt64 total. Counts
remain immutable for the borrow. No sorting, copies, heap storage, retained
pointers across foreign calls or pixel traversal. Dispatch on the coordinate
representation outside the bin loops. Construction and each query take
O(bins) time with constant auxiliary space.

| Rust constructor | Bins variant | Coordinate of bin i |
|---|---|---|
| `integer(first: i64, counts)` | `Integer { first }` | first + i, restricted to [−2⁵³, 2⁵³] so consecutive integers remain exact in Float64 |
| `uniform(first: f64, step: f64, counts)` | `Uniform { first, step }` | Float64 `first + (i as f64) * step`, separate rounding, positive finite step |
| `explicit(keys: &[f64], counts)` | `Explicit(keys)` | keys[i], one per count including zero bins |

All coordinates must be finite and strictly increasing, including after
rounding. Use the actual representatives (e.g. left edges), with no implicit
half-bin offset. Reject unequal lengths (Buffer), empty coordinates or
invalid order/spacing (Kernel), all-zero counts (Extent), out-of-domain
integer coordinates and total overflow (Overflow). The view does not
convert sparse Int64/UInt64 keys. Preserve exact integer replay separately.

`hist.otsu_threshold()?`, `hist.moments_threshold()?` and `hist.quantile(q)?` return Float64.
Use the threshold and quantile rules here, preserve the order of sums,
ignore empty bins and return the key for one occupied bin. Reject nonfinite
threshold arithmetic on extreme coordinates (Overflow). For even mass,
q = 0.5 selects the lower median. Compute this rank as UInt64 ceil(N/2)
even for N > 2⁵³, and use N directly at q = 1. Other probabilities
retain Float64 multiplication before rounding the rank up and clamping
to [1,N]. This query is for existing histograms.
Keep sample selection and local median filters independent.
`hist.prepare_equalization(prefix, rank)?` uses the validated counts to
initialize caller-owned prefix and rank buffers. Choose a [replay method](equalization-noise.md#ordered-replay) on the same view.

.NET `HistogramView.Integer(long first, ReadOnlySpan<ulong> counts)`,
`Uniform(double first, double step, counts)` and
`Explicit(ReadOnlySpan<double> keys, counts)` are stack-only descriptors.
Call `Native.OtsuThreshold(hist)`, `Native.MomentsThreshold(hist)` or `Native.Quantile(hist, q)`.
Pin only during the call. Revalidate each time because the backing memory
can change between calls. No concurrent mutation is permitted.
The private `cp_v1_histogram_estimate` accepts coordinate kind 0/1/2
(integer/uniform/explicit), signed origin, uniform origin and step,
optional key and required count spans, estimator 0/1/2 (Otsu/moments/quantile),
q and one disjoint result. On error leave the result untouched.
Test equivalence across representations, saturation of the count domain,
ties, sparse gaps, signed offsets, validation failures, guard storage and
allocation-free calls. Compare against the previous explicit-key Rust
implementation on identical histograms before adoption.

## Threshold estimation

Take a histogram or estimate and return a scalar f64. Keep this separate from [applying a level](threshold.md).

**StackProcessing.** API 529–589 filters zero counts, orders keys numerically and maximizes background count × foreground count × squared mean difference. Retain the first winning nonempty split and return the midpoint of adjacent keys. Empty input fails. One occupied value returns that value. For moments, follow API 354–491 using normalized first through third raw moments. Solve the two-level moment equations, clamp the lower mass fraction into [0,1] and find its first cumulative crossing. Return the midpoint with the next key where available. Use the mean on near-zero denominators (absolute value below 10⁻¹²) or negative discriminant. Pin zero-count handling for each overload. Both need ordered bins plus constant running state.

**Measured conflict.** The [F# checker](../../reference/stackprocessing/filters.fsx) returns 5 for Otsu and moments with three zeros and three tens. [qim3d](../../reference/qim3d/filters.py) returns 0 for Otsu. A constant 7 returns 7 in F# Otsu and raises ValueError in Python. Never substitute one threshold just because two resulting masks agree. Preserve the Python float, case-insensitive method, coarseness validation, constant check after subsampling and selection among Otsu, isodata, Li, mean, minimum, triangle and Yen. Keep these scikit-image routes until independently matched.

## Covariance and PCA

StackChunk 753–1025 distinguishes three results.

1. For f64 vectors with C ≥ 2, pca emits a singleton vector of eigenvalues followed by one singleton vector per eigenvector. Budget O(C²) accumulator and eigensolver state. Preserve grouping and component count.
2. **pcaFloat32 aliases covarianceMatrix** at API 292. Three aligned f32 planes per sample reduce to a 3 × 3 row-major matrix. Use population covariance E[xy]−E[x]E[y]. Reject empty sequences, wrong component count or shape mismatch. For (0,0,0) and (2,0,0) expect diag(1,0,0).
3. Validate square matrix dimensions and element count for the matrix eigenbasis and eigenvalues. Preserve eigenvector rows and establish ordering and signs against TinyLinAlg. projectVectorBasis applies each row of a 3 × 3 f32-converted basis directly to the three components. Check a cyclic permutation on [1,2,3]. Learning the basis and projecting the original data requires replay or storage.

qim3d's [local structure tensor](filters.md#structure-tensor-and-eigenvectors) has a distinct population at every voxel. It cannot consume a single global covariance as a replacement.

## Polynomial bias

StackBias fits all monomials of total degree ≤ d for nonnegative d. Normalize each index to [−1,1] using the original extent, with singleton coordinates zero. Preserve term order, coefficients, depth and original slice indices. A nonzero u8 mask selects fit samples. Correction subtracts the fitted field and returns f32. Masked-out samples pass through converted to f32. Check matching mask indices and XY shape, source depth, out-of-range indices, negative orders and singular fits. A constant 7 fitted at order zero should yield zero residual on selected pixels. Test a delayed crop whose global Z index is nonzero.

The source can collect planes to infer depth. For a bounded version supply depth first, accumulate normal equations for P = (d+1)(d+2)(d+3)/6 terms, budget O(P²) plus coordinate powers, then revisit the input to correct it. Reject infeasible work before collecting data. The serial 2D f32/f64 correction fits per section and needs separate coefficient tests. No matching public qim3d operation was located.

## Histogram moments (Rust development API)

For occupied representative x with count c and total N,
`hist.moment(order: u32, center: f64) -> Result<f64>` returns
Σ c (x − center)^order / N. A finite center of zero gives raw moments.
The zeroth moment is one, including when x equals the center.
`hist.central_moment(order)` uses the histogram mean, retaining small
differences when even the mean itself rounds to a bin coordinate.
`hist.standardized_moment(order)` divides deviations by the population
standard deviation before raising them to the requested power.

On a `HistogramView`, call `hist.mean()`, `hist.var()`, `hist.std()`,
`hist.skew()` and `hist.kurt()` to obtain the first raw moment,
population variance μ₂, its square root, μ₃/μ₂^(3/2) and Pearson
kurtosis μ₄/μ₂² respectively. Each method returns `Result<f64>`.
Use the total count N as the denominator and keep the fourth
standardized moment without subtracting three. The streaming
`Statistics::variance` keeps its sample denominator N−1.
A point mass has zero variance and standard deviation. Standardization requires positive spread
and returns Kernel on a point mass. Reject nonfinite centers with Kernel
and nonfinite arithmetic with Overflow. Use Float64, constant state, no
expanded sample array and no heap. Test counts [3,0,1] at [0,1,2], exact
integer bins near 2⁵³, sparse bins, extreme scales and zero mass handling.
Use 1e−12 relative or absolute tolerance on ordinary hand calculations.
