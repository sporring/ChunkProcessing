# Int64 and UInt64 image samples

**Implemented for [issue #8](https://github.com/sporring/ChunkProcessing/issues/8), steps 1–3.**
See the [API guide](../../docs/API.md#64-bit-integer-images) and
[measurements and host trial](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/INTEGER64.md). The
[local issue record](../../notes/GITHUB_ISSUES.md) covers ordering, sparse
keys and conversion precision. The consumer handovers add nonzero
classification, point sampling and relabeling.

## Starting point before implementation

| Source reviewed | Observation | Consequence |
|---|---|---|
| ChunkProcessing `a6a1ef9` | [Threshold](../../crates/chunkprocessing/src/intensity/threshold.rs), [pair comparisons](../../crates/chunkprocessing/src/intensity/threshold.rs) and [median selection](../../crates/chunkprocessing/src/median/mod.rs) already accept Rust `i64` and `u64`. The image bindings cover a narrower set. | Reuse the generic kernels. Test boundary dispatch separately. |
| [Scalar](../../crates/chunkprocessing/src/types/scalar.rs), [windows](../../crates/chunkprocessing/src/types/window.rs) and [objects](../../crates/chunkprocessing/src/morphology/mod.rs) | `Scalar` requires `Into<f64>`. Window extrema need ordering. Labeling and EDT only test for zero. | Separate the minimum required capabilities. Keep `Scalar` and its existing callers working. |
| [StackProcessing audit](https://github.com/sporring/stackProcessing/blob/2786511c/docs/CHUNKPROCESSING_REMAINING.md) and local edits at `2786511c` | `src/Chunk/NativeKernels.fs` takes a Double threshold. `ChunkReplay.fs` uses typed dictionary lookups but forms representative values and interpolation coordinates in Double. The host still handles wide sparse and binned replay. | Preserve typed levels and keys end to end. Already rounded arguments cannot be recovered in Rust. |
| [qim3d handover](https://github.com/sporring/qim3d/blob/54d080c/docs/CHUNKPROCESSING_REMAINING.md) at `54d080c` | The earlier 101-test audit on `07874bc` observed eight Int64 linear slice calls and one Int64 labeling call falling back to SciPy. `_spatial.py` uses a shared volume eligibility check. | Prioritize these two paths for qim3d. Coordinate changes to the host guard separately. These counts describe the audited subset only. |

## Implemented coverage

| Step | Scope | Rust | Python | .NET |
|---|---|---|---|---|
| 1 | Threshold, minimum, maximum, median | Spans or windows | Dense arrays | Spans, volumes and independent planes |
| 1 | Pairwise comparison | Spans | Use NumPy | Spans |
| 1 | Nonzero labeling and Euclidean distance | Full domain | YX and ZYX | Keep host streaming labels |
| 2 | Coordinate sampling | Dense points, nearest then linear | YX and ZYX | Keep existing geometry |
| 3 | Exact sparse keys and ordered replay | Typed spans | No ordered replay requested | Typed spans |
| Later | Explicit relabeling, conversions, statistics and weighted operations | Gate each separately | Keep existing dispatch | Keep existing host paths |

Use matching native and language bindings. A 64-bit image leaves the
maximum component count, histogram counter width and identifier
representation unchanged.

## Shared contract

T means exactly one of `i64` / `np.int64` / `long` and
`u64` / `np.uint64` / `ulong`. All pixel inputs, typed levels, keys and
same-type results in a call use the same T. No promotion or mixed signed
comparison. R and W below mean `ReadOnlySpan<T>` and `Span<T>` in .NET,
`&[T]` and `&mut [T]` in Rust. The Rust names below are in
`chunkprocessing`. .NET methods on `Native` return void. Python functions
return the supplied output except for the label count.

* Borrow aligned, native-endian, X-fastest active storage. Read-only inputs
  can share memory. Require every writable range to be exclusive and
  disjoint from all other ranges, including workspace. Validate shapes,
  products, byte counts, typed arguments, mode, capacity and overlap before
  writes. Reject misaligned addresses, short tails and incompatible types.
  Preserve untouched capacity. Report errors through the existing
  [binding contract](../bindings.md). Discard outputs and any advancing
  state after an execution failure.
* Execute synchronously on the calling thread. No allocation in the native
  application, retained addresses, converted image, temporary mask or
  per-voxel interop. The host controls storage and work scheduling. Python
  can allocate documented scratch if omitted. A sample occupies eight
  bytes. Masks occupy one byte per sample. All workspace lengths below
  count elements unless stated otherwise.
* Python uses the existing [whole-array rules](../python.md). The private
  adapter takes `lib` first. Require C-contiguous arrays and accept read-only
  sources. StackProcessing supplies exact active spans, retaining each pool
  owner for the call. Rust windows use the existing global region, dense,
  singleton, slab and grid rules. Never treat a partition seam as a border.
* Use an explicit per-operation list in [the generator](../../bindings/generate_scalar.py)
  and [the Python adapter](../../bindings/python/_native.py). The current
  `u64` entry also describes counts and seeds. Adding pixel support there
  indiscriminately would expose unsupported arithmetic. Keep existing
  signatures and symbols. For new private C symbols below substitute
  `i64` or `u64` for T, use `int64_t` or `uint64_t` for pixels and levels,
  and preserve the matching narrow function's parameter order, flags,
  pointer and UInt64 element count pairs. Never use platform C `long`.
* In qim3d, check operation, dtype, order, mode and layout before dispatch.
  Keep unsupported combinations on the original path in auto mode.
  Require mode must report them. Never retry after native execution starts.
  No runtime operation discovery or new general-purpose cast operation.

## 1. Exact comparisons and selection

### Threshold and pairwise comparisons

| Rust | Python | .NET |
|---|---|---|
| `threshold_into(src, level, comparison, dst)` or `threshold_windowed_into(window, level, comparison, dst)` | `threshold_into(src, level, out)` | `ThresholdInto(R src, T level, Span<byte> dst)` |
| `intensity::compare_into(a, b, op, dst)` | Existing NumPy comparisons | `CompareInto(Relation op, R a, R b, Span<byte> dst)` |

Use `cp_v1_threshold_array_T` and `cp_v1_compare_T`. One pass, no halo or
scratch. Equal-length active spans of 1–4D images, empty spans allowed.
Windows emit just the requested region. Compare directly with signed or
unsigned integer operations for all six relations. Python uses strict
`>` into Boolean storage and .NET uses inclusive `>=` into UInt8. Write
canonical 0 or 1 directly. Rust selects `Comparison` explicitly.

Accept Python or NumPy integer thresholds in range. Reject floating
levels, Boolean levels and out-of-range integers for these overloads
before narrowing. A host receiving a real-valued threshold must resolve
its own comparison contract first. In particular a Double DSL literal
for `2^53 + 1` has already lost the low bit. Use a typed host route for
exact thresholds. Do not silently clamp an out-of-range level to a valid
pixel when that changes the predicate.

For example, the following Python call distinguishes two
adjacent values that have the same Float64 representation.

```python
import numpy as np
import chunkprocessing as cp

level = 2**53
src = np.array([level, level + 1], dtype=np.uint64)
out = np.empty(src.shape, dtype=np.bool_)
cp.threshold_into(src, level, out)
assert out.tolist() == [False, True]
```

In Rust set `let shape = Shape::new([2])?;` and use `threshold_into(View::new(&src, shape)?, level, Comparison::Greater, ViewMut::new(&mut out, shape)?)`
with UInt64 samples and a UInt8 output. On the same data the inclusive
.NET call `Native.ThresholdInto(src, level, dst)` writes [1,1].

### Extrema and median

| Rust | Python | .NET |
|---|---|---|
| `minimum_windowed_into(window, axes, dst)`, `maximum_windowed_into(window, axes, dst)` | `minimum_into(src, out)`, `maximum_into(src, out)` | `MinimumInto(Shape3 shape, R src, W dst)`, `MaximumInto(Shape3 shape, R src, W dst)` |
| `median::median_with_boundary_windowed_into(window, radius, boundary, scratch, dst)` | `median_into(src, radius, out, *, boundary="zero", scratch=None)` | `MedianInto(Shape3 shape, R src, uint radius, W dst, W scratch, Boundary boundary = Boundary.Zero)` |
| `median::median_plane_into(src, z, radius, scratch, dst)` | Whole arrays only | `MedianPlaneInto(Shape3 shape, ulong z, ReadOnlySpan<Plane> src, uint radius, W dst, W scratch[, Span<byte> planeWorkspace])` |

Use `cp_v1_{minimum,maximum,median}_volume_T` and `cp_v1_median_T` for
one output plane. Keep dense bindings ZYX. Rust extrema select axes in
1–4D. Borrow one sample each side of every selected axis. Use reflected
physical edges, the existing separable passes and exact T storage in the
destination between passes. No separate image scratch. A small ordering
trait can supply min, max and identity storage while retaining floating
total order and Boolean canonicalization for existing callers.

For .NET windows mirror the existing UInt16 maximum signature for both
`MinimumPlaneInto` and `MaximumPlaneInto`. Pass `ulong depth, ulong height,
ulong width, ulong z, ReadOnlySpan<Plane> planes, W dst` in that order.
Use `cp_v1_minimum_T` and `cp_v1_maximum_T`. Borrow z−1 through z+1
clipped to the domain, with one active XY plane per descriptor. Use at
most three descriptors and pins on the stack. Write exactly H×W values.
Compare each plane against the corresponding dense result, including
true singleton depth and the leading and trailing planes of a deep stack.

For [median](median.md), select directly in T with one neighborhood per
output. Radius r applies only to nonsingleton axes of the **logical**
ZYX shape. Borrow the clipped radius on those axes. Use numeric zero
outside by default, reflection when selected. Keep the private qim3d
adapter's reflected default. Rent `(2r+1)^k` T elements for k active
axes using `median_scratch_len_for`. A radius of one in 3D needs 216 bytes.
Use `MedianRequirementsFor` and the existing descriptor budget for
independently allocated planes. No mixed output or general footprint
support is implied. For a 1×1×2 input [4,9] the first median is 4 with
either mode and the last is 4 with zero exterior or 9 with reflection.

### Nonzero classification

* Rust `morphology::label_windowed_into(window, connectivity, parents, dst)` and
  Python `label_into(src, connectivity, labels, parents)` return the
  component count. Use `cp_v1_label_T`. Classify `x != 0` in T, irrespective
  of sign or magnitude. Touching different nonzero values are connected.
  Preserve first-occurrence compact labels, zero background and the
  union and compaction passes over the complete domain. Connectivity
  1/2 selects 4/8 in YX and 1/2/3 selects 6/18/26 in ZYX.
* For N pixels Python still uses Int32 labels below `2^31 − 2` samples,
  otherwise Intp. Use unsigned parents of the corresponding width,
  `ceil(N/2)+1` entries from `label_workspace_len`. Reuse label storage.
  Check provisional capacity independently. Rust's current
  `morphology::label_workspace_len` checks UInt32 capacity. Keep its limit
  explicit when using the wider `usize` label path. A wider input warrants
  no automatic growth of the label or parent buffers.
* Rust `morphology::edt_into(src, line, distances)` and Python
  `edt_into(mask, distances, work=None)` use `cp_v1_edt_T`. Test zero
  directly and initialize the caller's Float64 squared-distance image.
  Transform each nonsingleton axis and take the square root in place.
  Scratch is three Float64 values per position on the longest axis.
  Preserve the [unit-grid and no-site rules](dense-spatial.md#global-zyx-operations),
  including the virtual site at (−1,0) in YX or (−1,0,0) in ZYX.
* Keep the existing YX object embedding (H,W,1). Rust labeling may
  borrow a partitioned window covering the complete domain. EDT requires
  a dense source. Independent per-chunk labels or distances are invalid.
  Leave StackProcessing's streaming equivalences, SAUF label width and
  object ID allocation unchanged.

For example, a 512³ UInt64 input occupies 1 GiB. Reading it directly
avoids a 128 MiB byte mask. Labeling still requires 512 MiB of Int32
output and 256 MiB plus four bytes of UInt32 parents. The separate EDT
call uses 1 GiB of Float64 output and 12 KiB of scratch. These figures
are active buffer sizes and exclude allocator capacity.

## 2. Point sampling

Extend Python `sample_into(src, coords, order, mode, cval, out, *, prefilter=False, work=None)`.
Use `cp_v1_sample_T` with the existing points operation (3) and matching
T output. Use `resampling::resample_into(src, points, options, dst)`
or `resample_strided_into(src, shape, strides, points, options, dst)`
for all supported sample types. Dense sampling takes matching pixel types
in `View<T, 3>` and `ViewMut<T, 3>`. Strided sampling takes a flat source
slice, `Shape<3>` and element strides with the same destination view type.
For i64 and u64 both forms use `Mapping::Points` and `resampling::Options`.
Reject every other mapping up front. Keep the existing general
`resample_into` behavior for the eight scalar types.

* Use dense YX or ZYX input and nonempty output of rank 1–3. Supply one
  finite Float64 coordinate array per input axis, each matching the
  output shape and disjoint from the destination. A stacked leading
  coordinate axis is allowed. YX uses an absent leading Z coordinate.
  Allow splitting the coordinate arrays and output together. Each call
  sees the same complete source. No padded volume, prefilter, generated
  coordinates or caller scratch. Validate coordinates before writing.
* Begin with `boundary="constant"` and `cval=0`. If **any** coordinate is
  outside [0,n−1], return zero for the point, even at −0.01. Then add
  `boundary="nearest"` with `cval=0` by clamping each coordinate to that
  interval before integer indexing. Return the edge sample at −0.01.
  Reject grid-constant, other fills, splines and prefiltering for T.
* Order 0 selects the nearer center, taking the larger index on an exact
  half. Compare the fraction with ½ directly so the Float64 predecessor
  of ½ selects index zero. Preserve every selected bit. For order 1,
  return the original sample at an exact knot. Skip zero-weight taps.
  At most four neighbors in YX and eight in ZYX are needed per point.
* For order 1 use the mathematical multilinear interpolant at the exact
  binary64 coordinates. For each axis with fraction f use weights
  (1−f, f). Sum each integer sample times the product of its weights.
  Round once, nearest with half ties **away from zero**, then saturate
  to T. This follows the [sampling store rule](dense-spatial.md#sampling).
  Never round between axes. This is interpolation of intensities. Use
  order 0 to preserve categorical labels and identifiers.
* **Implementation bound.** Exact dyadic weights need at most
  1,074 fractional bits per axis, including subnormals. A weighted sum
  shifted by the type minimum is nonnegative and below 2^64. With a
  common power-of-two denominator, at most 64 + 3 × 1,074 = 3,286 bits
  hold its numerator. Restore the signed offset before deciding ties.
  This bounds one accumulator at 52 UInt64 words, independent of image
  size. The [kernel](../../crates/chunkprocessing/src/resampling/integer64.rs)
  uses 2, 4 or 52 words per accumulator for fractional lengths up to 64,
  192 or 3,222 bits respectively. At most eight taps are live. The 52-word
  path has a separate stack frame.
* For two or three active axes, subtract an integer corner in Int128.
  When all differences are at most 2³² in absolute value, those differences
  are exact in Float64. Linear interpolation of differences uses at most
  three rounded operations per axis, each with absolute error at most
  2⁻¹⁹ since intermediate magnitudes stay below 2³⁴. Convex interpolation
  propagates at most the larger incoming error. The bound after three
  axes is less than 2⁻¹⁵. Accept the rounded difference only if it is
  farther than this bound from either half tie. Add it to the original
  integer corner in Int128. All other cases use exact dyadic arithmetic.

## 3. Sparse integer keys and replay

Keep histogram construction, key ownership, sorting and scheduling in
StackProcessing. Supply strictly increasing T keys, one per populated
or explicitly retained bin. Preserve zero-count entries. No table
indexed by the full T domain. Continue to route binned models separately.

Use `intensity::equalize_keys_into(src, keys, counts, prefix, rank, dst)`
with the same argument order as `Native.EqualizeKeysInto(R src, R keys,
ReadOnlySpan<ulong> counts, ReadOnlySpan<ulong> prefix, Span<ulong> rank,
W dst)` and `cp_v1_equalize_keys_T`. Preserve the existing generic Rust
calls for narrower types. Keep [ordered replay](equalization-noise.md#ordered-replay)
validation and rank cycling. With B keys and N samples, one fully checked
call costs O(B + N log B). Retain 32B + 8 bytes for the four model arrays
including the keys, plus constant internal arithmetic workspace. Prepare
with `PrepareEqualization` once. Preserve rank state between calls and
start each enumeration at zero.

For these two overloads only, specify exact integer output as follows.

1. Let L and H be the extreme keys and C the positive UInt64 total. Locate
   each input with integer binary search. Promote before subtracting.
   Use signed 128-bit differences or an equivalent unsigned offset.
2. At an exact match with prefix p, count c and rank j, use doubled mass
   M = 2(p+j)+1 for c > 0 and advance j modulo c. For c = 0 use M = 2p
   and leave rank at zero. Only exact matches consume ranks.
3. For a missing input use representative doubled masses 2p+c. Clamp to
   the first or last representative outside the domain. Between keys a,b
   use M = ((b−x) Mₐ + (x−a) Mᵦ)/(b−a). A singleton maps to its only key.
4. Compute L + (H−L) M/(2C) as an exact rational. Round the **final**
   signed result to nearest even and clamp to [L,H]. A doubled mass needs
   up to 65 bits. The interpolated mass numerator can need 129 bits and
   multiplying by H−L can need 193. Use checked UInt128 arithmetic and fall back to
   [four UInt64 words](../../crates/chunkprocessing/src/intensity/integer64.rs)
   if a product or sum overflows. Avoid
   rounding the offset before adding an odd L. This intentionally removes
   collisions and midpoint errors caused by Double coordinates and masses
   in wide replay. It leaves the existing narrower replay rules intact.

On invalid model, prefix overflow, rank or overlap, reject before mutation.
After an unexpected mid-call failure discard output and ranks and restart
from a validated model. Never reuse the prepared **dense** histogram
path for a 64-bit pixel domain.

## Further type decisions

These are gates for later work, outside the initial overloads.

| Operation | Required decision before exposure |
|---|---|
| Relabeling | Distinguish applying a supplied ID map from generating more components. For the former use exact sorted typed pairs, checked destination range, a defined missing-key policy and explicit treatment of background. Keep streaming joins in the host. |
| Casts | Require exact integer clamping, including negative to unsigned and UInt64 to signed. Convert integers directly to the target floating width with nearest-even rounding. For float to integer retain nearest-even saturation, infinities to endpoints and NaN to zero. Test the direct-rounding witnesses below before enabling any pair. No general Python dtype conversion. |
| Statistics, projections and covariance | Keep integer extrema exact. Existing Double extrema fields cannot represent both adjacent keys above 2^53. Bound partial sums, squared sums, cancellation and merges separately. A UInt64 count times a squared UInt64 sample can require 192 bits. |
| Histogram thresholds, binned replay and stretch | Existing Float64 keys, left edges and level parameters need an explicit precision policy. Exact key replay does not grant exact quantiles, Otsu or arbitrary floating bin edges. |
| Arithmetic, noise, convolution, Gaussian, derivatives and morphology with heights | Specify intermediate width, signedness, overflow, saturation, rounding points and any allowed precision loss for each kernel. Preserve current host fallbacks. |
| Other sampling and rank kernels | Keep zoom, affine, splines, arbitrary footprints and mixed destinations outside this subset until their own parameter combinations and memory bounds are tested. |

## Independent acceptance

Use exact integer equality for samples, masks, labels and rank state.
For EDT compare against exhaustive nearest-zero distances with absolute
plus relative tolerance 2×10⁻¹², requiring exact zero at sites. Generate
high-precision expectations with
integer arithmetic or exact rationals from the supplied coordinate bits.
SciPy and the F# implementation are comparisons. Record any differences.

Let B = 2^53, S = −2^63, H = 2^63−1 and U = 2^64−1.

| Case | Expected |
|---|---|
| [B, B+1, B+2] at level B+1 | Strict [0,0,1], inclusive [0,1,1]. Compare [B,B+1] to [B+1,B] under all six relations. Repeat around −B and both signed and unsigned endpoints. |
| Shape (1,1,3), samples [B+1,B,B+2] | Reflected min [B,B,B], max [B+1,B+2,B+2], median [B+1,B+1,B+2]. A singleton [U] remains [U]. |
| Nonzero bridge [[S,0,H],[−1,B+1,0]] | 4-connectivity gives [[1,0,2],[1,1,0]]. With 8-connectivity every foreground pixel has ID 1. Replace nonzero entries with U for unsigned. |
| Late bridge [[1,0,1],[1,1,1]] | One final ID under 4-connectivity. EDT at the bottom corners is √2. Include empty foreground, no zero site, 3D edges and corners. |
| Order 0 at indices 0, ½ and 1 in [U−1,U] | [U−1,U,U]. Preserve the exact knots with order 1 too. |
| Linear midpoint of [B,B+1], [−B−1,−B], [S,H] | B+1, −B−1 and −1 respectively. At (y,x) = (2^−1074,½) on [[0,1],[0,0]] the exact value is just below ½, giving 0. |
| Sparse keys [B,B+1], counts [2,2], samples [B+1,B,B+1] | Outputs [B+1,B,B+1], final ranks [1,0]. A lookup through Float64 would consume the wrong rank. |
| Sparse keys [B,B+4], counts [1,1], samples [B,B+2,B+4] | [B+1,B+2,B+3]. Also test signed extremes, odd L, singleton, gaps, count zero, total U and total overflow. |
| Float32 witness V = 2^62 + 2^38 + 1 | Direct conversion gives 2^62 + 2^39. Via Float64 gives 2^62. Negate both for −V. For UInt64 use 2^63 + 2^39 + 1, which rounds directly to 2^63 + 2^40. |

The ordering collision and direct Float32 witnesses were checked on
macOS arm64 with NumPy 2.5.5 and Rust 1.100.1 respectively. A separate
probe of the existing generic Rust threshold, pair comparison and median
calls passed for both types around 2^53 and at the signed endpoints and
unsigned maximum. See [Rust](../../crates/chunkprocessing/tests/integer64.rs),
[Python](../../bindings/python/test_integer64.py) and
[.NET](../../bindings/dotnet/integer64.fsx) for the corresponding checks.

### Integration and release checks

* Add red tests per step before changing Rust or the bindings. Share
  reviewed exact cases across languages. Verify typed ABI parameters,
  returned addresses, alias rejection, short workspace, oversized pools,
  unchanged inputs, sentinels, empty pointwise spans and unsupported
  dtype pairs. Verify Float32 rounding at the bit level on each platform.
* For splittable operations change both storage and output splits,
  including singleton slabs, seams, odd final blocks and halos spanning
  allocations. Preserve logical order during replay. Test sparse
  partitions with nonzero starting ranks. Reject missing global coverage.
* For qim3d use the unchanged 10³ Int64 ramp x+10y+100z, the seeded
  5×8 oblique slice and the segmentation fixture. Repeat the
  [101-test selection](https://github.com/sporring/qim3d/blob/54d080c/docs/CHUNKPROCESSING_REMAINING.md)
  in auto and require modes after host integration. Report direct SciPy
  fallbacks by caller and dtype. Verify unchanged layouts and destination
  identity. No promise of blanket SciPy removal follows from this subset.
* Separately benchmark single-worker release builds on 64², 256², 512²
  and larger active planes, odd tails, 3D volumes and repeated small
  slices. Check all outputs first. Report first call, warm-ups, median
  throughput, live bytes, allocations and native scratch. Compare NumPy
  and current host paths. Include low-range and full-width data, exact
  knots, adversarial ties and both sparse and dense populations. Avoid
  a full-image range scan just to dispatch a kernel.
