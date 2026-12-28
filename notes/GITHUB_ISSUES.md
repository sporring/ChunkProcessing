# ChunkProcessing issues

Reviewed against ChunkProcessing `5ea1ad3`, qim3d `d2d9cc0` and StackProcessing `32760545` with local handovers. The maintainer filed issues 1–9 on GitHub. These descriptions preserve the original scope.

Issues #4–6 are closed. [#9](https://github.com/sporring/ChunkProcessing/issues/9) tracks the remaining NumPy view support.

## [Evaluate Float64 arithmetic for Int32 and Float32 convolution](https://github.com/sporring/ChunkProcessing/issues/1)

```markdown
Fixed and axis plane calls convert inputs to Float32 before the first FMA. An Int32 input of 16,777,217 with the single coefficient 1 becomes 16,777,216. Float32 inputs have a separate concern, accumulation error under cancellation. Dense integer correlation and reflected Gaussian already accumulate in Float64.

- [ ] Compare an explicit Float64 path with the existing ordered Float32 path. Decide coefficient, per-pass and destination precision separately. Keep the current contract until reviewed.
- [ ] Test both signs near 2²⁴, Int32 limits, half ties, cancellation, clipped support and split planes against independent oracles.
- [ ] Benchmark throughput and scratch on ARM64 and x86-64. Borrow inputs directly and avoid conversion images.

See [numerical rules](https://github.com/sporring/ChunkProcessing/blob/5ea1ad3/spec/numerics.md) and [wide correlation](https://github.com/sporring/ChunkProcessing/blob/5ea1ad3/benchmarks/WIDE.md).
```

## [Isolate Python threshold overhead against NumPy](https://github.com/sporring/ChunkProcessing/issues/2)

```markdown
Historical Apple M1 results for strict UInt16 > 32767 at 64×96×128 were 25.928 µs for original qim3d and 29.225 µs via revised Rust. Rust was slightly faster on the two largest volumes. Recheck the current adapter before attributing the difference to SIMD or copying.

- [ ] Compare np.greater with and without out, the Rust kernel, the Python call and public qim3d. Use matching single-worker inputs, fresh and reused destinations, randomized order, separate warm-up and median timings.
- [ ] Cover small, odd and bandwidth-limited shapes. Verify identical Boolean bytes, equality at the threshold, destination identity, allocations and copied bytes.
- [ ] Identify the crossover by CPU and report whether optimization benefits the public call. Keep the separate .NET inclusive comparison.

See [original timings and method](https://github.com/sporring/ChunkProcessing/blob/5ea1ad3/benchmarks/THRESHOLD.md).
```

## [Avoid full histogram validation on every short 16-bit equalization span](https://github.com/sporring/ChunkProcessing/issues/3)

**Implemented locally.** [Prepared replay](../spec/operations/equalization-noise.md#prepared-dense-replay-issue-3)
checks each accessed bin after one full preparation. [Regression tests](../crates/chunkprocessing/tests/prepared.rs)
compare output and rank state across splits. The [same-run M1 comparison](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/batched/README.md)
measured 0.42 µs prepared versus 29.60 µs fully checked per 257-sample
UInt16 span. [Removing the F# shortcut](STACKPROCESSING_HANDOVER.md#replace-shortdense16-in-chunkreplayfs)
is a separate host change. Original report follows.

```markdown
A 257-sample UInt16 replay took 36.95 µs via Rust versus 0.90 µs in the earlier managed implementation. Rechecking all 65,536 bins dominates short spans. StackProcessing retains a small-span path for explicit dense Int16 and UInt16 models.

- [ ] Keep the checked API. Add a prepared replay path with one full validation, per-call shape and alias checks and validation of every accessed prefix and rank.
- [ ] Preserve signed offsets, empty bins, rank wrap, rounding and ordered state across chunks. Specify reset and partial-failure semantics.
- [ ] Compare lengths around 8,192 and full planes. Require work proportional to active samples, without concatenating chunks.

See [replay measurements](https://github.com/sporring/ChunkProcessing/blob/5ea1ad3/benchmarks/REPLAY.md).
```

## [Support matching integer Gaussian derivative destinations with bounded scratch](https://github.com/sporring/ChunkProcessing/issues/4)

**Closed.** [Contract](../spec/operations/qim3d-buffers.md) · [Measurements](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/QIM_BUFFERS.md)

Matching signed and unsigned 8-, 16- and 32-bit Gaussian derivative outputs now preserve signed Float64 intermediates and round once at the final store. The checked workspace query covers taps, line and tiled rolling cache. A 64 × 96 × 128 UInt16 case used 443,352 bytes of scratch. Independent numerical, overlap and short-buffer tests passed.

Original report follows.

```markdown
Integer sources already support floating output. Add matching signed and unsigned 8/16/32-bit output to gaussian_derivative_into. Preserve negative partials through smoothing. Round once to nearest even and saturate at the final write.

- [ ] Provide a checked workspace query covering typed buffers, taps, alignment and indices. For active passes A,B,C cap the rolling Float64 cache at 8 × nA × nB × min(nC, 2rC + 1) bytes plus ancillary storage.
- [ ] Handle wide supports by tiling or reporting full-volume cost before allocation. Avoid a hidden floating conversion image.
- [ ] Test opposing ramps, mixed orders, reordered axes, all five modes, zero scales, singleton axes and insufficient scratch against high-precision sums.

See [workspace proposal](https://github.com/sporring/ChunkProcessing/blob/5ea1ad3/benchmarks/ARRAY_ROUND_TWO.md#remaining-work).
```

## [Specify exceptional floating-point behavior across equivalent filter paths](https://github.com/sporring/ChunkProcessing/issues/5)

**Closed.** [Contract](../spec/operations/qim3d-buffers.md) · [Measurements](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/QIM_BUFFERS.md)

Added an opt-in propagation policy for Float32 and Float64 ranks, flat morphology and Gaussian smoothing. Existing defaults are unchanged. Tests cover active and excluded NaNs, signed zeros, infinities, zero-weight taps, finite overflow and equivalent filter paths. Derivative, Sobel and sampling restrictions are documented separately.

Original report follows.

```markdown
Offer an explicit policy for Float32/64 ranks and smoothing while retaining total-order selection for existing callers.

- [ ] Propagate active NaNs under the new rank policy, ignore excluded footprint entries and order −0 before +0. A reflected width-three maximum on [1, NaN, 2] should give three NaNs.
- [ ] Define zero-weight taps, opposing infinities and finite overflow limits for smoothing. Document derivative, Sobel and sampling restrictions separately.
- [ ] Compare classification and sign bits across dense, separable, sparse and vector-tail paths. Measure any extra scan and avoid image-sized validity masks.

See [current eligibility rules](https://github.com/sporring/ChunkProcessing/blob/5ea1ad3/spec/operations/qim3d-extensions.md#floating-eligibility).
```

## [Borrow strided NumPy views without channel repacking](https://github.com/sporring/ChunkProcessing/issues/6)

**Closed.** [Contract](../spec/operations/qim3d-buffers.md) · [Measurements](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/QIM_BUFFERS.md)

Implemented the sampling scope of #6. Point sampling and sampling plans borrow positive-stride NumPy channels, stepped crops, transposes and Fortran arrays directly. Tests verify the source address, output, guard values and overlap rejection. Dense performance was unchanged within measurement noise on M1. Strided filter inputs, writable views and reversed axes are tracked in [#9](https://github.com/sporring/ChunkProcessing/issues/9).

Original report follows.

```markdown
Start with positive-stride source channels of interleaved YX or ZYX images in sample_into and sampling plans. Evaluate stepped crops, transposes, filters, disjoint destinations and negative strides separately.

- [ ] Validate signed offsets, reachable storage, lifetime, alignment and writable separation before mutation.
- [ ] Compare against logical-index fixtures. Check channel sentinels, output gaps, read-only views, deliberate overlaps and actual pointers.
- [ ] Measure allocations and dense-path throughput. Keep the whole-array interface and reject unsupported views without implicit copies.

See [current Python layout contract](https://github.com/sporring/ChunkProcessing/blob/5ea1ad3/spec/python.md).
```

## [Establish a safe upper bound for sampled Gaussian derivative orders above six](https://github.com/sporring/ChunkProcessing/issues/7)

```markdown
Order six is implemented. Evaluate higher sampled derivatives separately from finite differences.

- [ ] Establish supported scales, orders and error budgets using high-precision analytic references.
- [ ] Check impulse signs, parity, mixed partials, small scales, explicit radii and unrepresentable taps.
- [ ] Reject unsupported combinations before writing. Retain the requested axis order and one-line scratch for floating output.

See [current derivative contract](https://github.com/sporring/ChunkProcessing/blob/5ea1ad3/spec/operations/array-round-two.md).
```

## [Define exact Int64 and UInt64 pixel support operation by operation](https://github.com/sporring/ChunkProcessing/issues/8)

**Implemented locally for steps 1–3.** See the [coverage by operation](../spec/operations/integer64.md)
and [verification and timings](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/INTEGER64.md). Broader
arithmetic and larger component counts remain separate decisions.
Original report follows.

```markdown
Large counts and IDs already use wide integers. Image sample support needs a separate precision policy.

- [ ] Start with comparisons, extrema, median and exact sparse keys. Avoid routing ordering through Float64 or allocating full-domain histograms.
- [ ] Specify saturation, overflow, conversions and accumulator widths before broadening coverage. Treat label capacity separately.
- [ ] Test both limits, adjacent samples near 2⁵³ and integer-to-Float32 double-rounding witnesses on Rust, Python and .NET.

See [scalar coverage](https://github.com/sporring/ChunkProcessing/blob/5ea1ad3/spec/scalar-types.md).
```

## [Extend NumPy view support to filters, writable destinations and reversed axes](https://github.com/sporring/ChunkProcessing/issues/9)

**Open.** Follow-up to [#6](https://github.com/sporring/ChunkProcessing/issues/6).

```markdown
Follow-up to #6. Sampling already borrows positive-stride YX and ZYX source views. Extend support incrementally, preserving whole-array calls and the existing .NET interfaces.

- [ ] Support read-only positive-stride input channels and stepped crops for rank and Gaussian filters. Preserve logical borders and existing scratch bounds.
- [ ] Allow disjoint writable views for sampling and filters. Prove that distinct logical outputs occupy distinct bytes. Check overlap with source samples, coordinates and workspace, including disjoint channels sharing one owner.
- [ ] Evaluate negative strides separately for reads and writes. Validate signed offsets, both reachable endpoints, allocation bounds, alignment and lifetime before mutation. Reject layouts that cannot be verified without copying.
- [ ] Compare against independent logical-index fixtures. Check actual pointers, reversed axes, transposes, channel sentinels, output gaps, read-only views, deliberately overlapping views and unchanged buffers on rejection.
- [ ] Measure dense and strided throughput, allocations and peak workspace. Keep the dense fast path and avoid implicit repacking.
```

## Separate follow-ups

- Before publishing, verify matching native assets in installed PyPI wheels and NuGet packages on clean Windows, Linux and macOS hosts. Repeat the [CPU-sensitive measurements](CPU.md) beyond Apple M1.
- StackProcessing also mentions complex component bindings, local component labeling and face equivalences. Keep streaming state and scheduling in the host.
- Consider batching 1, 2, 4 and 8 convolution outputs only if profiling shows call overhead matters. Account for extra retained planes and partial tails.
- The [FFT plans](../docs/API.md#fourier-transforms) and [batched eigensystems](../docs/API.md#batched-symmetric-matrices) are separate features outside issues 1–8.
