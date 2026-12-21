# Deferred ChunkProcessing issues

Reviewed against ChunkProcessing `5ea1ad3`, qim3d `d2d9cc0` and StackProcessing `32760545` with local handovers. These are drafts. [Check existing issues](https://github.com/sporring/ChunkProcessing/issues) before filing. Each heading opens GitHub with the title filled in. Paste the block below it into the description.

The first two are numerical and performance investigations. The next three address active consumer requests. The last three are extensions.

## [Evaluate Float64 arithmetic for Int32 and Float32 convolution](https://github.com/sporring/ChunkProcessing/issues/new?title=Evaluate%20Float64%20arithmetic%20for%20Int32%20and%20Float32%20convolution)

```markdown
Fixed and axis plane calls convert inputs to Float32 before the first FMA. An Int32 input of 16,777,217 with the single coefficient 1 becomes 16,777,216. Float32 inputs have a separate concern, accumulation error under cancellation. Dense integer correlation and reflected Gaussian already accumulate in Float64.

- [ ] Compare an explicit Float64 path with the existing ordered Float32 path. Decide coefficient, per-pass and destination precision separately. Keep the current contract until reviewed.
- [ ] Test both signs near 2²⁴, Int32 limits, half ties, cancellation, clipped support and split planes against independent oracles.
- [ ] Benchmark throughput and scratch on ARM64 and x86-64. Borrow inputs directly and avoid conversion images.

See [numerical rules](https://github.com/sporring/ChunkProcessing/blob/5ea1ad3/spec/numerics.md) and [wide correlation](https://github.com/sporring/ChunkProcessing/blob/5ea1ad3/benchmarks/WIDE.md).
```

## [Isolate Python threshold overhead against NumPy](https://github.com/sporring/ChunkProcessing/issues/new?title=Isolate%20Python%20threshold%20overhead%20against%20NumPy)

```markdown
Historical Apple M1 results for strict UInt16 > 32767 at 64×96×128 were 25.928 µs for original qim3d and 29.225 µs via revised Rust. Rust was slightly faster on the two largest volumes. Recheck the current adapter before attributing the difference to SIMD or copying.

- [ ] Compare np.greater with and without out, the Rust kernel, the Python call and public qim3d. Use matching single-worker inputs, fresh and reused destinations, randomized order, separate warm-up and median timings.
- [ ] Cover small, odd and bandwidth-limited shapes. Verify identical Boolean bytes, equality at the threshold, destination identity, allocations and copied bytes.
- [ ] Identify the crossover by CPU and report whether optimization benefits the public call. Keep the separate .NET inclusive comparison.

See [original timings and method](https://github.com/sporring/ChunkProcessing/blob/5ea1ad3/benchmarks/THRESHOLD.md).
```

## [Avoid full histogram validation on every short 16-bit equalization span](https://github.com/sporring/ChunkProcessing/issues/new?title=Avoid%20full%20histogram%20validation%20on%20every%20short%2016-bit%20equalization%20span)

```markdown
A 257-sample UInt16 replay took 36.95 µs via Rust versus 0.90 µs in the earlier managed implementation. Rechecking all 65,536 bins dominates short spans. StackProcessing retains a small-span path for explicit dense Int16 and UInt16 models.

- [ ] Keep the checked API. Add a prepared replay path with one full validation, per-call shape and alias checks and validation of every accessed prefix and rank.
- [ ] Preserve signed offsets, empty bins, rank wrap, rounding and ordered state across chunks. Specify reset and partial-failure semantics.
- [ ] Compare lengths around 8,192 and full planes. Require work proportional to active samples, without concatenating chunks.

See [replay measurements](https://github.com/sporring/ChunkProcessing/blob/5ea1ad3/benchmarks/REPLAY.md).
```

## [Support matching integer Gaussian derivative destinations with bounded scratch](https://github.com/sporring/ChunkProcessing/issues/new?title=Support%20matching%20integer%20Gaussian%20derivative%20destinations%20with%20bounded%20scratch)

```markdown
Integer sources already support floating output. Add matching signed and unsigned 8/16/32-bit output to gaussian_derivative_into. Preserve negative partials through smoothing. Round once to nearest even and saturate at the final write.

- [ ] Provide a checked workspace query covering typed buffers, taps, alignment and indices. For active passes A,B,C cap the rolling Float64 cache at 8 × nA × nB × min(nC, 2rC + 1) bytes plus ancillary storage.
- [ ] Handle wide supports by tiling or reporting full-volume cost before allocation. Avoid a hidden floating conversion image.
- [ ] Test opposing ramps, mixed orders, reordered axes, all five modes, zero scales, singleton axes and insufficient scratch against high-precision sums.

See [workspace proposal](https://github.com/sporring/ChunkProcessing/blob/5ea1ad3/benchmarks/ARRAY_ROUND_TWO.md#remaining-work).
```

## [Specify exceptional floating-point behavior across equivalent filter paths](https://github.com/sporring/ChunkProcessing/issues/new?title=Specify%20exceptional%20floating-point%20behavior%20across%20equivalent%20filter%20paths)

```markdown
Offer an explicit policy for Float32/64 ranks and smoothing while retaining total-order selection for existing callers.

- [ ] Propagate active NaNs under the new rank policy, ignore excluded footprint entries and order −0 before +0. A reflected width-three maximum on [1, NaN, 2] should give three NaNs.
- [ ] Define zero-weight taps, opposing infinities and finite overflow limits for smoothing. Document derivative, Sobel and sampling restrictions separately.
- [ ] Compare classification and sign bits across dense, separable, sparse and vector-tail paths. Measure any extra scan and avoid image-sized validity masks.

See [current eligibility rules](https://github.com/sporring/ChunkProcessing/blob/5ea1ad3/spec/operations/qim3d-extensions.md#floating-eligibility).
```

## [Borrow strided NumPy views without channel repacking](https://github.com/sporring/ChunkProcessing/issues/new?title=Borrow%20strided%20NumPy%20views%20without%20channel%20repacking)

```markdown
Start with positive-stride source channels of interleaved YX or ZYX images in sample_into and sampling plans. Evaluate stepped crops, transposes, filters, disjoint destinations and negative strides separately.

- [ ] Validate signed offsets, reachable storage, lifetime, alignment and writable separation before mutation.
- [ ] Compare against logical-index fixtures. Check channel sentinels, output gaps, read-only views, deliberate overlaps and actual pointers.
- [ ] Measure allocations and dense-path throughput. Keep the whole-array interface and reject unsupported views without implicit copies.

See [current Python layout contract](https://github.com/sporring/ChunkProcessing/blob/5ea1ad3/spec/python.md).
```

## [Establish a safe upper bound for sampled Gaussian derivative orders above six](https://github.com/sporring/ChunkProcessing/issues/new?title=Establish%20a%20safe%20upper%20bound%20for%20sampled%20Gaussian%20derivative%20orders%20above%20six)

```markdown
Order six is implemented. Evaluate higher sampled derivatives separately from finite differences.

- [ ] Establish supported scales, orders and error budgets using high-precision analytic references.
- [ ] Check impulse signs, parity, mixed partials, small scales, explicit radii and unrepresentable taps.
- [ ] Reject unsupported combinations before writing. Retain the requested axis order and one-line scratch for floating output.

See [current derivative contract](https://github.com/sporring/ChunkProcessing/blob/5ea1ad3/spec/operations/array-round-two.md).
```

## [Define exact Int64 and UInt64 pixel support operation by operation](https://github.com/sporring/ChunkProcessing/issues/new?title=Define%20exact%20Int64%20and%20UInt64%20pixel%20support%20operation%20by%20operation)

```markdown
Large counts and IDs already use wide integers. Image sample support needs a separate precision policy.

- [ ] Start with comparisons, extrema, median and exact sparse keys. Avoid routing ordering through Float64 or allocating full-domain histograms.
- [ ] Specify saturation, overflow, conversions and accumulator widths before broadening coverage. Treat label capacity separately.
- [ ] Test both limits, adjacent samples near 2⁵³ and integer-to-Float32 double-rounding witnesses on Rust, Python and .NET.

See [scalar coverage](https://github.com/sporring/ChunkProcessing/blob/5ea1ad3/spec/scalar-types.md).
```

## Separate follow-ups

- Before publishing, verify matching native assets in installed PyPI wheels and NuGet packages on clean Windows, Linux and macOS hosts. Repeat the [CPU-sensitive measurements](../docs/CPU.md) beyond Apple M1.
- StackProcessing also mentions complex component bindings, local component labeling and face equivalences. Keep streaming state and scheduling in the host.
- Consider batching 1, 2, 4 and 8 convolution outputs only if profiling shows call overhead matters. Account for extra retained planes and partial tails.
- FFT integration has its own [evaluation notes](fft-comparison.md) and is now active.
