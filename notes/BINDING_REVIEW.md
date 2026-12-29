# StackProcessing binding review

**Update for the 21 December trial.** The [FFT handover](STACKPROCESSING_HANDOVER.md#fft-integration)
supersedes the original hold on packed transforms. [Batched eigensystems
and prepared dense replay](STACKPROCESSING_HANDOVER.md#batched-matrices-and-dense-replay)
are now available for host integration. The sections below preserve the
earlier audits and their original limits.

**Median update.** The radius-31 limit and four-type list in the historical
audit below have been superseded. See the [current plane types, checked
limits and optional integer workspace](../spec/operations/median.md#interfaces).

## After the computational C++ retirement

Reviewed ChunkProcessing `68f9e20` against StackProcessing [37b8a8a7](https://github.com/sporring/stackProcessing/blob/37b8a8a7/docs/CHUNKFUNCTIONS_AUDIT.md). Its audit covers host code at `52fae2c6`. The [current integration contract](https://github.com/sporring/stackProcessing/blob/37b8a8a7/docs/CHUNKPROCESSING.md) requires Rust for migrated operations. The backend switch is gone and `lowlevel` retains TIFF and FFTW. The [original binding requests](https://github.com/sporring/stackProcessing/blob/37b8a8a7/docs/CHUNKPROCESSING_REQUIREMENTS.md#remaining-chunkfunctions-bindings) are tracked below.

The host audit counts 169 F# bindings in `ChunkCore.ChunkFunctions`. Production reaches 63 directly and 71 transitively. Another 21 support tests or benchmarks and 14 lack a local root. These counts include aliases and orchestration. Even the last group includes `thresholdToUInt8Chunk`, used by our [integration check](../reference/stackprocessing/check.fsx) and [benchmark](../benchmarks/StackBench.fs). Only two private helpers have no incoming references in the audit. Retain the public module and assembly identity while replacing individual numerical loops.

| Responsibility | StackProcessing | ChunkProcessing |
|---|---|---|
| Execution | DSL, type selection, storage, scheduling, window lifetime, pool and cancellation | Required input support and scratch size, synchronous numerical calls on active spans |
| Layout | Shape, metadata, component ownership, row copies and permutations | Borrowed typed input and caller-owned output, no conversion images |
| Reductions | Sampling, sparse dictionaries, worker state, merge order and result maps | Typed partials, checked count updates, numerical merge and projection |
| Replay and noise | Per-enumeration ranks, generator ownership, scheduling and optional replay seeds | Apply a supplied model or generate draws for specified samples |
| Host-specific work | Generic F# callbacks, typed folds, finite difference tables, TIFF and FFTW plans | No callback or scheduling API. Compare [split FFT plans](../spec/operations/fft-plans.md) with the host FFTW stages. |

### Host work possible with current bindings

* Reuse [CastInto](../bindings/dotnet/TypedSpans.g.cs) for UInt8 and UInt16 to and from Float32 in [vectorCast](https://github.com/sporring/stackProcessing/blob/37b8a8a7/src/StackProcessing.Core/StackChunk.fs#L2026). Borrow each component without releasing its owner. Test output offsets, inactive tails and failure cleanup. Benchmark the reader and TIFF paths against existing SIMD before changing them.
* Check the large-offset variance fixture before using [StatisticsOf](../bindings/dotnet/TypedSpans.g.cs) for direct Float32 callers. Preserve generic typed folds. For signed and unsigned 8/16-bit dense histograms, distinguish overwrite (`HistogramInto`), increment (`AccumulateHistogramInto`) and checked merge (`MergeCounts`). The stage already uses Rust. Check short arrays and domain requirements in direct helpers.
* Keep same-type thresholds distinct from byte masks. Adding a conversion after a mask creates another image owner. Retain the direct path until a measured replacement can write the requested type.

### Implemented here, ready for host integration

The [typed span specification](../spec/operations/typed-spans.md) covers the first three priorities. Rebuild both binaries together. The [M1 measurements](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/TYPED.md) compare the actual host helpers where available. Host integration, whole-pipeline measurements and verification on other processors remain separate.

1. **Left-edge histograms.** In the [host reducer](https://github.com/sporring/stackProcessing/blob/37b8a8a7/src/StackProcessing.Core/StackChunk.fs#L2621) create one counts array per worker and enumeration. Pass active spans to `AccumulateBinnedInto`. Discard a failed partial, merge only matching domains and convert to the result map once. The existing Float64 overwrite call remains available.
2. **Statistics and projection.** Use `StatisticsOf` on all eight types, then ordered `Merge`. For `AccumulateProjection`, supply one XY Float32 accumulator in Z order. Keep the rounded transformed term separate from the addition. Exercise actual partition sizes on large-offset, low-variance data.
3. **Conversions and fused stretch.** Use `CastInto` for all distinct pairs of the eight types. Retain the host's 64-bit integer conversions. Replace the three-stage scalar stretch with one `StretchInto` call. Validate input bounds before enumeration, allow inverted output and follow the [working precision by pixel type](../spec/operations/typed-spans.md#fused-intensity-stretch). Test explicit FMA near integer ties before switching.

### Ordered equalization and noise delivered here

Host update at [b9f7a42b](https://github.com/sporring/stackProcessing/blob/b9f7a42b/docs/CHUNKPROCESSING_REQUIREMENTS.md) supersedes the first three integration requests above. Its [equalization dispatcher](https://github.com/sporring/stackProcessing/blob/b9f7a42b/src/StackProcessing.Core/StackChunk.fs#L2645) now honors explicit binning. The [new replay calls](../spec/operations/equalization-noise.md) still need consumer integration. Rebuild the managed and native libraries together.

4. **Ordered equalization.** Keep both sweeps and the existing model selection in StackProcessing. Preserve signed offsets in dense replay. Use sorted keys for exact maps, including maps returned by dense accumulation. For binned histograms preserve all original Float64 left edges, even those with count zero. Prepare once and keep ranks private to a single ordered enumeration. The current host creates the mutable mapper at stage construction. Move mutable state creation inside each enumeration, including after cancellation. Check two replays of a partial sample period. Test the [sparse versus binned witness](../tests/fixtures/replay.json) through the public stages. Avoid small independent calls for a full UInt16 model when larger contiguous spans already exist. See [timings](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/REPLAY.md).
5. **Noise generation.** Create one generator per worker for the enumeration. Use a fixed seed when the sequence of calls must be repeatable. For exact replay under arbitrary scheduling, choose one seed per run and operation and assign checked global positions for the indexed overloads. For noncontiguous tiles pass one row per call using that row's physical position in the logical image. Preserve default replacement levels and the current no-op ownership policy. The new Poisson route samples counts above the old Gaussian cutoff, with a maximum lambda of 2^40. Document this change and verify seeded output across worker counts and chunk depths. Validate before enumeration, retain existing memory budgets and balance rentals on errors.

## Earlier integration reviews

**Convolution update.** All six fixed and axis types now fuse every Float32 multiply-add, preserving nearest-even integer output at each pass. Review [differences against the M1 C++ build](../reference/README.md#integer-plane-profiles), especially for full-range Int32, before enabling this change in StackProcessing. On M1, the [legacy derivative probe](../reference/README.md#float32-axis-probe) flags ten X6 results. Both bindings agree exactly with scalar FMA.

**Update for the b6fcde8d consumer branch.** The [integer and large-window contracts](../spec/numerics.md) extend the private plane bindings to all requested convolution types. The earlier 11-plane, 63-tap and radius-31 restrictions below describe historical builds. StackProcessing still owns eligibility, scheduling and rollout.

**Update for StackProcessing 0bc45a1e.** The [plane and slab bindings](../spec/operations/stack-planes.md) now cover accumulating histograms, Sobel magnitude, fused derivatives, explicit-spacing geometry and banded signed distance. See the [measurements](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/PLANES.md) before choosing a route. The review below records the earlier baseline.

This review uses [StackProcessing's requests at b7886c24](https://github.com/sporring/stackProcessing/blob/b7886c24055b3ead0a28f537c1ab7825ad13b203/docs/CHUNKPROCESSING_REQUIREMENTS.md) and the ChunkProcessing working tree based on `63de1e4`. The older delegation counts predate the dedicated axis, pointwise and reduction routes. StackProcessing controls production dispatch and retains the original routes. The [binding contract](../spec/bindings.md#matching-builds) requires a matching header, wrapper and native library. New symbols are additive within the private v1 ABI.

## Gaussian handoff

The [planner](../spec/operations/gaussian-3d.md#identity-and-pass-planning) covers the first request. Call `Native.PlanGaussianAxis` for each axis with the original optional width before applying any host default or allocating a window. Skip only passes with `IsIdentity`. Preserve the source owner, index, active bytes and source depth when all passes are skipped. A derivative following disabled smoothing still needs its own halo. Positive sigma with width one remains active.

The [F# pool check](../bindings/dotnet/check.fsx) demonstrates the intended identity handoff. The [standalone wrapper check](../bindings/dotnet/gaussian.fsx) exercises the planner and an active Y call. Actual public stage routing, reference balance on cancellation and consistency with the no-backend build need consumer tests. The older public stage rejected zero. Keep that historical reference separate from the new API decision.

Use dedicated UInt16 axes on the tested M1 build. The [reference probe](../reference/stackprocessing/gaussian.fsx) matched all 448 positive-sigma tap vectors and reproduced the original value 35087 for the new three-tap rounding witness. The resident XYZ result changed from 35086 to 35087 with fused arithmetic. Repeat on other targets before dispatch. The Python adapter must preserve the [qim3d output contract](../reference/qim3d/filters.py) even for an all-skipped plan.

## What the boundary supports today

The [design principle](../README.md) applies to the logical image. A chunk edge can change which owners the host retains, never where the algorithm sees an exterior pixel. A caller can split pointwise work at any contiguous run. For a neighborhood it must also supply the complete support. For a reduction it must preserve the specified sample and merge order. A different floating-point reduction tree can still affect low bits.

| Request | What is available | Limits and next evidence |
|---|---|---|
| 1 · Fixed convolution | [Float32 and UInt16 planes](../spec/operations/convolution-3d.md#uint16-fixed-plane), direct typed output, Z kernel depth up to 11 | Keep fixed-kernel arithmetic. A singleton-axis shape alone cannot identify the intended rounding. |
| 2 · Axis passes | [AxisInputRange and ConvolveAxisPlaneInto](../spec/operations/axis-pass.md) for Float32 and UInt16 with 1–63 odd taps | The [Gaussian planner](../bindings/dotnet/Gaussian.cs) supplies normalized taps. The host can also pass derivative taps. X and Y take one input plane. Z takes the clipped interval. The [M1 comparison](../reference/README.md#axis-and-pointwise-compatibility) resolves the observed sixth-order and UInt16 cases. Repeat against each target binary. |
| 3 · Binary lines | [Ordered plan and callable line passes](../spec/operations/binary-morphology.md#composition-and-net-contract) for radii 0–32 | Reuse the plan. Host retains the signed support and intermediate rentals. Verify compound stages under backpressure. |
| 4 · Masks and vectors | [Byte logic, difference, squared magnitude and basis projection](../spec/bindings.md#byte-logic-and-three-component-transforms) on flat spans | Preserve independent components and reuse the real pool. A field-field dot product would need two sets of components. |
| 5 · Pointwise | [Pair and scalar arithmetic, unary transforms, shift/scale, clamp, comparisons, ranges, byte threshold and casts](../spec/operations/pointwise-bindings.md) | Preserve IEEE division, operand order, signed zeros and byte masks. The host converts scalar parameters. Specify a single-loop stretch later, including inverted output bounds and scalar/vector rounding. |
| 6 · Ordered reductions | [Statistics and merge, four dense integer histograms and checked count merge, five sum projections and three-component covariance](../spec/operations/reduction-bindings.md) | Use sample variance for statistics and population covariance for vectors. The host excludes halos and selects samples, order and replay. Ordered equalization still needs separate per-job prefixes and occurrence counters, with empty-bin and wraparound checks. |
| 7 · Stencils | [Median plane bindings](../spec/operations/median.md) support UInt8, UInt16, Int32 and Float32 through radius 31 with (2r+1)^k scratch elements for k nonsingleton axes. Check the new singleton convention against consumer fallback. [Rust Sobel](../crates/chunkprocessing/src/derivatives/sobel.rs) is available. | Verify median in the pipeline and bind Sobel with radius one. Gradient, Hessian and Laplacian need new compositions on once-smoothed input. Pin signs, component order and mixed derivatives against F# before coding. |
| 8 · Distance and geometry | [Signed distance](../crates/chunkprocessing/src/morphology/distance.rs) owns bounded scratch. Rust resampling exists. Borrowed workspace, independent output planes and .NET region queries are open. | Expose field and line requirements per operation. Share resize and affine coordinate calculations between support queries and execution. Permit an empty input interval for all-background output. |
| 9 · Packed FFT | On hold at the original review. | See [subsequent XY and Z measurements](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/fft/README.md). |

The [standalone allocation check](../bindings/dotnet/reductions.fsx) measured zero managed bytes on the calling thread in 1,000 warmed repetitions of a representative axis, arithmetic and reduction loop. A histogram still needs 2 KiB or 512 KiB per partial. Projection needs one Float32 accumulator per output pixel. Statistics and three-component covariance take 48 and 80 bytes respectively. These are working buffers, separate from pool capacity and runtime overhead.

The [Rust axis test](../crates/chunkprocessing/tests/axis.rs) holds the logical volume fixed and varies input ownership and output grouping independently across 16 combinations. It borrows each required plane from its slab and emits one plane per call, including at seams and short final blocks. This tests partition independence with the existing plane API.

## Remaining consumer requests in priority order

The following are proposed follow-ups. The Rust kernel and .NET integration have separate acceptance criteria.

| Priority | Work and acceptance criteria |
|---|---|
| 2 · Median and Sobel | Integrate the four delivered median types with one scratch cube per worker. Bind `derivatives::sobel_into` as `SobelMagnitudePlaneInto` on borrowed Float32 planes with radius one. Compare signs, clipped physical boundaries and accumulation order against the current composition of 13 axis calls, including three XY intermediates for Z. |
| 3 · Derivative planes | Take the once-smoothed input and three disjoint gradient outputs, six Hessian outputs (XX, XY, XZ, YY, YZ, ZZ) or one Laplacian. Preserve Float32 rounding between X then Y, X then Z and Y then Z. Verify ramps, cross terms, impulses and trace. Target one call with bounded line scratch. Compare complete stages including pins against C++ and the current 3, 13 and 3 axis calls respectively. |
| 4 · Integer convolution | Add byte first, then signed byte, Int16 and Int32 fixed and supported axis calls. Borrow and write typed planes directly. Check saturation, ties, signed kernels, clipping and cancellation near ±2²⁴. At b7886c24 the [export set](https://github.com/sporring/stackProcessing/blob/b7886c24055b3ead0a28f537c1ab7825ad13b203/lowlevel/lowlevel.cpp#L2417) includes fixed Int16 but lacks Int16 axis exports. The Chunk wrapper rejects that axis type. Leave that combination unsupported until separately specified. |
| 5 · Distance and geometry | Pilot borrowed `DistanceScratchFor` and `SignedDistanceSlabInto` as below. Make `RequiredZForResize` and `RequiredZForAffine` share execution's mapping and allow an empty all-background interval. Specify `Resample2DInto`, `ResizePairInto` and `Euler2DInto` separately for Float32 and the five requested integer types. Explicit scale factors and closed XY bounds differ from endpoint-derived resize and the current affine edge rule. |
| 6 · Additive counts | `AccumulateHistogramInto` should update seeded UInt64 counters in sample order for signed and unsigned 8- and 16-bit spans. Keep overwrite and merge semantics separate. Reject bad lengths and aliases before mutation. On overflow discard the accumulator. Test empty and uneven slices, signed minima and concatenation. Benchmark against in-place F# on small slices where a 512 KiB partial can dominate. |

Two details affect compatibility. On the local M1 the original Int32 fixed and axis kernels with tap [1] mapped 16777217 to 16777216 and 16777219 to 16777220. A one-tap convolution cannot implement transparent forwarding. For [geometry](https://github.com/sporring/stackProcessing/blob/b7886c24055b3ead0a28f537c1ab7825ad13b203/lowlevel/lowlevel.cpp#L2684), test nearest floor(p + 0.5) before bounds and upper Z at half. For linear sampling preserve double precision through Z before one saturating nearest-even integer conversion. Inverse Euler subtracts translation before inverse rotation. Keep metadata in StackProcessing.

## How to extend partition support

The current Rust [Window](../crates/chunkprocessing/src/types/window.rs) can borrow dense, slab and grid inputs where kernels accept it. A singleton slab list takes the dense path. A general writable destination still has a single owner per view. The .NET convolution calls accept independently owned full XY planes and one output span. Their plane descriptors start at the array base. They cannot directly express arbitrary offsets into a thick rental. Pointwise spans already cover a whole thick chunk or any active subspan. The [Python adapter](../spec/python.md) takes whole NumPy volumes. Slab and grid support remains a native concern.

The [consumer's recorded UInt16 trial](https://github.com/sporring/stackProcessing/blob/b7886c24055b3ead0a28f537c1ab7825ad13b203/benchmarks/ChunkBackend/results/axis-uint16.csv) has matching hashes and balanced rentals for 16 pairs. For seven-tap Gaussian at three workers the median ratios were 9.91× in memory, 1.92× for TIFF and 1.02× for Zarr. The active three-pass run made 99 native calls for 33 planes. One three-tap memory trial used 16,768 extra live bytes, one plane. These measurements predate the planner. Recheck end-to-end before optimizing pin counts or claiming a storage speedup.

1. **Integrate and measure the delivered calls.** In StackProcessing, use [median requirements](../spec/operations/median.md#interfaces) to request clipped inputs and reuse one typed scratch cube per active worker. Select the dedicated axis call for verified derivatives and UInt16 Gaussian passes. Retain the faster fixed-plane Float32 Gaussian route wherever it already meets the numerical contract. Check original, preferred, required and missing-library modes. Compare TIFF and Zarr throughput, retained pool bytes and cancellation at fixed worker counts. Include pointwise and reduction costs before enabling them by default.
2. **Expose the existing stencil kernels.** Start with full XY planes, a shared required-region calculation and independent caller destinations. Test boundary impulses, radii larger than the image, gaps, non-cubic shapes and undersized scratch. Avoid scheduler or smoothing policy in Rust.
3. **Pilot [writable windows](../DESIGN.md#destinations-and-callable-passes) with a real multi-output case.** For signed distance, borrow a field of at most min(D, B + 2r) × H × W doubles and aligned line scratch for the longest working axis. Write directly to B disjoint output planes. Compare B = 1 and larger batches, including short tails. Separately test optional batched convolution at B = 1, 2, 4 and 8 with at most B + kz − 1 source planes. Vary source and destination splits independently. Reject overlap or missing support before writes. Measure pins, live capacity and time against B = 1 before broadening the interface.

Later requests include component extraction and conjugation on interleaved complex spans. Streaming connected components needs local labels, checked capacity for cross-face pairs, deterministic relabeling and a host-managed frontier for 6 and 26 neighbors. The existing full-domain label and parent tables cannot establish bounded memory as depth grows.
