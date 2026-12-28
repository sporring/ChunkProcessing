# Proposed roadmap

For version 0.1.0 use the [release definition](RELEASE.md) and
[source baseline](BASELINE.md). The dated migration assessments below
explain earlier design decisions. The [numerical and storage packages](PACKAGING.md)
have passed local checks on Apple Silicon. Confirm all four runner results
and clean-machine installation before publishing.

## Storage progress

The [optional readers and writers](../docs/API.md#readers-and-writers) are available
from source. Keep verification and scheduling decisions separate for each host.

- [TIFF and BigTIFF](../tiff/README.md) support physical pages. Portable
  Deflate remains the default after the [libdeflate trials](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/tiff/DEFLATE.md).
- [Zarr v3](../zarr/README.md) supports storage blocks in all three languages
  and resident arrays in Rust and Python. Compare [host concurrency](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/zarr/VOLUME.md)
  at matched memory budgets before changing defaults.
- [HDF5](../hdf5/README.md) supports named regions and staged new files.
  Check [partial-chunk costs](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/hdf5/README.md) on target datasets.

Next verify deployment assets, end-to-end memory limits, cancellation and
failure recovery on each target platform and filesystem.

## Numerical migration

The [core audit](CORE_AUDIT.md) records the current allocation checks,
retained interfaces and memory limits to consider before release.

[Int64 and UInt64 steps 1–3](../spec/operations/integer64.md) are ready
for consumer integration. Repeat the [qim3d trial](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/INTEGER64.md)
with host dispatch enabled, then check StackProcessing's typed thresholds
and sparse models on real streams. Keep arithmetic extensions separate.

The [planar 3×3 eigen and prepared replay handover](STACKPROCESSING_HANDOVER.md#batched-matrices-and-dense-replay)
is ready for host integration. Validate real streams and target CPUs using
the [kernel comparison](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/batched/README.md) as the starting point.

The [FFT trial](STACKPROCESSING_HANDOVER.md#fft-integration) covers both
packed real and full complex storage. Compare complete host pipelines
with FFTW, including peak memory for full-depth Z tiles. The
[qim3d translation trial](https://github.com/sporring/qim3d/blob/54d080c/docs/CHUNKPROCESSING_FFT.md)
uses a resident real plan for phase correlation.

The [inventory](INVENTORY.md) maps current operations. The [review](REVIEW.md) records the initial assessment. Each phase should leave a usable CPU path and allow either client to keep its existing implementation.

See the [current StackProcessing binding review](BINDING_REVIEW.md) for priorities after the host retired its computational C++ exports. The initial checkpoint below predates that migration.

The [qim3d dtype policy](../spec/scalar-types.md#qim3d-dtype-policy) supersedes the general `output_dtype` request for neighborhood filters, morphology and Gaussian in the qim3d handover. Evaluate individual pairs for precision or memory savings. Axis selection remains a separate request.

## Integration checkpoint

**Proceed with incremental ports on the M1.** The experiments support the synchronous borrowed-buffer design for the tested scalar operations. Keep both existing client defaults. The initial prototype checks are sufficient to start extending coverage. A stable package interface, sustained file streaming under a fixed memory budget and performance on other CPUs remain open.

| Evidence from the consumer branches | What it establishes | What remains open |
|---|---|---|
| [StackProcessing 597b5a66](https://github.com/sporring/stackProcessing/blob/597b5a66010c9bdd5abf0784d4d67d7f027ea151/docs/CHUNKPROCESSING_RESULTS.md) | 81 tests passed in each of three configurations. Strict tests checked real dispatch, independent pooled planes, cleanup and cancellation. The integration used UInt16 threshold, finite Float32 convolution and three typed Float32 convolution passes for Gaussian. | The host corrected an existing overlap lifetime issue. Keep that correction when comparing routes. In the two measured 5³ runs TIFF improved 2.60–3.13× and Zarr was slightly slower. Test larger inputs, slow sinks and retained capacity. |
| [qim3d 8a6a44d](https://github.com/sporring/qim3d/blob/8a6a44dbf3a7f7505dae52de5ab2f3d3bf3d1de7/docs/CHUNKPROCESSING_RESULTS.md) | 43 focused filter tests with native support, including strict Boolean threshold and centered UInt16 maximum. Public function, class and pipeline behavior, fallback and destination identity were exercised. | The probe holds the GIL and calls Rust once per Z plane for maximum. No installed-wheel, full application or distributed execution evidence. NumPy remains a good standalone threshold default. |

Both reports used ChunkProcessing `639aeeb`. The later [threshold](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/THRESHOLD.md) and [maximum and convolution](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/FILTER_SIMD.md) changes have separate M1 evidence. The [CPU notes](CPU.md) distinguish portable contracts from hardware-sensitive decisions.

## StackProcessing binding checkpoint

StackProcessing `b9f7a42b` integrates the typed-span calls and distinguishes sparse keys from explicitly binned histograms. [Ordered equalization and seeded noise](../spec/operations/equalization-noise.md) are ready for consumer testing. Follow the [binding review](BINDING_REVIEW.md) for replay lifetimes, per-worker generators and [span size measurements](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/REPLAY.md). Test repeated enumeration, cancellation and whole-pipeline throughput under the host scheduler. Test [FFT plans](../spec/operations/fft-plans.md) in both hosts, including full-depth Z tiles and peak memory during real I/O.

## Follow-up verification and next integration steps

The [M1 follow-up](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/BATCH.md) verifies three extensions in this repository. Consumer adoption remains separate.

1. **StackProcessing.** The [UInt16 plane overload](../spec/operations/convolution-3d.md#uint16-fixed-plane) matched the local fixed C++ kernel, including half-integers. Fixed and axis calls now share [fused arithmetic](../spec/numerics.md). Account for [intentional changes from the M1 reference](../reference/README.md#float32-axis-probe) in consumer tests. Exercise both routes with pooled owners and TIFF and Zarr sinks. Recheck fused rounding on each target before dispatch.
2. **qim3d.** Use the [whole-array interface](../spec/python.md) for eager NumPy calls. Check native dispatch, concurrent owners and whole-output parity for extrema, median, Gaussian and resize. Keep existing Dask behavior. Verify packaged builds without a compiler and measure application throughput before changing defaults.
3. **Streaming.** The [generated stream](../spec/streaming.md) kept fixed live capacity through 1.1 million planes and released all owners on cancellation in a separate full-queue run. Next verify actual multiworker pipelines, idle pool reserves, file errors and output publication under cancellation. Exercise matching assets in clean local wheel and NuGet installations. Keep supported calls and limits in the [binding contract](../spec/bindings.md#matching-builds).

Before changing client defaults, verify nonfinite and overflow behavior for the selected routes and repeat correctness and performance checks on each supported target. Python Gaussian still needs consumer dispatch and platform checks of each rounded pass.

## CPU implementation checkpoint

The [new measurements](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/EXTENSIONS.md) cover the following work in ChunkProcessing. Client adoption is a separate decision for each call.

* **Binary morphology.** The [.NET line adapter](../spec/operations/binary-morphology.md#composition-and-net-contract) exposes each pass's clipped Z reach. Complete erosion, dilation, opening and closing matched the F# stages for radii 1, 3 and 5. A bounded pull loop verified cancellation cleanup. Compare inside the real scheduler next, including backpressure and live pool capacity. Changing .NET tiered compilation materially affected the baseline.
* **RGB and vectors.** The managed adapter takes packed RGB8 directly and computes magnitude from three independently owned Float32 chunks. Test actual TIFF and Zarr layouts, partial tails and component metadata in the client. Keep Python axis choices independent.
* **CPU operations.** [Implemented subsets](../spec/operations/cpu-extension.md) span local filters, pointwise arithmetic, reductions, geometry, tensor analysis, labels, signed distance, FFT and registration. The Rust suite includes hand cases, seams, allocation checks and independent numerical oracles. Only selected cases have direct upstream checks. Broaden reference coverage before binding each family. Grayscale morphology, mesh extraction, complete registration workflows and automatic spill remain open.

**Memory limit.** Keep whole-domain labels and edits behind an explicit host budget for labels, equivalences, sizes and retained input. Unequal point matching stores a pair for every cross-product entry. Larger inputs need a separate replay, spill or bounded algorithm contract. Slab distance and tensors can instead reuse workspace with fixed output depth.

## Borrowed window milestone

The [function contract](../spec/windows.md) now has CPU implementations and tests for dense, slab and grid windows. The [adapter probes](../bindings/README.md) include maximum. The [local measurements](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/WINDOWS.md) cover slab convolution and maximum. Retain the following acceptance checks for future shapes, bindings and CPU variants.

The [centered UInt16 neighborhood maximum](../spec/operations/maximum.md) on [borrowed halo windows](../DESIGN.md#borrowed-halo-windows) exercises axis interpretation, seams, memory traffic and destination ownership with exact arithmetic.

1. Use the reviewed [maximum fixtures](../tests/fixtures/maximum.json) and the [pinned checks](../reference/README.md). Preserve the distinct function and class validation. Give the new F# neighborhood stage a separate name and keep maxOfPair unchanged.
2. Replay the hand cases without a Python runtime. For a line [1, 4, 2, 9, 3] with radius one expect [4, 4, 9, 9, 9]. Partition after the third element to force a read across the seam. Use a non-cubic (3,5,7) volume with a 65535 impulse at (1,2,3) and zero elsewhere. Exactly its 3³ neighborhood should light up. Include physical corners, singleton Z, constant and increasing values, thin tiles, one-sample tails and incompatible buffers.
3. Exercise ranks 1–4 with explicit active axes, native-endian u16, X contiguous, centered size 3 on selected axes, reflect at physical edges and a disjoint caller destination. For 4D distinguish spatial-only axes from qim3d's scalar-size all-axis behavior. Default Python acceleration can initially accept just the 3D subset. Decline or fall back on any other request before writing.
4. Implement a small safe Rust loop. Pass the full extent, the global origin of each input view and the requested half-open output region. Compare a direct view, the same view in a singleton list, separately allocated Z planes and uneven slabs. Verify that the kernel reads original addresses across entries. Validate checked lengths, coverage of the clipped halo and destination shape first. Use local indexing for memory. Reject an absent internal neighbor. Test coordinate mapping independently because several boundary policies yield identical maxima in this subset.
5. Demonstrate exact equality against a whole-array oracle for multiple partitions along every axis. Verify unchanged input, destination guards, untouched output on validation failures, full single-write coverage and no heap allocation inside the kernel. Include a release-mode measurement for a cache-resident case and a larger streaming case.

**Memory target.** For output extents bᵢ and radii rᵢ in {0,1}, one dense block needs at most `2 × (∏(bᵢ + 2rᵢ) + ∏bᵢ)` logical pixel bytes for expanded input and valid output together. Physical clipping may reduce this. For 64 × 64 × 16 with spatial radius one the total is 287,888 bytes (66 × 66 × 18 plus 64 × 64 × 16 samples). Target zero heap scratch and constant rank-bounded index state. This counts logical pixel ranges. The window borrows them from their existing owners without assembling a contiguous input. Reuse bounded descriptor storage separately. Actual owner capacity, queues and concurrency belong in the host budget. No public estimate query is needed.

## Phases and exit evidence

| Phase | Scope | Evidence to advance |
|---|---|---|
| 0 · Reproducible baseline | Record reviewed fixture provenance and supported call combinations, including expected failures. | Reproduce the locked Rust and applicable reference checks. Establish OS CI and lock the reference environment before expanding coverage. |
| 1 · Maximum | Deliver the small milestone above with dense views and one-axis slabs. | Exact seam, edge, rank and failure tests plus allocation and throughput evidence. |
| 1b · Subvolumes | Add [regular grid windows](../DESIGN.md#multidimensional-chunk-neighborhoods) to maximum using independently borrowed cells. Keep dense and slab dispatch independent of grid indexing. | Match the [27-cell fixture](../spec/operations/maximum.md#grid-example), including diagonal reads and partial cells. Reject a missing corner before writing. Verify cell reuse, bounded table size, original addresses and unchanged slab performance. |
| 2 · Two adapters | Run threshold and maximum through NumPy and .NET against the shared synchronous C ABI. Start with local harnesses. Add F# plane-table support when testing real independently rented windows. Changes in client repositories require separate scope. | Shared fixtures, direct destination addresses, no hidden repack, oversized rental with guarded tail, correct metadata, pin/owner survival, injected errors and cancellation with balanced returns. For threshold require .NET UInt8 and NumPy bool with direct writes to the same storage as each returned result. Test missing extension, kwargs, output identity, class errors, intermediate results, actual native dispatch and fallback. |
| 2b · RGB and vectors | Preserve StackProcessing layouts before broadening Python coverage. Borrow packed RGB8 and independent component chunks. Reuse scalar operations for independent components, then test a joint f32 magnitude. | Verify no .NET packing or widening, correct component order, per-plane lifetimes and rejection of overlapping outputs. Match Python's actual axis choices or use fallback. |
| 3 · Bounded streaming | Use existing client readers first. Prove a tiny source-to-sink path with generated data and raw regions. Exercise the optional TIFF, Zarr and HDF5 paths independently. Keep the standalone executor optional. | Correct readback with mismatched storage and processing tiles, partial edge updates, axis and byte-order probes, slow writer and cancellation. Scale depth and frames past the memory budget while live bytes plateau. Test high 64-bit offsets without allocating a huge volume. |
| 4 · Common kernels | Use the [3D convolution](../spec/operations/convolution-3d.md) and [Gaussian](../spec/operations/gaussian-3d.md) fixtures to validate weighted windows and three bounded 1D passes. Add minimum, box, Sobel, histograms and threshold estimation one contract at a time. Then median, compound binary morphology, grayscale morphology, statistics and resampling. | Independent adapter defaults, asymmetric and even kernels, border and precision rules, stable reductions, bounded scratch, representative speed and copy measurements. |
| 5 · Global algorithms | Select labeling, distance, FFT, registration or mesh based on demonstrated demand. Specify required passes, random access, spill space and cleanup first. | Adversarial topology across faces, edges and corners, exact public labels, transform-domain tests, restart or safe abort. Fail early when infeasible. |
| 6 · Optional implementations | Compare isolated C++ specializations after provenance review. Try one Futhark CPU kernel such as Gaussian once the portable contract is stable, then evaluate device targets individually. | Same conformance tests, no leaks, explicit worker and transfer costs, measurable end-to-end benefit over portable Rust. Keep a working CPU fallback. |

**Distribution runs alongside integration.** Start clean installation tests in phase 2 for proposed Windows x64, Linux x64 and macOS arm64 targets. Confirm other architectures and Python versions with both projects. Exercise release wheels and NuGet runtime assets from local artifacts on their native OS without a compiler, GPU or search-path changes. Verify ABI compatibility, notices, source availability and rollback. Enable a client route only after its unchanged public tests, representative workflows, fallback and native-hit assertions pass. Each route can ship independently.

## Performance and memory tests

The [initial CPU comparison](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/RESULTS.md) measures threshold and binary morphology. The [convolution comparison](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/CONVOLUTION.md) measures halo staging and raw I/O in separate cases. Keep the [standalone harness](../benchmarks/README.md) outside the default build and test commands. Recheck the threshold gap against NumPy bool and qim3d before routing Python calls to Rust. The following regression policy is proposed.

| When | Run | Evaluate |
|---|---|---|
| Every normal test run | ChunkProcessing only, small deterministic fixtures, partition invariance, sentinel bytes, error-before-write and resource invariants | Fail on incorrect values, hidden copies on the supported direct path, excess workspace or unreleased owners. Keep wall-clock thresholds out of correctness tests. |
| Explicit performance run or dedicated CI worker | Optimized ChunkProcessing build only, replay selected cases against stored matching baselines | Record distributions and regression signals. Compare with the last accepted Rust result as well as an equivalent client implementation when available. |
| Periodic stress run or before a streaming release | ChunkProcessing with generated source/sink, bounded queues, slow consumer, cancellation and repeated calls | Confirm peak live bytes plateau at fixed tile size and workers as depth and time grow. Include a sustained run beyond RAM once I/O exists. |
| Reference refresh | Run only affected originals when semantics, reference revision, dependencies, benchmark protocol or machine change, or before a release comparison with stale evidence | Review new fixtures independently from timings. Preserve previous results with provenance. Do not silently regenerate expected data on failure. |

### First cases and measurement protocol

- Treat StackProcessing throughput and peak memory as adoption criteria for every proposed replacement. Match the current stage, data layout and worker count. Include the wrapper, retention, pinning and any staging in the comparison. Keep the existing route for regressions or inconclusive evidence. Preserve Python semantics by falling back where needed.
- Test TIFF packed RGB and planar vector round trips. Cross-read OME-Zarr ZYX and TCZYX with explicit singleton mapping, distinct channels, chunks crossing T/C and partial spatial edges. Verify channel identity without a forced RGB merge. Track full versus partial decode copies and metadata growth as the chunk count increases.
- Benchmark threshold in both modes with equality, extremes and deterministic full-range u16 input. Compare inclusive to the F# path and strict to qim3d. Use an existing mask destination for kernel timing. Also time allocation plus call for APIs that return a new array. The logical minimum is 3 bytes per voxel (2 read, 1 written). Keep actual traffic and staging separate.
- Benchmark maximum on a small tile and a volume larger than last-level cache. Include a tail, thin Z and a seam impulse. Vary tile depth at fixed output volume, then grow depth at fixed tile size. Compare rolling borrowed windows with a staged control. Report logical samples touched, distinct live rental capacity, newly decoded bytes, copied bytes and throughput separately. Verify that adjacent windows reuse the same input addresses and that a slow reader keeps its plane alive. Compare to qim3d maximum. A paired F# maximum is ineligible.
- For dense convolution and Gaussian, compare one chunk, a singleton list and mixed-depth slabs on identical logical input. Record halo bytes copied, descriptor traffic, peak live intermediate planes and throughput. Compare with cached results for the same operation, support, dtype and client. A dense Gaussian and three rounded axis passes can produce different answers.
- Compare packed RGB8 and separately pooled planes at equal pixel count against stored matching F# measurements. Use distinct channel impulses, two pixels [1,2,3,4,5,6], padded tails, singleton depth and repeated input component owners. Check output values and addresses for each channel. Include a joint vector operation with [3,4,0] → magnitude 5. Time pinning, per-component calls and codec packing separately. Require no additional pixel copy across .NET. Keep the existing F# route if the proposed adapter regresses throughput or peak storage. Test Python all-axis versus spatial-only filtering independently.
- Separate a kernel-only loop, adapter call and read/process/write job. Generate data outside the timed interval unless generation is part of the task. Reuse buffers for the first loop. Consume and validate output outside timing. Isolate allocation counters from harness startup and test-runner threads. Instrument allocations in a dedicated harness or profiler while keeping the core safe.
- Record cold startup separately. Warm up and retain repeated samples, median and spread. Measure elapsed time, voxels/s, effective bytes/s, allocations, copied and converted bytes, peak live and reserved bytes, scratch, temporary disk and peak RSS. Record device memory and transfers when applicable. RSS includes runtime effects and cannot prove an allocation bound.
- Store compact immutable records with case ID, spec and generator revision, seed, shape, dtype, layout, parameters, border, comparison, output digest, scope, tile/worker count, backend, source revision, dependency lock, compiler flags, platform, CPU, memory, date and raw samples. Keep large volumes and machine traces outside Git. Store results beside the benchmark definition or as versioned artifacts.
- Match workload and environment before computing a ratio. When a baseline is missing or incompatible, report the new measurement as unpaired and refresh explicitly. A Rust change alone should reuse the client baseline. Set timing tolerances from observed variation on a controlled host. Confirm a slowdown with repeated **ChunkProcessing** samples before investigating. Exact byte and ownership invariants apply independently of timing noise.
