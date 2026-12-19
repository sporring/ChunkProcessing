# Request for Zarr.NET streaming and memory optimization

**Deferred work · 20 December 2026**

**Target repository** — Zarr.NET
**Primary consumer** — StackProcessing

Please reduce avoidable allocation and copying in Zarr.NET’s local storage and codec paths. Start with small file transfers. Preserve throughput for thick slabs, particularly when StackProcessing supplies pooled memory. Keep the public API simple and compatible.

## Starting point

The two defects in the [original interoperability report](ZARRNET_BLOSC_REPORT.md) have been corrected in Zarr.NET. The [Blosc1 frame correction](https://github.com/sporring/Zarr.NET/commit/eb6f1ac3f39420eaff037a3a071b8e7c56a2e811) and [Zarr v3 metadata correction](https://github.com/sporring/Zarr.NET/commit/4375831314a1adc2ee6c0de04f0a4ca85786440c) are complete. Preserve their behavior and regression tests throughout the optimization.

Work in Zarr.NET. Read its current project instructions, README, `docs/INTEROPERABILITY.md` and tests. Record the revision, working tree and build configuration. Establish a fresh baseline with the corrected code. Treat ChunkProcessing, StackProcessing and qim3d as read-only references. Keep builds, fixtures and benchmark outputs in Zarr.NET or temporary directories.

## Evidence from the earlier experiment

The [ChunkProcessing storage study](../benchmarks/STORAGE.md) compared two diagnostic .NET stores differing only in FileStream buffer size. Each copied 8 MiB of raw UInt16 through one reusable block on an Apple M1. Times are warmed medians for the complete volume. Allocation is cumulative managed allocation per copy.

| Chunk | Files | 1 MiB buffer | Buffering disabled | Allocated MiB with buffer | Allocated MiB without |
|---|---:|---:|---:|---:|---:|
| 32 KiB | 256 | 165.63 ms | 54.29 ms | 513.76 | 0.76 |
| 256 KiB | 32 | 40.22 ms | 18.67 ms | 64.18 | 0.11 |
| 1 MiB | 8 | 8.70 ms | 9.97 ms | 0.04 | 0.04 |
| 4 MiB | 2 | 4.91 ms | 9.28 ms | 0.02 | 0.02 |

Reversing the trial order reproduced the roughly threefold improvement at 32 KiB. At 4 MiB the faster option changed between runs. In the first 32 KiB comparison, peak RSS was 51.5 MiB with buffering and 56.3 MiB without. The clearest benefit was reduced allocation traffic. These historical measurements guide the investigation and do not set portable performance thresholds.

See the [protocol](../benchmarks/storage/PROTOCOL.md), [diagnostic stores](../benchmarks/storage/net/Program.cs), [raw measurements](../benchmarks/results/m1-stream.csv) and [reverse-order repeat](../benchmarks/results/m1-stream-reverse.csv). The diagnostic stores cover generated fixtures only. Retain the production store’s validation and error handling.

## Priority 1 — Local file transfers

1. Trace the calls from `../stackProcessing/src/StackProcessing.Core/StackIO.fs` through the Zarr.NET array and store APIs. Inspect the caller-memory overloads in `LocalFileSystemStore.cs`, including synchronous batch paths in `WriteManyAsync` and `WriteDecodedChunksAsync`. At revision `4375831` four FileStream construction sites request 1 MiB buffers.
2. Compare the existing implementation with disabled FileStream buffering for complete transfers into or from caller-owned memory. Evaluate an adaptive policy only if measurements justify the complexity. Use the actual transfer length when assessing compressed payloads. A large decoded slab may compress to a small file.
3. Keep the first change isolated so its effect can be measured. Preserve direct reads into `Memory<byte>` and writes from `ReadOnlyMemory<byte>`. Respect the active slice of oversized rentals, short reads, key validation, file sharing, cancellation, failure propagation and completion semantics.
4. Preserve durability. Avoid adding unconditional per-chunk synchronization or weakening existing guarantees. Leave scheduling, pool ownership, concurrency limits and backpressure with StackProcessing. Never retain caller memory beyond operation completion.

## Priority 2 — Follow the bytes through the codec pipeline

Trace raw, Blosc/LZ4 and Zstd reads and writes from file to caller and back. For each stage identify the buffer owner, active length, reserved capacity, lifetime, bytes copied and scratch needed per concurrent operation. Distinguish required codec workspace from transport overhead.

Investigate intermediate arrays, `ToArray()`, repeated compression workspace allocation, per-chunk metadata, unnecessary scheduling and synchronization, and batches that accumulate work without a bound. Check whether decoders can use a validated destination directly. Preserve malformed-input checks and define what a caller may observe after failure.

Rank further changes by measured benefit, complexity and compatibility risk. If considering a native Blosc dependency, compare the corrected managed implementation against it for interoperability, throughput, memory, maintenance, licensing, prebuilt availability and deployment on Windows, Linux and macOS. Present the evidence before replacing the codec architecture. Keep the license unchanged.

## Verification and benchmarking

Specify each change at the affected function boundary. Add a failing case or reproducible allocation baseline first. Correct the implementation before reconsidering tests or the specification. Keep the existing conformance suite intact.

- **Ownership and errors.** Exercise offset slices, oversized rentals with guarded tails, unchanged write inputs, short reads, partial edge chunks, missing fill chunks, invalid keys, cancellation and injected failures. Verify cleanup and safe buffer reuse after completion, including concurrent and batched calls.
- **Interoperability.** Reuse the corrected Blosc and metadata fixtures. Require exact decoded bytes for lossless codecs, including floating-point representations. Retain legacy-read and malformed-frame tests. Use explicit bidirectional checks with Python Zarr/numcodecs and Rust zarrs when refreshing fixtures or changing codecs. Keep ordinary .NET tests independent of those installations.
- **Workloads.** Repeat the four sizes above with raw, Blosc/LZ4 and Zstd. Include payloads just below, at and above 1 MiB, compressible and noisy data, full-width slabs and tiled volumes. Compare individual and batched transfers with one worker and representative bounded concurrency.
- **Measurements.** In optimized builds compare the baseline and candidate under identical storage, input, codec, concurrency, cache and durability conditions. Alternate run order. Record first-call and warmed timings, variation, read/write/copy throughput, managed bytes per chunk, GC activity, peak RSS, live and reserved buffer bytes, and writer stalls. Verify complete output outside timing.
- **Streaming.** Increase depth at fixed chunk size and worker count. Include a slow writer, cancellation and a sustained run beyond RAM where possible. Confirm live memory plateaus and pending work stays bounded. Measure the actual StackProcessing reader → compute → writer pipeline in a separate consumer integration run before enabling changes there.

## Deliverables and adoption criteria

Keep reproducible benchmarks and raw samples separate from routine correctness tests. Add deterministic allocation regression checks where stable. Record before/after tables, versions, platform coverage, remaining risks and prioritized follow-ups in Zarr.NET’s `docs/PERFORMANCE.md`. Update `docs/INTEROPERABILITY.md` if coverage changes and capture lasting development conventions in `AGENTS.md`.

Recommend adoption only where the corrected implementation preserves interoperability, caller ownership, bounded memory and durability, reduces small-transfer overhead, and shows no repeatable throughput regression for representative StackProcessing workloads. Keep the existing path for workloads that regress. Distinguish native platform results from untested targets and identify any outstanding consumer validation.

Leave changes uncommitted for review. Do not push, publish or release.
