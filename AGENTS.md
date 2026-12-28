# Working on ChunkProcessing

Read [README.md](README.md) and [DESIGN.md](DESIGN.md) first. The design is a proposal. Consult the [inventory](notes/INVENTORY.md), [review](notes/REVIEW.md), [roadmap](notes/ROADMAP.md) and [operation specifications](spec/README.md) for evidence, open questions and agreed subsets. Keep observed behavior, proposals and implemented guarantees distinct.

## Repository boundaries

- The manuscript lives in `../ChunkProcessingReport` with `main.tex` at its root. Treat it as read-only when working here. Keep benchmark drivers, measurements and table generation in [benchmarks/layout](benchmarks/layout/README.md).
- Develop here. Treat `../stackProcessing` (F# and C++) and `../qim3d` (Python) as read-only behavioral references. Check their revisions and working trees against the inventory. Avoid writes there, including worktrees, build outputs, caches, regenerated fixtures and benchmark logs. Keep reference drivers here. Do not copy entire libraries.
- Keep the Rust core portable, simple and independent of StackProcessing's DSL, UI, optimizer and scheduler. Keep Python imports, signatures, validation, classes, metadata, saved results, warnings and fallback behavior in qim3d. Use private adapters. Preserve consumer differences explicitly.
- Start with portable safe Rust and justify dependencies against measured need, licensing, build complexity and memory cost. Isolate unsafe interop. Keep C++ only where demonstrated beneficial. Evaluate Futhark incrementally with the same tests and include transfers and synchronization. Maintain a CPU path on Windows, Linux and macOS.
- Record provenance and notices for code, fixtures, algorithms and binary dependencies. MPL-2.0 text is tracked. Check the [licensing review](notes/REVIEW.md#licensing-and-attribution) before reuse or distribution. Keep publication disabled until release decisions are made.

## Performance and ownership

- Follow the [Rust argument order](spec/operations/argument-order.md) for out-of-place numerical kernels. After any receiver, put sources first, then parameters and workspace, then destinations. Infer complete image extents from views where possible. Keep explicit layout metadata for flat planes, partial domains and interleaved strides.
- Follow the [CPU portability notes](notes/CPU.md). Mark hardware-sensitive loops with `CPU tuning` and rounding-sensitive choices with `CPU numerics`. Preserve the safe Rust path. Record which builds and processors were measured. Keep CPU selection internal and independent of client semantics.
- Pair wrappers with matching native builds. Document supported operations and limits in [the binding contract](spec/bindings.md) and verify them in tests. Avoid runtime operation discovery. Keep availability, ABI and buffer safety checks.

- **StackProcessing speed and memory efficiency take precedence in layout and integration decisions.** Preserve direct paths from reader through computation to writer. Avoid implicit copies, casts, transposes, repacking, per-pixel interop and nested schedulers. Keep a faster or leaner existing F# route when a proposed replacement regresses. Resolve Python-specific requirements in its adapter or use its original implementation.
- [Choose defaults](DESIGN.md#choose-defaults-for-speed-and-bounded-memory) per operation for speed and minimal live memory. Benchmark alternatives on representative shapes and include retained inputs, per-worker scratch, copies and allocations. Keep the low-memory default if speed requires extra storage. Resolve boundaries without padded images. Preserve explicit choices and documented client defaults. Never vary numerical semantics by processor, partition or budget.
- StackProcessing owns the job budget, pool, worker count, window retention and scheduling. Document each kernel's input region, scratch bound, passes and outputs. Defer a general memory estimate API. Validate every borrow in Rust. Prefer synchronous caller-owned destinations. Measure live bytes, reserved capacities, allocation counts, copies and peak RSS separately.
- Retain each chunk until its last use. Access only ByteLength, preserve Index and SourceDepth, pin only during synchronous native work and balance every retain on success, failure and cancellation. Independently allocated planes require individual borrows. Never expose a temporary managed pointer to asynchronous work.
- Follow the [borrowed window contract](DESIGN.md#one-operation-on-a-chunk-or-a-list). Implement dense views and one-axis slabs first. A view and its singleton list share a direct path. For multidimensional grids use bounded local tables and resolve row spans outside the pixel loop. Test borrowed addresses, uneven splits, wide halos, face, edge and corner reads, missing coverage and physical borders.
- Use u8 values 0/1 for canonical masks. StackProcessing requires UInt8. Python threshold must return NumPy bool. Use a validated byte view of the Boolean destination and test the actual address. Preserve ≥ versus >. Avoid Boolean marshalling or conversion passes.
- Support packed RGB and independent vector components on their own terms. Pass appropriate strides or separate component views. Do not force packing across .NET. Explicitly distinguish spatial, time, channel and component indices. Keep storage chunking separate from processing regions and managed lifetimes.
- Use checked global coordinates, local sizes and byte ranges. Validate dtype, endianness, alignment, strides, write access and alias rules before writes. Resolve physical borders only at global edges. Bound queues, scratch and metadata. Reject unsupported layouts or choose fallback before execution. Report failures after execution starts.

## Development and verification

Group Rust implementations by [mathematical operation](CONTRIBUTING.md#finding-a-rust-implementation).
Keep full-volume, windowed and plane entry points near their shared kernel.
Use re-exports to separate public paths from private source layout.

Follow the [numerical acceptance criteria](spec/numerics.md#acceptance-evidence).
Use independent mathematical expectations for new behavior. Keep SciPy
comparisons as separate compatibility evidence. Document and justify
differences with a reproducer and check reproducibility across targets.
Keep current consumer dispatch unchanged until the consumer adopts a change.

Check [scalar type coverage](spec/scalar-types.md) in Rust and each binding. Specify coefficient, accumulator, result and scratch types, overflow and NaN rules. Give a numerical or performance reason for exclusions.

1. Specify the operation first using [the template](spec/operations/TEMPLATE.md). Record the client entry points and pins, ranks (initial target 1–4), axes, dtypes, defaults, errors, rounding, boundaries, mutation, layout, scratch and ownership. Specify the exact Rust functions and relevant adapter calls, including a short common example. Add a small failing case before the implementation. Investigate implementation errors first. Change a test only after demonstrating its error. Preserve challenging cases. Revisit the specification last, checking both clients and documenting the evidence for any correction.
2. Keep reviewed, deterministic fixtures in `tests/fixtures/` shared across Rust and bindings. Include a hand oracle, extremes, invalid calls, non-cubic shapes, singleton axes, seam impulses, multiple tilings and partial final blocks as relevant. Require exact masks, integers and public labels. Define floating tolerances and special values up front. Generate large synthetic data on demand.
3. Run `cargo test --workspace --locked` from the root. Keep routine checks independent of installed clients. For reference refreshes follow [reference/README.md](reference/README.md). Build the [matching host assemblies](bindings/README.md#reproduce) outside the sibling tree for StackProcessing integration. Use `python -B reference/qim3d/check.py` in the pinned wheel environment. Record any discrepancy and rationale before changing expectations.
4. For bindings verify native dispatch and fallback, destination identity, unchanged inputs, guard regions, oversized pools and cleanup. For performance-sensitive work follow the [benchmark protocol](notes/ROADMAP.md#performance-and-memory-tests). Reuse comparable versioned upstream results. Run optimized ChunkProcessing benchmarks separately from correctness tests. Include end-to-end throughput and memory before enabling a replacement.
5. Use the separate [benchmark workspace](benchmarks/README.md) for timings. Default to Rust-only runs against matching stored data. Keep client refreshes explicit, retain warm-up samples and verify the full output before accepting results.
6. Keep changes narrowly scoped. Report what actually ran and what remains unverified. Test installed PyPI wheels and NuGet assets on clean target hosts before release. Commit, push or publish only when requested.
