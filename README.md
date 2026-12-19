# ChunkProcessing

*Scalable multidimensional image processing beyond RAM.*

This repository starts with one small, executable compatibility test. The [design](DESIGN.md) describes the intended library. The current Rust crate handles one dense UInt16 thresholding case. Neither upstream library has been modified. There are no production bindings yet.

## Run the first test

With a stable Rust toolchain installed, run the following from the repository root.

```sh
cargo test --workspace --locked
```

The test reads a [shared fixture](tests/fixtures/threshold-u16.json) and checks the [threshold contract](spec/operations/threshold.md). It exercises both comparison modes with every chunk length from one sample to the whole input, including a partial final chunk. The core has no runtime dependencies. Rust tests use serde_json. The [reference instructions](reference/README.md) explain how to verify the fixture against each client independently.

## Where changes belong

| Path | What to keep here |
|---|---|
| [DESIGN.md](DESIGN.md) | Architecture, constraints, rollout and release criteria |
| [spec/](spec/README.md) | Decisions that a replacement must satisfy, plus one short specification per operation |
| [reference/](reference/README.md) | Pinned upstream revisions and small programs that call the originals |
| [tests/fixtures/](tests/fixtures/threshold-u16.json) | Small, reviewed inputs and expected results shared by all languages |
| [crates/chunkprocessing/src/](crates/chunkprocessing/src/lib.rs) | Portable Rust implementation |
| [crates/chunkprocessing/tests/](crates/chunkprocessing/tests/threshold.rs) | Rust conformance tests that consume the shared cases |
| [.github/workflows/](.github/workflows/test.yml) | Rust tests on Linux, macOS and Windows |

## Add directories as they earn a place

| When | Add | Boundary |
|---|---|---|
| The first neighborhood operation | `crates/chunkprocessing/src/{view,region}.rs` | Describe borrowed strided blocks, global coordinates, valid output and halo requirements. |
| The first .NET call | `crates/chunkprocessing-ffi/`, `bindings/dotnet/` | Versioned C ABI, header, .NET wrapper, pin lifetime tests and NuGet packaging. Keep F# scheduling and stage composition in StackProcessing. |
| The first Python call | `bindings/python/` | PyO3 extension, NumPy exchange and Python package tests. Keep the public functions, dispatch and fallback in qim3d. |
| The first storage dependency | `crates/chunkprocessing-io/` | Bounded region readers and writers. The core can still run on borrowed buffers without codecs. |
| The first competing implementation | `backends/cpp/`, `backends/futhark/` | Isolate native builds. Verify that every enabled backend passes the same tests. |
| The first performance claim | `benchmarks/` | Deterministic input generators, command lines, versions and a baseline. Measure runtime, copied bytes and peak memory separately. |

Do not add large volumes, build products or a second maintained copy of StackProcessing. Generate large synthetic inputs on demand. Keep clinical and unpublished data out of fixtures.

## First milestones

1. Reproduce the threshold result on both upstream implementations. The two masks differ at equality. Preserve this distinction in each binding.
2. Specify a UInt16 neighborhood maximum and verify the same result with whole-image and tiled execution. Use a one-sample halo and an impulse on a chunk seam. StackProcessing's existing pointwise maximum of two inputs is a separate operation.
3. Exercise caller-owned output from .NET and Python. Verify lifetime and allocation behavior before adding accelerators.
4. Stream from a region reader to a writer under a fixed memory limit. Increase depth and time points with the block size held constant.

## Before publishing

This starter has no license file and disables crate publication. Confirm the rights to each contribution and the license decision before public release. The proposed license is MPL-2.0. Preserve upstream notices and the history of any subsequently imported files. Review dependencies of each native target separately.
