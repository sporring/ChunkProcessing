# ChunkProcessing

*Scalable multidimensional image processing beyond RAM.*

The [design](DESIGN.md) describes the intended library. The [Rust window API](spec/windows.md) supports UInt16 threshold and neighborhood maximum, Float32 3D convolution and separable Gaussian on UInt16 and Float32. It borrows dense images, ordered slabs or a local grid of subvolumes. The [binary erosion and dilation](spec/operations/binary-morphology.md) prototype borrows UInt8 planes. The private [.NET and Python adapters](bindings/README.md) exercise threshold, maximum and convolution. Both clients retain their original defaults.

## Run the tests

With a stable Rust toolchain installed, run the following from the repository root.

```sh
cargo test --workspace --locked
```

The [threshold tests](spec/operations/threshold.md) exercise both comparison modes with every flat chunk length. The [morphology tests](crates/chunkprocessing/tests/binary_morphology.rs) compose the directional passes against shared StackProcessing fixtures. The core has no runtime dependencies. Rust tests use serde_json. Run the [upstream checks](reference/README.md) separately when refreshing reference evidence.

## Benchmarks

The [CPU comparison](benchmarks/RESULTS.md) covers threshold and binary morphology against StackProcessing, qim3d, native ITK, MATLAB and NumPy/SciPy. It includes first-call and warmed timings, peak process memory and the cost of copying Z windows. The [convolution comparison](benchmarks/CONVOLUTION.md) separates memory-only, raw copy and read → convolve → write costs. The [asymmetric kernel sweep](benchmarks/SWEEP.md) tests fractional samples on non-cubic volumes with kernels from 3³ to 11³. The [window benchmark](benchmarks/WINDOWS.md) compares both convolution interfaces and measures host worker scaling for maximum. Use the [standalone runner](benchmarks/README.md) to repeat only the Rust cases.

## Where changes belong

| Path | What to keep here |
|---|---|
| [DESIGN.md](DESIGN.md) | Architecture, constraints, rollout and release criteria |
| [spec/](spec/README.md) | Operation contracts, [client differences](spec/README.md#client-compatibility) and the [StackProcessing API index](spec/stackprocessing.md) |
| [reference/](reference/README.md) | Pinned upstream revisions and small programs that call the originals |
| [tests/fixtures/](tests/fixtures/) | Small, reviewed inputs and expected results shared by the applicable languages |
| [crates/chunkprocessing/src/](crates/chunkprocessing/src/lib.rs) | Portable Rust implementation |
| [crates/chunkprocessing/tests/](crates/chunkprocessing/tests/) | Rust conformance tests that consume the shared cases |
| [bindings/](bindings/README.md) | P/Invoke and NumPy probes using the [private C ABI](spec/bindings.md) |
| [benchmarks/](benchmarks/README.md) | Opt-in CPU drivers, measurement protocol, raw samples and comparisons |
| [Rust CI](.github/workflows/rust.yml) | Rust tests on Linux, macOS and Windows |

## Add directories as they earn a place

| When | Add | Boundary |
|---|---|---|
| Additional layout support | [Views and windows](spec/windows.md) | Extend only for a named client operation with address and seam tests. |
| .NET packaging | `crates/chunkprocessing-ffi/`, `bindings/dotnet/` | Versioned C ABI, header, .NET wrapper, pin lifetime tests and NuGet packaging. Keep F# scheduling and stage composition in StackProcessing. |
| Python packaging | `bindings/python/` | PyO3 extension, NumPy exchange and Python package tests. Keep the public functions, dispatch and fallback in qim3d. |
| The first storage dependency | `crates/chunkprocessing-io/` | Bounded region readers and writers. The core can still run on borrowed buffers without codecs. |
| The first competing implementation | `backends/cpp/`, `backends/futhark/` | Isolate native builds. Verify that every enabled backend passes the same tests. |

Do not add large volumes, build products or a second maintained copy of StackProcessing. Generate large synthetic inputs on demand. Keep clinical and unpublished data out of fixtures.

## First milestones

1. Reproduce the threshold result on both upstream implementations. The two masks differ at equality. Preserve this distinction in each binding.
2. Use the [maximum](spec/operations/maximum.md), [3D convolution](spec/operations/convolution-3d.md) and [separable Gaussian](spec/operations/gaussian-3d.md) specifications to verify reads across seams without copying the input window. Begin with UInt16 maximum on dense views and one-axis slabs. Then extend it to [multidimensional grids of borrowed subvolumes](DESIGN.md#multidimensional-chunk-neighborhoods).
3. Exercise caller-owned output from .NET and Python. Verify lifetime and allocation behavior before adding accelerators.
4. Stream from a region reader to a writer under a fixed memory limit. Increase depth and time points with the block size held constant.

## Before publishing

Crate publication is disabled. Confirm the rights to each contribution and the proposed [MPL-2.0 license](LICENSE) before public release. Preserve [third-party notices](THIRD_PARTY_NOTICES.md) and the history of any subsequently imported files. Review dependencies of each native target separately.
