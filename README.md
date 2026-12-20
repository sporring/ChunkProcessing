# ChunkProcessing

*Scalable multidimensional image processing beyond RAM.*

> An algorithm operates on a logical image region independently of its physical partitioning. The caller determines storage, lifetime, scheduling and execution granularity. ChunkProcessing determines numerical computation and required input support.

We define [numerical correctness](spec/numerics.md#acceptance-evidence) from
the mathematical operation and its explicit storage and rounding rules.
Test new behavior against independent calculations. Use SciPy to measure
compatibility and document justified differences.

[Choose defaults for speed and bounded memory](DESIGN.md#choose-defaults-for-speed-and-bounded-memory). Borrow real neighbors across chunk boundaries and handle physical edges without assembling padded images. Keep explicit choices and consumer defaults in their adapters.

The [design](DESIGN.md) describes the intended library. The [Rust window API](spec/windows.md) borrows dense images, ordered slabs or a local grid of subvolumes. The [fixed and axis convolution kernels](spec/numerics.md) write UInt8, Int8, UInt16, Int16, Int32 or Float32 directly into a caller-owned XY plane. The .NET wrapper accepts any feasible odd support and uses caller workspace for more than 64 input planes. The [binary erosion and dilation](spec/operations/binary-morphology.md) prototype borrows UInt8 planes. The [StackProcessing integration branch](docs/BINDING_REVIEW.md) now requires ChunkProcessing for migrated kernels. qim3d controls its own backend selection.

[Convolution and finite differences](spec/numerics.md) use one Float32 fused multiply-add per contributing tap in a fixed order. The same arithmetic applies at edges and across chunk boundaries. [Wide correlation and reflected Gaussian](benchmarks/WIDE.md) use Float64 FMA and work across adjacent X samples for memory locality. Integer destinations still round and saturate after each pass. See the [intentional differences from StackProcessing C++](reference/README.md#float32-axis-probe) before switching a consumer.

The [Python volume interface](spec/python.md) and [.NET span overloads](bindings/README.md) support threshold, minimum, maximum, median, resize, Gaussian and correlation on [eight scalar types](spec/scalar-types.md). Use signed or unsigned 8-, 16- or 32-bit integers, Float32 or Float64. NumPy Boolean images also support threshold, extrema, median and nearest resize. The adapters share a single Rust library and write directly into caller-owned outputs.

The [whole-volume spatial operations](spec/operations/dense-spatial.md)
cover 6/18/26-connected labels, bounding boxes, exact Euclidean distance,
nearest and linear zoom, coordinate sampling and rotation. Python filters
accept selected axes and can write one Gaussian first partial directly.
Gaussian smoothing can preserve fractional results
from UInt8 or UInt16 directly in Float32 or Float64. See the
[SciPy comparisons and workspace bounds](benchmarks/SPATIAL.md).

The [qim3d extensions](spec/operations/qim3d-extensions.md) add direct
3D shear, optional Float32/64 spline interpolation of orders 2–5,
mixed Gaussian derivatives, non-flat grayscale morphology and a
floating-point eligibility scan. See the [timings and dispatch limits](benchmarks/QIM3D_EXTENSIONS.md)
before enabling these operations in a consumer.
[Widened integer morphology](spec/operations/wide-morphology.md) is available
with `grey_plan(..., structure=h, arithmetic="wide")`. It keeps signed
intermediates through both passes and saturates only the final result.

Python also exposes [dense derivative and rectangle kernels](spec/operations/array-analysis.md).
Large rectangular extrema and grayscale morphology use line scratch.
Structure tensors default to shared Gaussian smoothing with fourth-order
centered differences. Evaluate the smoothed field two samples beyond
each edge using nearest source reads. Use `method="gaussian"` for
sampled Gaussian derivatives. See the [numerical and timing comparison](benchmarks/ANALYSIS.md)
before selecting tensor or integer Sobel variants in a consumer.

A singleton chunk list has no numerical significance. For median, a length-one spatial axis contributes one sample. For explicit resize, expanding such an axis repeats that sample. See the [usage example](bindings/README.md#python-volumes).

The [.NET plane operations](spec/operations/stack-planes.md) include explicit-spacing geometry, signed distance into independent output planes, Sobel magnitude, fused derivatives and accumulating histograms. See the [StackProcessing measurements](benchmarks/PLANES.md) for timing and scratch requirements.

The [additional CPU interfaces](spec/operations/cpu-extension.md) cover packed RGB and separate vector components, local filters, reductions, resampling, tensors, object processing, Fourier transforms and registration. The .NET probe also runs binary morphology, packed RGB8 mappings and Float32 magnitude. See the [measurements and memory limits](benchmarks/EXTENSIONS.md) before selecting a route. Some global algorithms require the full domain.

The [typed span operations](spec/operations/typed-spans.md) provide statistics, projections, accumulating left-edge histograms, saturating casts and fused intensity stretch across eight types. See the [single-worker measurements](benchmarks/TYPED.md) for timing and allocation costs.

The [equalization and noise operations](spec/operations/equalization-noise.md) support ordered histogram replay, sparse interpolation and noise generated from a seed and logical sample positions. See the [replay benchmarks](benchmarks/REPLAY.md) for per-call costs and guidance on span size.

The [StackProcessing binding review](docs/BINDING_REVIEW.md) covers the .NET axis passes, pointwise operations and ordered reductions. The [axis comparison](benchmarks/AXIS.md) shows where rounding affects the choice of kernel. The [design for writable windows](DESIGN.md#destinations-and-callable-passes) describes how to extend support to independently owned output chunks.

The [3D median](spec/operations/median.md) uses caller-owned scratch and borrowed rows. The [median benchmarks](benchmarks/MEDIAN.md) compare dense and slab inputs and measure .NET plane calls against StackProcessing C++.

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
| Python packaging | `bindings/python/` | NumPy whole-array calls through the shared Rust binary and Python package tests. Keep the public functions, dispatch and fallback in qim3d. |
| The first storage dependency | `crates/chunkprocessing-io/` | Bounded region readers and writers. The core can still run on borrowed buffers without codecs. |
| The first competing implementation | `backends/cpp/`, `backends/futhark/` | Isolate native builds. Verify that every enabled backend passes the same tests. |

Do not add large volumes, build products or a second maintained copy of StackProcessing. Generate large synthetic inputs on demand. Keep clinical and unpublished data out of fixtures.

## Integration status and next steps

The [integration checkpoint](docs/ROADMAP.md#integration-checkpoint) summarizes what the two experimental clients verified. The [M1 results](benchmarks/BATCH.md) cover UInt16 convolution into pooled .NET planes, batched UInt16 maximum for Python and bounded streaming under backpressure. Each wrapper targets a [matching native build](spec/bindings.md#matching-builds). The [CPU portability notes](docs/CPU.md) identify which optimizations have only been measured on Apple M1.

## Before publishing

Crate publication is disabled. Confirm the rights to each contribution and the proposed [MPL-2.0 license](LICENSE) before public release. Preserve [third-party notices](THIRD_PARTY_NOTICES.md) and the history of any subsequently imported files. Review dependencies of each native target separately.
