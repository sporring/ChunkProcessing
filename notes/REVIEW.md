# Review of DESIGN.md against the two clients

19 December 2026 · [Revisions and operation map](INVENTORY.md) · [Proposed sequence](ROADMAP.md)

This review describes the initial checkout. For current release scope,
dependencies and test coverage see the [0.1 source baseline](BASELINE.md)
and [notice inventory](../notices/README.md).

**Recommendation.** Keep the independent Rust core and the two compatibility adapters. Start with one synchronous, allocation-free neighborhood kernel. Let StackProcessing plan and own memory for its jobs. Defer the public resource query, general executor, format work and backend framework until a real caller needs them. Preserve explicit byte and lifetime contracts from day one.

## Checks run

Initial checks on macOS arm64 against the snapshot in the inventory. This first pass required no client builds or edits. Temporary Rust and Python installations kept test artifacts outside the checkouts.

| Command from the repository root | Result and limit |
|---|---|
| `cargo test --workspace --locked` with rustc 1.100.1 | Built successfully. Three integration tests passed. No unit or doc tests. |
| `dotnet fsi --lib:../stackProcessing/src/Chunk --exec reference/stackprocessing/check.fsx` with SDK 10.0.203 | Passed on the pinned sources. Checked UInt16 active byte count, output shape, mask and unchanged input. Releases both chunks in finally blocks. No pipeline or C++ call. |
| `python -B reference/qim3d/check.py` with CPython 3.12.16 and the 1.7.0 wheel | Passed, including dtype, values, shape and unchanged input. Installed the filter subset with NumPy 2.5.5, SciPy 1.18.1, scikit-image 0.26.0, Dask 2026.11.0 and dask-image 2026.5.0 from the versions in the sibling lock. Wheel filter source compared byte-for-byte equal to the checkout. |

### Follow-up checks

- The workspace now passes 10 integration tests across threshold, borrowed-plane morphology and Float32 convolution. The [reference drivers](../reference/README.md) checked public stages with out-of-tree StackProcessing release artifacts, including the native library, and the pinned qim3d wheel. The [measured differences](../spec/README.md#client-compatibility) require explicit adapter choices.
- The [index check](../reference/stackprocessing/check_specs.py) accounts for all 364 named public façade bindings, including 54 host utilities. The new [family specifications](../spec/README.md#family-specifications) include source observations and proposed acceptance cases. Most of these cases still need executable fixtures.
- The [CPU baseline](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/RESULTS.md) and [convolution study](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/CONVOLUTION.md) measure standalone paths. Borrowing removes staging traffic. The benefit in elapsed time depends on the arithmetic per sample. Test real pooled F# calls and TIFF/Zarr before selecting a replacement.

The [binding probes](../bindings/README.md) exercise local dispatch and fallback. The full upstream suites, automatic client integration and distribution matrix remain unverified.

I also probed maximum and Sobel on the installed wheel. The RGB example is discussed below.

- `filters.maximum(a, size=3, output=d)` returned `d` itself. For a zero u16 array of shape (3,5,7) with 65535 at (1,2,3) and destination prefilled with 42, 27 output samples and one input sample were nonzero. Omitting both size and footprint raised `RuntimeError` with message `no footprint or filter size provided`.
- With zeros of shape (2,1,3,5) and 27 at (0,0,1,2), the second frame's maximum was 27 using scalar size 3, and 0 with `axes=(1,2,3)`. The design's spatial 4D example needs explicit axis selection.
- `filters.sobel(a, dask=True)` with NumPy input raised TypeError for a missing `x` in `from_array`, consistent with the empty call in the source. Keep that route on the original implementation pending a separate client decision.

## Starter assessment

[The workspace](../Cargo.toml) contains one unpublished Rust 2021 crate with unsafe code forbidden, no runtime dependencies and serde_json for tests. [threshold_into](../crates/chunkprocessing/src/intensity/threshold.rs) borrows two dense slices. Its length check precedes all writes. The [fixture](../tests/fixtures/threshold-u16.json) has 12 samples, repeated equality at 256, extremes and two planes. [Tests](../crates/chunkprocessing/tests/threshold.rs) use every uniform flat partition length 1–12, guard bytes, an empty success and one short destination failure.

This is strong evidence for the narrow [contract](../spec/operations/threshold.md). A shape product alone cannot detect an axis swap. There is no region, stride, pin, allocation counter, destination alias check across languages, codec or failure after partial execution in this prototype. The Python Boolean result is converted to bytes for Rust comparison. It still needs a real Python dtype check through a binding.

[README.md](../README.md) refers to a missing `.github/workflows/test.yml` and says there is no license file. Git tracks [LICENSE](../LICENSE) with MPL-2.0 text. The package has `publish = false` and no license metadata. Reconcile these before claiming CI or distribution readiness. The current [reference instructions](../reference/README.md) suggest a worktree. The existing sibling already matches the pin. Direct FSI loading avoids changing its Git metadata.

## Where the boundary actually lies

There is no tracked `src/Image` in the pinned StackProcessing tree. Follow the compile lists and call paths.

| Observed layer | Responsibilities and extraction consequence |
|---|---|
| `src/Chunk/Chunk.Core.fsproj` | .NET 10 compiles Chunk.fs and ChunkFunctions.fs. Storage, spans, map/fold, statistics, typed kernels, SIMD, P/Invoke and FFT plans live together. The threshold script shows how to isolate a managed kernel. |
| `src/StackProcessing.Core/StackProcessing.Core.fsproj` | StackChunk and specialized Stack*.fs files mix numerical work with windowing, cancellation paths, release and stage costs. References Chunk.Core, SlimPipeline, TinyLinAlg, StackProcessing.Cost, DIKU.Graph, Plotly.NET, BitMiracle.LibTiff.NET, PureHDF and a separate Zarr.NET project. Keep those dependencies outside the Rust kernel. |
| `src/StackProcessing/StackProcessing.fs` | Public facade selects implementations, workers, defaults and sometimes aliases. Capture this level in addition to the leaf when evaluating compatibility. Studio, command-line plans and optimizer remain consumers. |
| `lowlevel/CMakeLists.txt`, `lowlevel/lowlevel.cpp`, `Directory.Build.targets` | C++17 shared library links fftw3f and libtiff. C exports span TIFF, slab medians, convolutions, distance bands, resampling, Euler transforms and FFTW plans. Platform binaries are copied when present. StackIO also uses managed BitMiracle paths. An export alone does not establish a call site. |
| `qim3d/__init__.py`, package initializers, pyproject.toml and uv.lock | Python ≥3.12 with lazy submodules. SciPy, NumPy, scikit-image, Dask and dask-image drive many kernels. Other modules use specialized packages for tensors, thickness, mesh, codecs and optional deep learning. Named filter classes such as Threshold and Maximum are accessible beyond filters.__all__. Keep imports lazy and preserve classes, kwargs and objects in Python. |

### Which layer estimates memory?

**Observed.** I found no general per-operation preflight interface in the two Chunk.Core source files. There are several distinct forms of accounting.

| Source in StackProcessing | What it measures or predicts |
|---|---|
| `src/Chunk/Chunk.fs` 8–105 and 410–469 | ChunkStats tracks live and peak logical bytes and reference activity. create requests a byte array from ArrayPool, limits logical ByteLength to Int32 and records the requested count. Capacity may exceed that count. |
| `src/StackProcessing.Core/StackCore.fs` 285–397 and StackChunk.fs 19–45 | ResourceOps retain/release and report ByteLength, including summing components. Source stages have simple element-count estimates. |
| `src/StackProcessing.Cost/StackProcessingCost.fs` 55–95 and `src/SlimPipeline/SlimPipeline.fs` 951–989, 1442–1459, 2374–2384 | imageStageMemory combines voxel size and counts of input, output, work and retained images. Stages expose MemoryNeed and MemoryModel. Plan construction updates memPeak and checks available memory. |
| `src/StackProcessing.Probe/Probing.fs` 934–947 | Reports metadataPlan.memPeak alongside measured memory deltas, RSS and elapsed time. This is a pipeline probe. |

**Proposed division.** StackProcessing's wrapper chooses windows, retains overlapping inputs, rents output and any scratch, controls workers and checks its budget. Count unique simultaneous rental capacities, queued buffers, pin tables, runtime/codec costs and retained pool reserves separately from logical bytes. Record the known scratch formula alongside the implementation and test it. Rust enforces checked dimensions, offsets, non-overlap and actual lengths even for trusted callers. Ownership safety alone cannot bound allocation volume. For Python, account for the eager result and its owner. A future standalone stream will need its own admission policy when there is no host planner.

The [updated design](../DESIGN.md#plan-the-window-before-allocation) defers the original generic `Kernel::requirements` interface. The original example saw only one image description and a region. A reliable estimate for a conversion or binary operation also needs actual input and destination layouts, selected implementation, worker count, alias policy and possibly storage geometry. Introduce a private workspace calculation when the first variable-scratch kernel needs it. Consider exporting a query only when duplicating the calculation in wrappers becomes a demonstrated problem.

### Buffer and lifetime hazards

- `Chunk<'T>` has a managed byte array, length, Size, optional Index and SourceDepth, shared reference count and release closure. Its span starts at byte zero. An external subregion offset must be derived and checked. Preserve metadata through the wrapper. Avoid relying on the unchecked product preceding the current Int32 check. Test huge extents with tiny actual buffers.
- `StackMedian.fs` 1952–1968 pins multiple arrays and an output. `StackConvolve.fs` retains windows with separate emit and release ranges. Exercise both dense views and separately allocated planes in the first Rust neighborhood tests, then verify the pins through F#. A pointer table requires a lifetime per plane. A contiguous thick chunk can use one borrow. Never form a single slice across unrelated allocations. Release pins before pool return, including errors and cancellation.
- For dense views validate lengths and disjointness before creating Rust references. For future signed strides, check the lowest and highest reachable bytes with checked arithmetic, including element width. Reject overlapping mutable elements even inside one output. Specify empty axes, singleton axes, alignment, byte order, read-only views and conversion policy. Keep global 64-bit coordinates separate from addressable local offsets. Test negative strides and overlapping NumPy slices on fallback before broadening support.
- Keep the first ABI synchronous. Test version, descriptor size, status, panic/exception containment and release rules across Windows, Linux and macOS. NumPy owners must survive native use and concurrent mutation must be excluded before releasing the GIL. A future asynchronous Futhark call requires retained storage through completion and an explicit accounting of transfers, synchronization and runtime-owned output.

### One mask representation, two public types

**Observed.** [The Rust threshold loop](../crates/chunkprocessing/src/intensity/threshold.rs) writes exactly 0 or 1 to u8 storage. StackProcessing requires UInt8 masks. StackChunk.fs 1936–1951 uses bitwise binary operations and a nonzero mask predicate, while objectVolume rejects values outside 0/1. qim3d Threshold returns a Boolean array for NumPy input. The comparison still differs at equality.

**Storage probe.** With NumPy 2.5.5 I allocated a Boolean result of shape (2,2,3) and took a [dtype view](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.view.html). Both item sizes were one byte. The writable view had identical data address and shape, shared memory and byte strides (6,3,1). Writing the fixture's strict comparison as integer bytes reproduced the expected mask under a strict Boolean dtype and value comparison. This probe exercised NumPy storage only.

**Proposed adapter contract.** Define the mask byte domain as {0,1}. Keep comparison mode separate. Use u8 in Rust and uint8_t at the C boundary. Pin the active region of a rented F# `Chunk<uint8>` for the synchronous call. Avoid marshalled .NET Boolean arrays. For dense NumPy threshold, allocate the one required result and pass its bytes to the same loop.

```python
result = np.empty(source.shape, dtype=np.bool_, order="C")
destination = result.view(np.uint8)
# The private binding fills every element of destination with 0 or 1.
# Return result after a successful call.
```

The view creates a header only. Validate one-byte layout, alignment, length, strides, writable exclusive access and no input overlap before handing the bytes to Rust. Retain the owner and discard incomplete results on failure. Test the actual native address, guard bytes, dtype and equality cases through both adapters. Preserve qim3d's public interface. Arbitrary u8 images, 0/255 masks and packed bits need their own input policy. Never reinterpret arbitrary bytes as Rust bool.

### RGB and vectors without a mandatory packing step

**Observed.** StackProcessing has two relevant layouts. A plane with W × H pixels can occupy one packed `Chunk<uint8>` of Size (3W,H,1). A `VectorChunk<'T>` has a spatial size and separate component chunks, potentially unrelated allocations. In Chunk.fs 634–694, toVectorImage, vectorElement, vectorRange and appendVectorElement retain components. vectorSpan rejects this layout. toChunk rents a new interleaved buffer and copies. colorToVector3 at 776 also changes the mathematics, scaling u8 channels into f64 components.

StackIO.fs 808–878 decodes RGB TIFF to packed u8, then splits it into three pools. These payloads alone coexist at **6WH bytes** during that step. Writing a vector packs again, whereas the packed writer can pass through its existing data. The F# helper in ChunkFunctions.fs 3190–3245 already applies axis convolution one component at a time. This gives a practical route to reuse scalar kernels.

**Zarr takes a different path.** StackIO.fs 1049–1095 and 2621–2770 require a five-axis TCZYX resolution level and select a time point and channel for scalar planes or thick chunks. The located path sets Components to one (2952–2962) and the located writer rejects other counts (3522). No automatic RGB packing was found on this route. Three selected channels can represent independent measurements. Only combine them as RGB with explicit semantics. qim3d/io/_ome_zarr.py 309 declares ZYX on export. Check actual files and metadata before claiming interoperability. Map singleton T/C in an adapter when appropriate without reshaping pixel storage.

The same reader illustrates three memory costs. Plane and thick helpers copy returned bytes into rentals. At 2985–3021 full located chunks decode into the active destination, while partial chunks use separate decoded data and a copy. At 885–896 and 3054–3058 collectZarrChunks materializes every chunk reference before filtering by T/C origin. For petabyte-scale inputs iterate coordinates on demand, validate chunks spanning multiple T/C indices, and measure metadata growth as well as payloads.

qim3d has several conventions. overlay_rgb_images uses a trailing channel axis. tests/processing/test_structure_tensor.py expects (3,Z,Y,X) or (3,3,Z,Y,X) eigenvector results. The latter is a 3D field with two component indices. Generic SciPy calls can process every array axis. In a wheel probe using zeros of shape (3,5,3) with red 255 at (1,2), maximum(size=3) gave [255,255,0] at that pixel, versus [255,0,0] with axes=(0,1). A width or extent of three cannot establish channel semantics.

**Proposed priority.** Preserve StackProcessing speed, memory and its existing layout at the .NET boundary. Do not normalize its chunks to a Python array convention.

| Input or destination | Direct path to evaluate |
|---|---|
| Packed RGB8 | Borrow one region. Map stored width 3W to logical W after validation. Describe row, pixel and component byte strides as 3W, 3 and 1 for dense rows. Support a packed loop or strided component access without splitting. |
| Independent scalar planes or vectors | Borrow matching component chunks directly. Start with one scalar call per independent component. For joint operations such as dot or magnitude use a bounded table of validated views, one per component, with independent leases. Pin outputs too. Never infer a common base address. |
| NumPy arrays | Resolve semantics per callable, including explicit axes, leading or trailing components and scalar ND filtering. Borrow compatible strides and write directly into the requested result layout. Keep the existing Python route for unsupported combinations. Any required staging belongs to the requesting adapter and must be measured. |

Keep spatial rank separate from component shape and order. Check overlapping output components, repeated read-only inputs, per-plane active lengths, alignment, padding and component order. Avoid forming overlapping mutable Rust slices for interleaved channels. Benchmark the existing F# path as the comparator. A Python layout constraint cannot justify adding a full packing pass on the .NET path. Account for format conversions at actual codec boundaries separately from binding copies.

## Compatibility findings that affect results

| Design topic | Evidence and consequence |
|---|---|
| Gaussian support | The design correctly quotes StackConvolve.fs 892 for a helper. StackChunk.fs 1266 uses it for vector smoothing with unspecified positive radius. Public StackProcessing.fs 779–805 instead rounds ceil(2σ+1) up to an odd window then halves by integer division. At σ=2 the public radius is **2**, the helper **6**, and [SciPy Gaussian](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.gaussian_filter.html) defaults to **8**. Resolve the specific entry point before sizing halos. Test pass order, integer intermediate rounding, zero extension versus reflect and explicit radii. |
| Threshold | The pinned F# driver calls thresholdToUInt8Chunk, also used by public threshold. thresholdBinary itself accepts u8. thresholdNative is a managed same-type path. For integral input the public route ceilings and clamps the level, so a level above 65535 can still select u16 maximum. Restrict the starter to its documented domain. API Otsu uses histogram midpoints and accepts a singleton. qim3d.operations.threshold rejects a constant volume. Keep estimation and application separate. |
| Maximum | StackChunk.fs 1901 compares two inputs, exposed as maxOfPair. There is no matching F# spatial maximum reference. Use qim3d and a hand oracle for the new operation. [SciPy maximum](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.maximum_filter.html) defaults to reflect. For centered size 3 on u16, edge duplication, clipping and adding zero can give the same maximum. Test the requested coordinates/halo separately and use an asymmetric or signed follow-up to distinguish borders. |
| Python dispatch | The qim3d filter module at lines 380–396 retains intermediate objects. Lines 492–668 validate size/footprint before delegating, and Dask computes eagerly. Missing size and footprint raise ValueError in the Median/Maximum/Minimum constructors versus RuntimeError in the functions. Preserve output identity, validation order, saved references, dtype and failures. Select the path before any writes. Keep unsupported combinations on the original route. Assert which backend ran. Never retry a partially written job. |
| Meaning of a chunk | A processing tile can change without altering a local answer when it reads real neighbors. An FFT batch length in StackFFT.fs 469–496 changes the transform domain. Define scientific parameters separately from execution tiling. The same applies to sampling, random streams and ordering of reductions. |

### Bounds need evidence for each route

The [worked budget](../DESIGN.md#worked-memory-budget) illustrates shared input storage. Add the selected algorithm's actual scratch to that calculation. `lowlevel.cpp` 252 allocates a median scratch vector and 1785–1786 allocate two full window distance arrays plus line work. Several C exports return void and use int products. A retained specialization needs explicit overflow, allocation, failure and exception handling, plus a measured advantage including pinning.

Three apparent streaming cases illustrate why the planner needs actual lifetimes.

1. `StackConnectedComponents.fs` 385–416 accumulates **all** labeled slabs before stitching. Compact tables also have Int32 limits. For a strict cap consider external provisional labels, bounded equivalence processing and deterministic remapping, or decline the job. Checking partition equivalence alone misses observable Python IDs.
2. `StackAffineResampler.fs` 224–250 collects all input slices and constructs an output list. Derive inverse-mapped source bounds per output tile before advertising a bounded variant.
3. `StackBias.fs` 316–365 collects lists before inferring depth. Supply source geometry up front or explicitly plan for a second pass. Preserve original indices during subsampling.

Storage should follow the first borrowed-buffer proof. Separate raw file offsets from logical indices. Test odd shapes, short reads, byte swapping, TIFF partial strips, Zarr partial chunk updates, metadata and abort behavior. Budget decoder scratch, prefetch, slow writers and temporary storage. A Python eager array consumes its full size regardless of tile size. Virtual stacks can be format-specific objects tied to an open file.

## Test evidence and speed

StackProcessing.Tests.fsproj compiles ChunkTests.fs (74 testCase declarations) and Tests.fs, whose Expecto runner selects chunkSuite. StackProcessingCorrectnessTests.fs and StackProcessingSupportTests.fs are present but excluded from this compile list. Historical SimpleITK comparisons are leads for fixture design. qim3d's pytest filter examples compare function and class on random 2D data. This can miss a shared implementation error. Add independent exact cases, invalid destinations and non-cubic seams. See the [inventory](INVENTORY.md) for individual tests.

StackProcessing's benchmarks/README.md separates wall time, internal time and peak RSS. Its inclusive threshold, approximate morphology footprints and direct Python/SciPy routes illustrate why a benchmark name alone cannot establish compatibility. Reuse the measurement distinctions. Keep matching reference results versioned and run ChunkProcessing alone in routine checks as described in the [benchmark plan](ROADMAP.md#performance-and-memory-tests).

## Licensing and attribution

| Evidence | Implication for migration |
|---|---|
| Tracked [MPL-2.0 text](../LICENSE), §§3.1–3.4 and Exhibit A, also [Mozilla's text](https://www.mozilla.org/en-US/MPL/2.0/) | MPL-2.0 is the proposed project choice. Confirm coverage, contributor rights, notices and package metadata before release. For covered files retain notices, distribute covered source and modifications under MPL, and tell binary recipients how to get that source and license. Track source corresponding to each wheel and NuGet release. |
| At the original 291d7e5 pin there was no tracked top-level license. [27da9d6](https://github.com/sporring/stackProcessing/blob/27da9d61b87eb19ef5c9a8c1eab36496ef986897/docs/LICENSING.md) adds MPL-2.0 for covered first-party code and explicitly excludes lowlevel/lowlevel.cpp pending review. | Record rights for F# and C++ separately, including other contributors and incorporated code, before translating or importing source. Keep provenance, revision and applicable notices. The developer's authorship is relevant evidence. Avoid inferring a grant for every file or bundled asset. |
| [qim3d LICENSE](https://github.com/qim-center/qim3d/blob/6bebbc454d45f562ebd219231e6bccadf95a6c1c/LICENSE) is MIT, copyright 2023 QIM | Include its copyright and permission notice with copies or substantial portions. Track external origins too, including the interactive-unet slicer credited to William Laprade in _slicing_operations.py 315 and pydicom example attribution in _saving.py 229. Review datasets separately. |
| Existing lowlevel links [FFTW](https://www.fftw.org/faq/section1.html) and [LibTIFF](https://gitlab.com/libtiff/libtiff/-/raw/master/LICENSE.md) | FFTW offers GPL and separately licensed terms. Resolve distribution terms before linking or bundling. Split unrelated kernels from FFT and codec dependencies. Preserve LibTIFF copyright, permission and applicable LZW/Berkeley notices and observe name-use restrictions. Check exact versions and transitives on each platform. |

The tracked SimpleITK archive in StackProcessing, Python dependencies, fixtures, and any future generated backend runtimes each need their own provenance if distributed. The starter has no runtime dependencies. Its locked test dependencies are a separate inventory from a shipping artifact.
