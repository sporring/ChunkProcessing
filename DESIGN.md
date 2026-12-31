# ChunkProcessing

*Scalable multidimensional image processing beyond RAM.*

**Design proposal · 19 December 2026 · StackProcessing and qim3d**

See the [release definition](notes/RELEASE.md) for the subset targeted by 0.1.0 and the [API guide](docs/API.md) for implemented interfaces.

> An algorithm operates on a logical image region independently of its physical partitioning. The caller determines storage, lifetime, scheduling and execution granularity. ChunkProcessing determines numerical computation and required input support.

For example, the [axis pass](spec/operations/axis-pass.md) reports which global Z planes an output needs. Rust can borrow those planes from one allocation or several pooled chunks. The current .NET adapter takes separate full XY plane records. Only a physical image boundary clips the support. A partition boundary never changes the numerical result of that pass.

ChunkProcessing is a proposed independent Rust library for reading, processing and writing scientific images. The design covers images that fit in a single buffer and datasets that span petabytes. Both use the same operations on bounded regions. The plan includes Python and .NET bindings and prebuilt packages for Windows, Linux and macOS.

The project will extract reusable image operations from StackProcessing and supply a drop-in computational backend for qim3d. Start with portable Rust, retain proven C++ specializations and evaluate Futhark one operation at a time.

**The first release should prove two things.** An existing qim3d script produces the same observable result after a normal installation. A StackProcessing pipeline processes a dataset larger than RAM without allocating the entire image or copying pixels at each language boundary.

[Scope](#scope) · [Image model](#image-model) · [Compatibility](#compatibility) · [Architecture](#architecture) · [Memory](#memory) · [Execution](#execution) · [Storage](#storage) · [Porting](#porting) · [Release gates](#release-gates) · [References](#references)

## Scope

| Project | Owns | How it works with ChunkProcessing |
|---|---|---|
| ChunkProcessing | Image views, numerical kernels, required input regions and kernel workspace bounds | Runs synchronously on caller buffers. Optional region I/O and a future standalone executor would be separate callers of the same kernels. |
| StackProcessing | F# pipeline language, Studio, optimization, scheduling and pooled buffers | Supplies a window of data and a destination, then returns buffers to the pool after their last use. |
| qim3d | Python API, domain objects, visualization, machine learning and user workflows | Selects compatible native operations internally. Existing scripts keep their imports, arguments and results. |

StackProcessing and qim3d can adopt and release changes independently. Each can use the library without installing the other. When their layouts differ, preserve StackProcessing's direct path through pooled storage and handle Python-specific conventions in the adapter or original implementation.

| Priority | Commitment | How to tell it works |
|---|---|---|
| 1 | Preserve existing qim3d behavior | Run unchanged user scripts and the upstream tests with the original and accelerated implementations. |
| 2 | Bound peak memory for streaming jobs | Have the host budget live buffers before launch. Measure the complete path, including readers, queues, workspaces and writers. |
| 3 | Preserve the acquired representation | A native-endian UInt16 volume can move from decoder through a same-type operation to encoder without a full-volume cast, transpose or repack. |
| 4 | Make installation routine | Ship tested Python wheels and .NET native assets for Windows, Linux and macOS. Users need no compiler, manual linking or GPU. |
| 5 | Let kernels evolve independently | A backend can be added, compared, disabled or removed without changing user programs or file formats. |

Start with scalar UInt8, UInt16, Int32 and Float32, including explicit binary-mask conventions. Add signed camera formats, UInt32 labels, Float64, complex and multicomponent data as their consumers are ported. An unsupported native combination keeps its existing implementation.

qim3d delegates general-purpose dtype conversion to NumPy. Specify [mixed input and output types](spec/scalar-types.md#qim3d-dtype-policy) per operation when required for computational precision or memory efficiency. StackProcessing retains its [explicit span casts](spec/operations/typed-spans.md).

## Image model

An **image** assigns a sample value to each point on a discrete grid. A **grid** defines where the samples lie. Two images can share a grid while storing different values, such as intensities and segmentation labels. A **volume** is a three-dimensional image. This use of *image* follows the multidimensional conventions of [ITK](https://docs.itk.org/projects/doxygen/en/latest/classitk_1_1Image.html) and [SciPy](https://docs.scipy.org/doc/scipy/tutorial/ndimage.html).

The model is N-dimensional. The initial implementation targets ranks 1 through 4. Each operation and storage adapter declares the ranks, axis choices and sample types it supports. Existing client APIs retain their own accepted inputs.

| Rank | Example | Conventional dense order | Example processing region |
|---|---|---|---|
| 1D | Line profile | `[x]` | An interval of samples |
| 2D | Microscopy image | `[y, x]` | A rectangular tile |
| 3D | Tomographic volume | `[z, y, x]` | A block or stack of planes |
| 4D | Time series of volumes | `[t, z, y, x]` | A spatial block over one or more time points |

A **plane** is an XY image, either standalone or at a fixed Z in a volume.
Use `plane` in Rust operation names for that spatial meaning. A Rust
**slice** such as `&[T]` describes contiguous storage and has no spatial
shape by itself. A slice might hold part of a row or an entire volume.

### Spatial indices and Cartesian components

Use the rank of the image to choose the spatial problem. A standalone
`Shape<2>` image has only X and Y neighbors. A depth-one `Shape<3>` volume
retains a Z axis with the operation's usual singleton and exterior rules.
Streaming one output plane from a volume preserves its 3D support. Use a
descriptor-only adaptation to share a kernel where omitting Z is exact.
Where rank changes the mathematics, such as a Hessian or corner response,
compute the corresponding [planar operation](spec/operations/planar.md).
For planar hole filling the XY border closes background regions. This rule
belongs to that operation alone. It adds no exterior samples to distances
or filters and never applies at an internal storage seam.

> **Expose mathematical coordinates in XYZ order throughout the public interface, retain ZYX for image storage and indexing, and use named components wherever ambiguity arises.**

In Rust, `Vector3` groups XYZ components. `Matrix3` stores three Cartesian
rows and acts on column vectors. `SymmetricMatrix3` stores six independent
entries. A scalar or a fixed-size eigensystem can return by value. Reserve
`_into` for operations that write caller-owned destinations. These rules
also apply when every component is an independently borrowed field.

A point describes a location. Use `Point3<T> { x, y, z }` when returning
3D keypoints. Use `point.xyz()` for Cartesian coordinates and `point.zyx()`
for array order. These operations only reorder three values. They preserve
the coordinate type, units and origin. A list of points can follow image
scan order (X fastest) regardless of how each point names its components.

For subpixel geometry, `Point2<f64>` and `Point3<f64>` locate points
relative to sample centers. A measured surface ends at the physical
sample boundary. [Display caps](spec/operations/surface.md) form a
separate output, clipped to those faces. This keeps synthetic triangles
out of measurements and prevents closure at streaming seams. The host
decides which tiles touch the global boundary and when to emit caps.

[Drawing](spec/operations/drawing.md) tests contact with closed sample
cells. Two adjacent cells can both touch a primitive even though their
array indices belong to disjoint half-open regions. A detector can emit
a batch from a single cell layer directly to its two neighboring output
planes. The host retains those planes until their last contributing layer.
This schedule needs no global Z sort. For geometry from other sources,
plane bounds, an order check and in-place sorting are available separately.

Use `[z, y, x]` to locate a voxel in a volume. In dense storage, adjacent
X samples are contiguous. At that voxel a gradient has components
`[dx, dy, dz]` in a right-handed Cartesian basis. A symmetric matrix uses
the same basis for both rows and columns. Its six independent entries
follow the upper triangle row by row, `[xx, xy, xz, yy, yz, zz]`.
Each component can occupy its own ZYX volume.

When an operation returns derivatives in array-axis order, document that
order explicitly. Map component references to Cartesian order at the
interface to linear algebra. This preserves the spatial layout and avoids
copying or transposing pixel data. See the [API conventions](docs/API.md#spatial-indices-and-cartesian-components).

### Regions and chunks

A **region** is a rectangular selection specified by a start and extent on every axis. Use half-open index intervals `[start, start + extent)`. A **chunk** is a bounded portion of an image that can be accessed or processed as a unit. Three boundaries can differ in one job.

- A **storage chunk** is the unit a reader or writer retrieves, decompresses or updates.
- A **processing chunk** has a valid output region and may require extra input samples around it. These neighbors form the **halo**. A [borrowed window](#borrowed-halo-windows) can provide them across chunk boundaries.
- A StackProcessing `Chunk<'T>` is a managed payload with its own lifetime. A window of several payloads can supply the input for one operation.

The executor maps between these boundaries within the memory budget. Changing the chunk shape must preserve the operation's specified result, including at the seams.

**Axes carry meaning.** A fourth axis may represent time, an acquisition parameter or another coordinate. A vector-valued sample may have several components at one grid point. Preserve these distinctions in the descriptor. Each adapter resolves which axes an operation processes according to the caller's API.

For example, a 3 × 3 × 3 spatial maximum on `[t, z, y, x]` has radius `[0, 1, 1, 1]`. It reads neighboring planes within one time point. A temporal maximum needs a radius along `t`. Only use the spatial interpretation when it matches the requested operation.

### Binary images

Binary is a logical pixel type. [Binary views](spec/operations/binary-images.md)
borrow whole rows stored as bytes or packed UInt64 words. Keep logical
width explicit. Raw UInt8 intensities require a predicate or validation
before admission as canonical masks. NumPy bool can be borrowed as bytes
with nonzero truth. Encoding is explicit and independent of the operation's
threshold equality, footprint and boundary rules. The caller chooses when
to retain packed storage and when to convert at a consumer boundary.

## Compatibility

### Numerical decisions

For new operations, specify the mathematics and conversion points before
choosing an implementation. Follow the [acceptance criteria](spec/numerics.md#acceptance-evidence).
Keep public parameters, axis order, boundaries, dtype, ownership and
failure behavior explicit. Compare SciPy and other libraries separately.
A traversal-dependent or platform-specific result needs investigation
before it becomes a requirement. A change to an existing result needs
a fixture, a documented reason and an explicit adoption decision in
the affected consumer. Installing a backend should never silently
select a different overflow or missing-data policy.

### The qim3d user contract

Keep the existing `qim3d` package and its public Python functions. Integrate the native extension through a private adapter inside qim3d. A user who installs or upgrades qim3d should be able to keep this code verbatim.

```python
import qim3d

volume = qim3d.io.load("sample.tif")
smooth = qim3d.filters.gaussian(volume, sigma=1.5)
level = qim3d.operations.threshold(smooth, method="otsu")
objects = qim3d.segmentation.connected_components(smooth > level, connectivity=1)
qim3d.io.save("labels.tif", objects.labels)
```

This example defines compatibility for an existing, materialized workflow. Individual calls can move to Rust at different times. The existing workflow must require no new import, array class, keyword, backend switch or pipeline rewrite.

Use [qim3d 1.7.0](https://pypi.org/project/qim3d/1.7.0/) as the initial reference. Freeze the dependency versions and test supported upgrades separately. Track each public operation and supported parameter combination in a machine-readable compatibility matrix. For each row, record the reference callable, input kinds, defaults, output contract, error behavior, numerical tolerance, implementation, fallback and tests.

| Existing surface | Behavior the adapter must preserve | Porting consequence |
|---|---|---|
| `filters.gaussian(volume, sigma, dask=False, chunks="auto", **kwargs)` | Keywords forwarded to SciPy or Dask, dtype, output arguments, axes, mode and radius | Start with dense NumPy Float32 and a precisely defined subset. Keep other calls on the reference path. |
| `filters.Gaussian` and `filters.Pipeline` | Callable objects, order, user callables and saved intermediate outputs | Replace computation under the function. Fusion must preserve observable intermediates and rounding. |
| `filters.sobel(vol, dask=False)` | Magnitude over the applicable axes and existing dtype arithmetic | A single-axis Sobel benchmark does not establish parity. |
| `filters.median`, `minimum`, `maximum` | Size versus footprint, origin, border modes and validation errors | Test even and asymmetric footprints, including invalid calls. |
| `morphology.dilate` and related operations | Grayscale morphology with the requested kernel | Keep the original route for these calls. The StackProcessing binary approximation has a different footprint and border contract. |
| `operations.threshold` | Returns a Python float. Respect the method, subsampling and constant-volume error. | Separate threshold estimation from applying a threshold to produce a mask. |
| `segmentation.connected_components` | A `ConnectedComponents` object with compatible labels, indexing, sizes and methods | Keep the Python object. Reconcile cross-block labels and reproduce observable numbering before enabling native dispatch. |
| `io.load` and `io.save` | Paths, metadata tuples, virtual stacks, dimension order, overwrite rules, progress and warnings | Keep existing readers and writers until the corresponding native path passes all relevant tests. |

**Dispatch rule.** Validate as the current function does. Select the accelerated path only when the entire request is supported. Preserve legacy behavior for unsupported parameter combinations, subclasses, nonstandard strides or specialized objects. Decide before allocating or modifying the destination. Propagate real I/O, allocation and execution errors with the established Python semantics. Retrying after a partial write risks corrupting results.

Keep an internal reference-only switch for CI and emergency rollback. Tests must also assert that intended native calls actually reach the native backend. A suite that always falls back can otherwise pass without exercising the port.

**Large-result limit.** A function that promises an eager NumPy array still owes the caller that array. Tiling can bound scratch memory but cannot eliminate the result. In 1.7.0 the Gaussian Dask path calls `.compute()`. Preserve that behavior. Use existing virtual or destination-based interfaces where supported. Leave streaming and storage outside the Python binding. Never silently substitute a lazy proxy or temporary disk file.

### The StackProcessing contract

Keep the existing `Chunk<'T>` payload and stage signatures during migration. The public starting point is the current [Chunk implementation](https://github.com/sporring/stackProcessing/blob/291d7e53f7540de3c8618dc178d4aeae9e080af4/src/Chunk/Chunk.fs). Extract computation from chunk-local functions first. Keep window ownership, cost models and stage composition in F#.

1. Retain the chunk for the whole call. Validate `Size`, scalar type, offset and `ByteLength`. A pooled array's capacity may exceed the active image length.
2. Pin only while native code needs the data. Pass the pointer and validated descriptor. Keep the existing typed `Span<'T>` view for managed paths.
3. Prefer writing directly into another rented chunk. Preserve its index, source depth and the valid region. Return buffers to the pool exactly once after every consumer has finished, including cancellation and failure.
4. For a list of independent planes, retain the rolling window in F# and lend its plane descriptors to Rust. For a thick contiguous chunk, use a single view. A list of pointers cannot masquerade as one dense 3D allocation.
5. For an asynchronous device job, use owned memory or a retained lease with an explicit completion event. A scoped pin must never expire while native work can still access it.

A native-backed chunk can be added later for outputs owned by Futhark or another runtime. First audit code that indexes `Bytes` directly. A native pointer cannot implement the managed `byte[]` contract by itself.

### Choose defaults for speed and bounded memory

When ChunkProcessing defines a default, choose the fastest option with the smallest working set for the operation. Compare realistic streaming shapes, including thin slabs and partial rows. Count retained input planes, scratch per worker, copies and allocations as well as throughput. When the fastest route needs more live memory, keep the low-memory route as the default and document the measured tradeoff before offering a faster option.

Choose one stable mathematical default per operation. The result must be independent of processor, worker count, available RAM and partitioning. Optimize the traversal of adjacent samples and reuse borrowed rows. Apply a boundary rule only at a physical image edge. Never allocate a padded image just to implement a boundary condition.

* For zero-exterior convolution, skip out-of-domain taps. For [median](spec/operations/median.md), zeros contribute to the rank and must be counted. The [measured median default](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/MEDIAN.md#boundary-default) is zero exterior.
* For radius-one extrema, clipping the neighborhood already gives the reflected result because repeating an edge value cannot change the extremum. Adding zeros could change the result.
* Keep explicitly requested modes and named operations such as reflected Gaussian. Do not silently substitute a smaller kernel, drop in-domain halo samples or change precision to save time.

### Keep client defaults in the adapters

Resolve each client's defaults before selecting the halo. At sigma 2, the [StackProcessing public Gaussian filter](https://github.com/sporring/stackProcessing/blob/291d7e53f7540de3c8618dc178d4aeae9e080af4/src/StackProcessing/StackProcessing.fs#L779) defaults to a five-sample window, so it needs two neighbors per side. The [Gaussian radius helper](https://github.com/sporring/stackProcessing/blob/291d7e53f7540de3c8618dc178d4aeae9e080af4/src/StackProcessing.Core/StackConvolve.fs#L892) used in vector smoothing gives six. The usual qim3d NumPy path delegates to [SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.gaussian_filter.html), whose four-sigma default gives eight. Preserve explicit radii, rounding, pass order, boundaries and intermediate dtype rules.

Likewise, StackProcessing's `thresholdBinary` uses `>=` and byte-valued output, while qim3d's `filters.Threshold` applies `>`. Equality at the threshold is a required test case.

## Architecture

### Independent project and packages

Use `chunkProcessing` for the repository, `chunkprocessing` for the Rust crate and Python distribution, and `ChunkProcessing` for the .NET package and namespace. These are proposed identifiers. Existing qim3d users continue to `import qim3d`.

Keep the image model and processing contracts in this project. The published [`chunknd` source archive](https://static.crates.io/crates/chunknd/chunknd-0.0.1-placeholder.crate) at `0.0.1-placeholder` contains a test stub and exposes no storage traits to implement. ChunkProcessing can proceed independently. If a compatible Rust storage interface emerges, implement it through an adapter. If users need N5 support, evaluate [rust-n5](https://github.com/aschampion/rust-n5) as a format adapter behind the same region I/O interface. Neither project is a prerequisite for the first release.

### Call paths

```mermaid
flowchart TD
    Q["Existing qim3d functions and objects"] --> P["Python · NumPy whole arrays"]
    S["StackProcessing stages and windows"] --> N[".NET binding · P/Invoke"]
    P --> C
    N --> C["Versioned C ABI"]
    C --> R["ChunkProcessing · Rust"]
    R --> I["Region readers and writers"]
    R --> M["Borrowed windows and workspace bounds"]
    R --> K["Kernel selection and execution"]
    K --> A["Portable Rust CPU"]
    K --> B["Selected C++ kernels"]
    K --> F["Optional Futhark CPU or GPU"]
```

Use one Rust implementation of view validation and kernel execution. [Python](spec/python.md) uses ctypes and .NET uses P/Invoke against the same Rust C ABI. This adds no C implementation, extra runtime or pixel copy. Python supplies complete arrays and caller-owned results. Keep chunk lists and halo scheduling out of the Python interface. Existing qim3d Dask execution stays in the client. Consider PyO3 only for a measured benefit or packaging need. Both bindings run the same fixtures. Keep Rust generics, C++ classes, F# lists, Python objects and Futhark contexts private to their respective layers.

| Proposed repository area | Responsibility |
|---|---|
| `crates/chunkprocessing/` | Image descriptors, views, owned buffers, operation contracts, validation and CPU reference kernels |
| `crates/chunkprocessing-io/` | Region sources, sinks, storage capabilities, metadata and codecs |
| `crates/chunkprocessing-ffi/` | Versioned C header, opaque handles, status codes, diagnostics and release functions |
| `bindings/python/` | NumPy exchange, ownership, internal qim3d adapter tests and wheel builds |
| `bindings/dotnet/` | Typed .NET wrappers, scoped pinning, safe handles, F# integration tests and NuGet packaging |
| `backends/cpp/`, `backends/futhark/` | Optional implementations behind the same operation contract |
| `tests/`, `benchmarks/` | Shared fixtures, reference outputs, memory traces, packaging tests and performance history |

Start with these responsibilities as modules where practical. Split crates when dependencies, packaging or build isolation justify it.

## Memory

### Automatic and caller-managed workspace

> Memory management should be explicit when requested and automatic otherwise, with predictable bounds in both cases.

For whole-image filters, labeling, distance transforms and interpolation,
make the ordinary call manage temporary
storage. The caller still lends the input and supplies the destination.
Offer a `required_workspace` query in documented element units and a
`_with_workspace` method for callers that pool storage or repeat a computation.
Prepared windowed methods take caller workspace directly so a streaming
host can budget one buffer per worker and reuse it across slabs.

Both routes share the numerical implementation. Validate layouts and sizes
before allocating, skip allocation when no scratch is needed and return a
workspace error before writing if storage is unavailable or too small.
Document when scratch grows with the volume. Keep sizing and explicit workspace variants in the streaming and advanced
reference sections. Describe storage costs even for automatic calls. Caller
state that survives a call, such as occurrence ranks, stays explicit.

### One buffer contract

| Object | Purpose |
|---|---|
| `ImageDescription` | Rank, 64-bit extents, axis names and roles, scalar type, components, spacing, origin, direction, units and optional metadata |
| `View` and `ViewMut` | Borrowed data, active byte range, logical offset, signed byte strides, alignment, memory location and access permissions |
| `ImageBuffer` | Owned storage with an allocator-specific release action, logical length, reserved capacity and lifetime |
| `ImageSource` and `ImageSink` | Read or write a region of a potentially much larger dataset |
| `ExecutionContext` | Host and device budgets, worker allowance, workspace, cancellation, backend policy and diagnostics |

Use native-endian scalar values in computational buffers. Describe each view with its actual rank, shape and byte strides. The dense examples above use X as the fastest spatial axis. Translate StackProcessing's `(width, height, depth)` metadata to `(depth, height, width)` without moving pixels. Preserve singleton axes, including the distinction between `[y, x]` and `[1, y, x]`. Describe planar and interleaved components explicitly. Keep spatial transforms independent of array indexing.

Pass the rank and bounded arrays of extents and strides across the C ABI. A region has the same rank as its image. Validate each axis and calculate the reachable byte range with checked arithmetic before borrowing storage. Keep global index coordinates separate from local buffer offsets so a small window can address a region far into a large dataset.

Use fixed-width C integers for pixel values, dimensions and offsets, signed 64-bit strides, and an ABI version and descriptor size. Distinguish F# `float32` from `float`, which is double precision. Specify mask values, complex layout and units. Avoid C `long`, implicit Boolean marshalling and language-specific structure layouts in the ABI.

Check products, offsets, address ranges, alignment, overlap, lifetime and write permissions before constructing native views. Handle zero extents deliberately. A full image may exceed the addressable size of a managed array. StackProcessing's current chunk byte length must fit an `Int32`. Reject an oversized individual request or tile it before allocation. Include pooled capacity when budgeting resident storage.

### Borrowed halo windows

**A halo specifies which samples a kernel must be able to read.** Those samples can already be in the preceding, current and following chunks of a stream. For StackProcessing, borrow those samples in place and write only the requested output into a separate destination. Avoid both assembling a padded input and cropping an expanded result.

**Existing precedent.** In StackProcessing, [Window](https://github.com/sporring/stackProcessing/blob/291d7e53f7540de3c8618dc178d4aeae9e080af4/src/SlimPipeline/SlimPipeline.fs#L13) separates the list of items, the range to emit and the count to release. [StackCore](https://github.com/sporring/stackProcessing/blob/291d7e53f7540de3c8618dc178d4aeae9e080af4/src/StackProcessing.Core/StackCore.fs#L414) retains overlapping items during parallel work. For [Z convolution](https://github.com/sporring/stackProcessing/blob/291d7e53f7540de3c8618dc178d4aeae9e080af4/src/StackProcessing.Core/StackConvolve.fs#L758), the [F# helper](https://github.com/sporring/stackProcessing/blob/291d7e53f7540de3c8618dc178d4aeae9e080af4/src/Chunk/ChunkFunctions.fs#L3046) pins the individual buffers and passes pointer tables. The [C++ loop](https://github.com/sporring/stackProcessing/blob/291d7e53f7540de3c8618dc178d4aeae9e080af4/lowlevel/lowlevel.cpp#L995) reads across planes at the same XY index. The tables copy addresses only. The existing stage can also supply allocated zero planes at physical boundaries.

**Proposed contract.** Give the kernel the full image extent, the valid output region and read-only access to the required input. For an output interval `[a,b)` with left and right halo widths `l,r`, the logical input interval is `[a−l,b+r)`. Compute this per active axis with checked arithmetic. Resolve out-of-image coordinates by the operation's border policy. Reflection can reuse the same plane, constant padding can supply a value, and wrapping may require a distant chunk. An internal seam always needs the real samples. Reject incomplete coverage before writing.

#### One operation on a chunk or a list

The [implemented Rust interface](spec/windows.md) stores global extent in the input window and the requested output box in the destination view. A single kernel call covers all three storage arrangements below. Resolve ownership at the coarsest granularity permitted by the sampling rule. Borrow an intersected run for pointwise work, up to four input rows for trilinear resize and a bounded set of plane references for local stencils. Check cached references whenever a mapping can cross an owner boundary within a row. A reference never extends the lifetime of a host rental. See the [layout comparisons](benchmarks/layout/README.md#traversal-across-operations) and [shared convolution plane loop](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/WINDOWS.md).

**Proposed core contract.** A neighborhood operation takes a borrowed input window, the global image extent, the requested output box and a disjoint destination. The host chooses which owners to retain. The image core resolves reads across entries. No caller needs to construct a larger image to use the operation.

| Input | Meaning | Execution |
|---|---|---|
| `Singleton` | A single view `a` or a one-view list `[a]` | Access the view directly, including when it has strides or a global offset |
| `Slabs` | An ordered list along one declared axis, with matching extents and origins on every other axis | Walk consecutive intervals, allowing uneven thickness |
| `Grid` | A local rectangular array of views indexed along several axes | Resolve neighboring tiles or subvolumes by their grid coordinates |

For one full XY output at global Z, [PlaneWindow](spec/windows.md#full-xy-plane-windows)
records the logical volume dimensions and first Z of a borrowed table.
For binary morphology, `BinaryPlaneWindow` carries the same coordinates
and identifies canonical byte or packed storage. One pass takes a matching
`BinaryViewMut<2>` and selects the kernel before entering the pixel loops.
The same input can serve several output coordinates. Each call checks
the required interval and selects only those entries. Keep the table
small when extra coverage would extend the lifetime of pooled buffers.
Use the general `Window` for thick slabs, partial XY coverage and grids.

When the input is known to be one volume, pass a `View` to the [short Rust call](spec/operations/volume.md). For partial results use `apply_windowed` or `*_windowed_into` with a reusable `Window::whole`. The [binding pair](spec/bindings.md#whole-volumes-and-z-windows) accepts full arrays or explicit Z slabs. Rust owns the traversal. For a caller-supplied list, recognize a singleton once during window construction. Reuse the validated window across output regions while the borrows and coverage remain valid. Check the required support for each output. Rebuild the window when the available owners change. Never retain extra planes solely to avoid rebuilding a descriptor.

Share the numerical kernel across layouts wherever this preserves performance and memory use. Before consolidating paths, compare each affected layout with its own baseline, including setup and repeated small outputs in a sweep. Require equivalent results, no repeatable slowdown beyond measurement noise and no increase in scratch, retained storage, copies or allocations. Keep a specialized loop when it has a measured advantage. Inconclusive timings warrant more measurements before removing a fast path.

Each descriptor carries global origin, extent, strides and active byte range. The output box determines which samples to emit. It may start or end inside an entry and span several entries. There is no distinguished middle element. A one-sided morphology pass, a clipped edge and a halo wider than one entry all follow the same rule.

For a nonempty output, validate the entire required footprint before writing. Reject empty, unsorted, gapped or overlapping logical ranges, mismatched grids or types, invalid spans and any writable overlap. A single chunk at an internal seam is insufficient if a required neighbor is absent, even when passed as `[a]`. Only the **global** boundary invokes the operation's exterior rule. A reflected coordinate can read the same physical sample repeatedly. Never use pointer arithmetic to cross allocations.

Use `Window::singleton(domain, view)` for one view and `Window::whole(data, shape)` for a complete contiguous buffer. Singleton, slab and grid windows share the same numerical contract. Dispatch once at the call boundary. Singleton and slab callers need no grid index, auxiliary allocations or per-sample layout checks. Advertise supported layouts per operation. Reject an unsupported layout before writing or let the adapter select the original client path.

#### Physical boundaries in a stream

For full XY planes the caller can supply a complete Z neighborhood for
each output batch and request only the valid center. StackProcessing's
keypoint stages already use this arrangement. They set the XY rule on the
plane kernel, order the borrowed Z planes and rebase the local Z indices.
This works for local stencils when every consumed tap has its actual value.
A local batch edge must never stand in for a physical image edge. Keep
the physical shape for rules such as dropping singleton median axes.

The caller provides [periodic halos in a stream](spec/operations/boundary.md#periodic-boundaries-in-a-stream).
ChunkProcessing defines the support and periodic mapping. Resident
volumes use that mapping directly. A rectangular window in global
coordinates must cover the whole axis when it wraps. For local stencils
the caller can instead rebase borrowed descriptors. For example, the
first two outputs at depth 100 and radius one use planes `[99, 0, 1, 2]`
in local slots `[0, 1, 2, 3]`. Write only local slots 1 and 2. Multiple
streamed axes require the corresponding edge and corner neighbors.

StackProcessing chooses retention, rereading or deferred edge outputs.
An ordered, single-pass source cannot emit a periodic first plane before
its last neighbor is available. If neither rereading nor deferred output
is possible, the host must budget for staging or decline that schedule.
Keep the ordinary contiguous interior path independent of this decision.

#### Destinations and callable passes

Extend the existing `Window` and `ViewMut` conventions where a client needs multiple writable owners. The current general Rust output is one destination view. A proposed writable window would accept one view, a singleton list with the same direct path, or independently allocated slabs and eventually grid cells. Input and output partitions may differ. Require complete, disjoint coverage of the requested output, write every active element once and leave padding and pool tails untouched. Validate the entire input support, output table and scratch before the first write. Keep shared inputs read-only. Check output/output and input/output overlap, including across descriptors. Resolve contiguous row runs outside the pixel loop.

Expose equivalent layouts through bindings as individual operations earn them. A wrapper can borrow a thick slab by offset and active length without manufacturing one allocation per plane. A full XY plane kernel can remain a fast path. For pointwise operations, let the caller intersect matching spans and call the same flat loop for each run. Avoid a descriptor lookup per pixel.

Offer a whole operation and individually callable passes where that helps streaming. Share their numerical kernels, required-support calculation, clipping and intermediate rounding. A Gaussian chain can emit typed X, Y and Z results independently. A morphology chain can request its own directional support for each line. For global operations distinguish mathematical dependencies from partition choices. Connected components still needs cross-boundary reconciliation before final labels. State explicitly when a call requires the full domain.

Prefer caller-provided, reusable workspace with per-operation sizing when variable. The [signed distance implementation](crates/chunkprocessing/src/morphology/distance.rs) accepts caller-owned field and line buffers and can write directly to separate output planes. A reusable `DistanceWorkspace` can also own both buffers. A test of partition independence should vary input splits, output splits and call granularity independently, including a partial final block. Check values under the operation's rounding policy, addresses, guards, missing coverage, workspace limits and cleanup.

#### Multidimensional chunk neighborhoods

The proposed **Grid** represents a regular tiling of the image, including shortened cells at physical edges. The local window contains only the cells needed for the current region. A storage reader can lend decoded chunks directly when their geometry fits. Traversal order and processing region size remain independent of storage geometry.

| Window metadata | Use |
|---|---|
| Nominal cell shape `s` in samples per axis | Defines the tiling from image coordinate zero. Every extent is positive. |
| First cell coordinate `first` and local cell counts `count` | Locate the bounded window within the full image in cell units |
| Borrowed view table | One entry per cell in logical axis order, last axis fastest. Each entry has its own pointer, global sample origin, shape, strides and active byte range. |

For each nonempty in-image input interval `[lo,hi)`, the intersecting cells run from `lo / s` through `(hi − 1) / s` inclusive using integer division. Take the Cartesian product across axes for a box footprint. Use checked arithmetic for coordinates, table length and offsets. For a required sample `p`, compute its cell `g = floor(p / s)` componentwise after applying the physical border rule. Index the table at `g − first` and read at `p − view.origin` using that view's strides. Verify every slot's expected origin `g × s` and extent `min(s, image_extent − origin)` before execution. A missing cell, duplicate, swapped entry or truncated interior cell invalidates the window. No adjacency graph or dataset-wide table is needed.

For a full interior cell and a 3 × 3 × 3 maximum, the window includes the center, six face neighbors, twelve edge neighbors and eight corner neighbors. A wider halo can span several cells per side. In TZYX a spatial pass adds no temporal neighbors. For a separable filter, derive the window for each pass from its own axis and required intermediate region. Begin with rectangular windows for zero and reflected boundaries. Disjoint wrapped regions and irregular tilings need separate support.

Resolve each participating row into contiguous spans at chunk crossings. For an X-directed stencil, split the output run wherever any shifted source span ends. Keep the interior vectorizable and handle short boundary runs separately. Perform cell division and descriptor lookup per span, outside the pixel loop. Never join separate allocations into a single slice. Preserve packed RGB strides and independent vector components.

The host retains owners and supplies a reusable table for one synchronous call. Budget `product(count)` descriptors plus the capacities of distinct live owners, outputs and workspaces. Moving one interior cell along X in a 3 × 3 × 3 window reuses 18 cells and admits nine. Release the trailing nine only after their last consumer finishes. Bound in-flight windows and avoid caching the entire grid. If the required owners exceed the budget, change the work plan or decline before dispatch.

#### Equivalence and lifetime checks

Consider a depth-24 image. To emit `[8,16)` at radius one, read `[7,17)`. Run the same case with a single view of that range, a singleton list containing that view, three chunks covering `[0,8)`, `[8,16)` and `[16,24)`, and ten individually rented planes. Require identical results and untouched destination guards. For the three-chunk case only plane 7, the eight central planes and plane 16 are read. The host must budget all three live rentals even though only ten planes are accessed.

Use the [maximum seam case](spec/operations/maximum.md#grid-example) for simultaneous splits on Z, Y and X. Test the same output with separate allocations for each cell. Remove a required diagonal cell and check for rejection before mutation. Repeat with a nonzero first cell, shortened edge cells and a halo wider than one cell. Verify borrowed addresses and measure peak live capacity as the window advances.

Check the mapping separately from the numerical algorithm. With [convolution](spec/operations/convolution-3d.md) weights [1,2,3], a Z line [10,20,30] yields [80,140,80] as one chunk, a singleton list, or separate planes. Emitting only the middle voxel from the middle plane alone must fail before writing. Test both split points and the case where a halo spans multiple thin chunks. Verify that every span resolves to its original address, including slices of thick chunks. Measure descriptor reuse, copied pixel bytes, allocation counts and peak retained capacity independently.

For a centered radius-one filter emitting one plane per call, the same input changes roles as the window advances.

| Output | Previous | Center | Next | Newly needed input |
|---|---|---|---|---|
| 10 | 9 | 10 | 11 | 9, 10, 11 on startup |
| 11 | 10 | 11 | 12 | 12 |
| 12 | 11 | 12 | 13 | 13 |

After output 10, keep references to planes 10 and 11. Plane 9 can return to the pool once its last reader finishes. In parallel execution a later window may finish first. Retain owners before dispatch, pin only during native access and release each borrow on completion, failure or cancellation. The host can advance the window without moving pixels. A short final batch emits only its valid samples. A shared input must stay immutable while any window can read it.

**When a copy can help.** A one-plane borrow can keep an entire thick rental alive. If a reader can release that rental by copying just the boundary planes, a small rolling buffer may lower peak memory. Compare the live capacities during the copy and after release, including other readers. Prefer the direct path. Allow bounded staging only when required by the backend or justified by measured end-to-end throughput and peak memory. Record bytes copied and scratch separately. Never silently assemble an expanded volume to satisfy a dense-only kernel.

### First use of borrowed windows in binary morphology

A ball specifies the neighborhood for a morphological filter. The exact algorithm visits the filled ball. For StackProcessing’s [separable zonohedral approximation](spec/operations/binary-morphology.md), select `Ball::new(radius)?.approximate()` and compose the directional line passes in order. Apply OR or AND to shifted UInt8 mask rows, preserving the signed directions, even-length anchors and zero exterior at every pass. The approximation concerns the shape of the ball. Compatibility with the reference passes is byte-exact.

The [ball implementation](crates/chunkprocessing/src/morphology/ball.rs) exposes the pass sequence and plane kernels for byte and packed masks. StackProcessing can schedule each pass with its own rolling window. For radius one the first two passes stay within XY, and the final pass reads the current and next Z plane. Radius three expands to seven passes, each with its own dependencies. Retain intermediate planes until their last downstream use. Track concurrent queues across all passes. A single nominal radius cannot predict their peak storage.

Before replacing the F# stages, benchmark the complete chain, including pins and intermediate rentals. Compare against the same StackProcessing approximation. Consider fusion only if it preserves per-pass border behavior and reduces measured cost. Keep the UInt16 neighborhood maximum as a separate grayscale integration case.

The current prototype borrows a table of XY planes. A plane from a dense source and an independently rented plane have the same representation. General slab descriptors and the single-view convenience call above are proposals. For [separable Gaussian smoothing](spec/operations/gaussian-3d.md) use the same window contract on each axis. StackProcessing's Z pass reads the rolling list of XY results. A different pass order or rounding point can change integer results.

### Binding boundaries

Keep the first C ABI small. A .NET wrapper should make a single native call per region, with no per-sample callback or marshalled copy of a managed object graph.

| Proposed interface | Lifetime and error contract |
|---|---|
| Input to `chunkprocessing_v1_execute_into` | Identify the layout, supply one view or a bounded table with the slab axis or grid geometry, and specify the valid output region. The caller retains the table and every owner through return. |
| `chunkprocessing_v1_execute_into` | Borrow validated input and exclusive output for the call. Complete all accesses before returning. Mark a failed destination invalid. |
| `chunkprocessing_v1_execute_owned` | Return a handle whose value keeps storage and any required runtime alive. |
| `chunkprocessing_v1_view` and `chunkprocessing_v1_release` | A host view is valid only while its owner is retained. Release exactly once per acquired handle. Never expose a device handle as a CPU pointer. |

Use an explicit calling convention, integer status codes and a defined UTF-8 diagnostic buffer. Test descriptor sizes, offsets and signedness on every target. Keep the synchronous contract first. Add asynchronous operations only with a separate completion and cancellation contract.

### Three ways to return results

1. **Caller-owned destination.** Prefer `execute_into` for pooled F# output, a writable NumPy destination or a codec's destination buffer. Reject unsupported aliasing before writing.
2. **Backend-owned result.** Return an opaque owner and a view when a backend supplies the allocation. A Python base object or .NET safe handle keeps it alive. Release through the allocating runtime, including any context dependencies.
3. **Bounded staging.** When layout, byte order, device or codec constraints require another buffer, reserve and report the cost per block. Preserve the original caller's data. Do not silently duplicate the volume.

A NumPy view with native dtype, supported strides and sufficient alignment can be borrowed. Validate writability separately for output. Release the GIL for suitable long-running native work only after securing owners and ruling out unsafe concurrent mutation. Never retain a temporary borrowed pointer after return.

### Singleton axes and physical boundaries

Choose support using the logical shape. A list of one owner and a plane in a larger volume still require neighbors where the operation calls for them. A median over an axis of length one uses radius zero on that axis, preserving dimensional consistency without NaN sentinels. An explicit endpoint resize maps an expanded singleton axis to source coordinate zero. Apply these rules per operation. A physical transform, a zero-exterior Gaussian and an explicitly specified convolution have their own sampling contracts.

## Execution

### Plan the window before allocation

StackProcessing owns the memory budget for its pipelines. Each kernel documents its input support, valid output, supported layouts, alias restrictions, scratch bound per worker and pass count. The wrapper uses that contract to choose a window size and concurrency before renting buffers. Rust validates the actual views and workspace before writing. Defer a general public memory query until variable workspace or competing backends require one. A future standalone executor must account for its own readers, writers, staging and runtime allocations.

Under a strict limit use a defensible bound or decline the job. Keep measured estimates separate from guarantees.

**One scheduler owns each job.** StackProcessing owns its stage graph, window retention, worker count and cost model. In that case the library executes the supplied region within a worker allowance. When Dask schedules blocks, avoid nested thread pools and duplicated halo handling. A proposed standalone file-to-file executor would use a bounded queue of reads, processing and writes. Slow writers apply backpressure. Stop issuing work on cancellation, drain or safely cancel outstanding jobs, then release leases.

| Operation class | Execution strategy | Required test |
|---|---|---|
| Pointwise | Independent blocks, optional alias-safe in-place execution | Exact values at thresholds and chunk edges |
| Neighborhood | Borrow overlapping input windows and write each valid output sample directly to its destination once | Match a full-image result across seams and partial end blocks |
| Global reduction | Merge block summaries under a defined accuracy and ordering policy | Histogram counts and derived thresholds match the reference |
| Multi-pass | Compute global parameters, then revisit the source or a bounded temporary store | Verify additional reads, temporary space and cleanup |
| Global topology | Label blocks, reconcile boundary equivalences across the chosen connectivity, then remap | Components spanning faces, edges and corners have correct public labels |
| Whole-domain transform | Use a validated out-of-core implementation or explicitly require sufficient memory | Reject infeasible work before reading the entire image |

Internal block edges use real neighboring data. Apply the requested border policy only at the physical image boundary. For a chain of local operations, propagate the requested output region backwards through each operation. Account for the combined halo, intermediate rounding and saved pipeline outputs before fusing stages.

### Worked memory budget

Consider 4096 × 4096 UInt16 planes, each **32 MiB**, with a radius-one Z halo. Assume full planes, one output per call, exact-size rentals, no kernel scratch and no extra queued work. A separate dense copy of the three input planes would cost 96 MiB per active call while the originals remain live.

| Simultaneous adjacent outputs | Distinct borrowed input planes | Output planes | Direct pixel storage | With a private three-plane copy per call |
|---|---:|---:|---:|---:|
| 1 | 3 | 1 | 128 MiB | 224 MiB |
| 4 | 6 | 4 | 320 MiB | 704 MiB |

For `w` consecutive interior outputs the union of input planes here has size `w + 2`. Four windows contain twelve input references but share six allocations. The direct path adds only outputs and small descriptors to the live inputs. The copy path adds 384 MiB for four workers even if copying takes very little time. These are illustrative peak payloads. Benchmark throughput separately. Disjoint windows, prefetch and slow consumers can increase the live set.

Budget the **union of live owners** at actual reserved capacity, including whole rentals backing small subviews. Add output queues, descriptor and pin tables, concurrent scratch, codec buffers, caches and runtime costs. Count a shared owner once until its final release. Bound in-flight work and apply backpressure before renting the next buffer. Measure idle pool reserves and process RSS separately. Track device memory separately and account for shared physical memory on unified-memory systems.

An 8192³ UInt16 volume occupies **1 TiB**. A time series of 1,024 such volumes contains **1 PiB** of uncompressed samples. A spatial filter that handles one time point at a time can reuse the same block buffers throughout. A temporal filter must also budget for neighboring frames. Iterate over region coordinates on demand and bound metadata caches so the executor never needs a list of every chunk.

Prove bounded behavior by increasing depth and then frame count at fixed block size and worker count. Live bytes should plateau after warm-up for a local filter. Measure process RSS separately from active allocations, pool reservations and filesystem caching.

## Storage

Keep codecs behind a storage interface so existing StackProcessing and qim3d readers can be used during migration. For a rolling window, read only missing input into available buffers and reuse resident neighbors. A request for an overlapping region should not trigger another decode of its resident center or halo.

| Proposed operation | Contract |
|---|---|
| `describe()` | Obtain shape, axes, scalar type, byte order, physical metadata, chunk geometry and access capabilities without reading all pixels. |
| `read_into(region, destination)` | Decode into the supplied compatible block. Report any required temporary storage. |
| `write_from(region, source)` | Encode the supplied valid region. Respect partial-block and overwrite semantics. |
| `finish()` and `abort()` | Commit metadata and publish completed outputs, or clean up incomplete results according to the store's capabilities. |

**StackProcessing streaming acceptance.** Preserve the host’s existing completion and failure semantics. Measure throughput and allocation from reader through writer at the same concurrency, chunk geometry and durability policy before enabling any replacement. Compare small compressed payloads as well as thick slabs. A per-file sync can stall the writer, while a large per-stream buffer can cause high cumulative allocation even at steady RSS. Keep each choice in the storage adapter. Never silently weaken durability or grow queues to conceal a slowdown. Keep the existing StackProcessing route if the candidate regresses. Evaluate qim3d separately. See the [local storage measurements](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/STORAGE.md).

**Implemented TIFF boundary.** The [opt-in one-file workspace](spec/operations/tiff.md)
owns physical page inspection, decoding, encoding and exclusive finalization.
Both bindings borrow an active page per call. Callers compose resident or
streamed groups and own discovery, retention, scheduling and metadata policy.
Include retained IFDs, block records and codec scratch in addition to pixels
when assessing memory. Tiled reads explicitly opt into a second page.

**Implemented Zarr boundary.** The [local v3 workspace](spec/operations/zarr.md)
uses zarrs to validate existing arrays and their codecs. Both bindings
transfer complete padded blocks. Rust and Python can also traverse a
resident array synchronously, borrowing packed blocks and reusing at most
one decoded chunk for gathering or scattering. Each write replaces a key.
The host owns array creation, dataset publication and scheduling. The
[concurrency experiment](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/zarr/VOLUME.md) used host workers.

**Implemented HDF5 boundary.** The [dataset workspace](spec/operations/hdf5.md)
uses rust-hdf5 for packed logical regions of a named dataset. Regions may
cross storage chunks. A single writer stages one new file and publishes it
on finish. Account for metadata, chunk caches and codec state separately
from the caller's region. Keep NeXus interpretation in the host.

**Format integration goals.** The [current interfaces](docs/API.md#readers-and-writers)
are format-specific. The common operations above and broader metadata
handling below are design goals. Evaluate additional codecs and formats
against measured memory costs, licensing, binary distribution and portability.

- **Raw.** Require shape, dtype, byte order, axis order and offset. Check offsets against the file length. Memory-map only when layout, lifetime and access semantics permit.
- **TIFF.** Read strips or tiles into their correct position where possible. Group successive pages into a thick chunk for Z operations. Preserve sample format, photometric interpretation, spacing, channel layout and page order. Use BigTIFF when file offsets require it.
- **Zarr and HDF5.** Align reads and writes to storage chunks where practical. Bound decompression caches and read amplification. Coordinate overlapping partial writes to a compressed chunk. Preserve fill values, dataset paths, axes and relevant attributes.
- **Byte order.** Normalize multibyte values once, preferably during decode. Respect the destination format on write. Avoid swapping twice when the codec already returns native values. Check externally supplied NumPy arrays and mapped data as well as files. Reinterpreting bytes through a span does not swap them.

A zero-copy language boundary means that compatible pixel buffers are borrowed. Decoding, a mathematically required output, compression, planar conversion or transfer to a discrete GPU may still need memory. Record bytes copied, converted, decoded and transferred separately.

## Porting

### Extracting StackProcessing image operations

Treat `StackProcessing/Image` as the set of reusable image operations currently implemented across the F# stages and native helpers. Inventory each stage and separate its numerical work from window selection, pooling, scheduling and user-facing defaults. Move the reusable operation into ChunkProcessing. Keep the existing F# entry point as a wrapper and compare it with the original implementation before switching callers.

For each port, record the operation's supported ranks, axes, layouts, output type, boundary rules and memory requirements. Match the corresponding qim3d operation where its semantics permit. A shared implementation can serve both clients even when their defaults differ.

### Implementation policy

The [CPU portability notes](notes/CPU.md) identify current tuning and rounding decisions. Keep any future processor selection private to Rust. Ship each adapter with a matching native build. Document supported operations and limits in the [binding contract](spec/bindings.md) and check them in integration tests. No runtime operation registry is planned.

**Rust first.** Maintain a portable CPU path on all supported platforms. Use explicit output and workspace contracts from the first operation. Preserve efficient managed stages when the call overhead outweighs the benefit of moving them. Use existing optimized C++ through a narrow C boundary where it wins on correctness, speed or memory. Catch C++ exceptions and Rust panics before they cross the ABI. Translate failures into stable status codes with diagnostic detail.

**Futhark ready.** Test an optional generated C library early. Keep compiler-specific types inside its adapter. Pin compiler versions, document the operations included in each build and isolate experimental raw-memory APIs. Synchronize before releasing pinned input. When Futhark owns the result, expose a leased view or include the copy to a caller buffer in the cost. Use CPU Rust when a backend cannot meet the contract. Do not depend on unreleased Windows or Metal features.

No target percentage of Futhark code is required. Retire a proven implementation only after its replacement passes both clients' tests and justifies its maintenance cost.

The provisional selection order is semantic compatibility, memory feasibility, then end-to-end time. Include initialization, layout handling, device transfer and synchronization in that time. Keep related operations resident on one device when safe. A GPU is optional. Every advertised platform must run the supported CPU operations without a GPU driver.

### Port in independently releasable steps

| Step | Work | Evidence needed to proceed |
|---|---|---|
| 0. Freeze behavior | Inventory public qim3d functions, classes and kwargs. Map StackProcessing stages, shape and ownership rules. Capture reference fixtures and current timings. | A clean baseline run, pinned versions and explicit owners for discrepancies. |
| 1. Connect the two clients | Build rank-aware views, borrowed windows, error handling, NumPy and .NET bindings. Port one same-type operation such as UInt16 maximum. | Exercise ranks 1–4 in Rust. Both bindings process a non-cubic volume and write directly to caller storage. Verify addresses, unchanged input, logical length, errors and cleanup. |
| 2. Prove bounded I/O | Exercise raw regions, TIFF stacks, Zarr blocks and HDF5 regions in the host. Compare against the existing chunk reader and writer before switching defaults. | File-to-file job larger than the RAM limit, correct output and a measured plateau in memory use. |
| 3. Share neighborhood filters | Port separable Gaussian, box, extrema and Sobel primitives. Compare current C++ and Rust. Build one Futhark Gaussian alongside them. | Match each client's semantics at seams and boundaries. Publish cold and warm timings, memory, copies and fallback coverage. |
| 4. Expand by use | Add median, morphology, statistics, threshold estimation, threshold application and resampling. | Upstream tests pass on each enabled combination. Unported cases continue to use existing code. |
| 5. Tackle global operations | Add connected components, distance transforms, FFT and registration selectively. Retain proven implementations until alternatives meet the gates. | Test whole-volume correctness, deterministic public ordering, temporary space, cancellation and restart behavior. |
| 6. Qualify new backends | Evaluate Futhark CPU and available GPU targets per operation and platform. | A measured benefit justifies the maintenance cost. Platform packaging, correctness and memory gates remain green. |

Each step may ship while later work continues. Initially run comparisons in CI and opt-in developer builds. Enable a tested combination by default in qim3d only after its release gates pass. Keep the original route available for rollback until the supported matrix is covered. Avoid running two full implementations simultaneously on a user's large volume.

### First integration milestone

Use the **3 × 3 × 3 UInt16 maximum filter** on a 3D volume to test a complete path with predictable arithmetic. On the F# side add a distinctly named neighborhood stage. The existing `maximum` in [StackChunk.fs](https://github.com/sporring/stackProcessing/blob/291d7e53f7540de3c8618dc178d4aeae9e080af4/src/StackProcessing.Core/StackChunk.fs#L1901) computes the pointwise maximum of two inputs and must keep that meaning.

- [x] Capture [neighborhood maximum](spec/operations/maximum.md) on the reference release. Include odd dimensions, single-plane input, extreme intensities, a seam-crossing impulse and a final partial block.
- [ ] Implement a Rust region kernel with caller-supplied output, a one-voxel halo, explicit border handling and zero heap scratch. Compare a dense view with independently allocated planes and uneven slabs. Verify that no center or halo pixels are copied into a staging image.
- [ ] Slide the window across a seam and a partial tail. Check that shared planes keep their addresses, a missing interior neighbor fails before writing, and delayed readers prevent premature reuse. Measure peak live capacity and throughput with adjacent windows in flight.
- [ ] Exercise the same kernel on a 1D profile, a 2D tile and a 4D time series in the Rust tests. Place an impulse in one frame and verify that spatial filtering cannot leak it into another frame. Compare different processing and storage chunk shapes.
- [ ] Invoke it from the unchanged qim3d callable and a StackProcessing window stage. Test the reference fallback on a custom footprint before claiming footprint support.
- [ ] Test raw and TIFF stack input, Zarr output and readback. Verify the logical voxel data, axes and supported metadata. Compare against a whole-image reference on a small volume.
- [ ] Scale the streamed case beyond available RAM. Show how peak use changes with block size and worker count. Verify cancellation returns pooled buffers and leaves no output presented as complete.
- [ ] Install clean CPU-only Python and .NET packages on the target systems and run the same fixtures.

## Release gates

| Area | Acceptance criteria |
|---|---|
| Python compatibility | Compare signatures, imports, defaults, accepted argument forms, dtype, shape, writeability, output identity where promised, mutation, exceptions, warnings, metadata, classes and eager or lazy behavior. Exercise unchanged notebooks and tests. |
| Image model | Verify rank, axis order, singleton axes, component layout, spatial metadata and region coordinates on 1D–4D fixtures. For each advertised combination compare whole-image and chunked execution. Verify fallback or early rejection for unsupported cases. |
| Numerical behavior | Require exact integer and mask results. Record per-operation floating tolerances and special-value rules before optimization. Test NaN, infinity, signed values, saturation, precision and border effects. For labels, check component partitions and every externally visible identifier. |
| Memory and ownership | Stress pooled buffers larger than the logical image, sliced and byte-swapped input, non-contiguous views, cancellation, concurrent calls, delayed output destruction and repeated garbage collection. Report actual staging. |
| Performance | Compare against the existing client and portable Rust on the same fixtures. Separate first-call and warm latency, memory bandwidth, throughput, full I/O, peak RSS, workspace and device transfers. Record hardware, versions, worker count and trial variation. |
| Distribution | Test installed artifacts in clean environments. Initial proposed targets are Windows x64, Linux x64 and macOS arm64. Confirm macOS x64, Linux arm64 and other required targets with both projects before enabling a required dependency. |
| Rollback | An unavailable accelerator selects a tested CPU path. A missing optional extension preserves existing qim3d behavior. A backend failure after execution starts is reported. A release can disable one faulty combination without changing the user API. |

Build platform wheels in CI with the matching Rust shared library and Python adapter. Include all redistributable native dependencies and notices. Keep qim3d installable on its current supported Python matrix. If using a separate binary package, add it only on covered targets with version constraints and a source-build-free installation strategy. Test `pip install qim3d` on clean machines, including a wheel-only installation check. Test imports of unrelated modules to protect lazy startup.

Publish a .NET package with runtime-specific native assets and a thin managed wrapper. Verify loading from a clean application, without a modified search path. Version the C ABI separately from Python and managed packages. Record the supported backend and codec versions with every release. Verify Windows builds by running them on Windows. Cross-linking a DLL is an intermediate check.

## References

The design is a proposal. These sources identify the initial compatibility baseline and the external behavior to verify again before a release.

- [qim3d release 1.7.0](https://pypi.org/project/qim3d/1.7.0/) and [public documentation](https://docs.qim.dk/qim3d/). The release wheel is the baseline for the Python examples and compatibility table. Record a dependency lock alongside the reference wheel before capturing expected outputs.
- [qim3d filters](https://github.com/qim-center/qim3d/blob/6bebbc454d45f562ebd219231e6bccadf95a6c1c/qim3d/filters/_common_filter_methods.py), [operations](https://github.com/qim-center/qim3d/blob/6bebbc454d45f562ebd219231e6bccadf95a6c1c/qim3d/operations/_common_operations_methods.py), [component objects](https://github.com/qim-center/qim3d/blob/6bebbc454d45f562ebd219231e6bccadf95a6c1c/qim3d/segmentation/_connected_components.py) and [upstream tests](https://github.com/qim-center/qim3d/tree/6bebbc454d45f562ebd219231e6bccadf95a6c1c/tests) at the reviewed repository revision.
- [StackProcessing chunk ownership](https://github.com/sporring/stackProcessing/blob/291d7e53f7540de3c8618dc178d4aeae9e080af4/notes/ChunkPayload.md), [streaming convolution](https://github.com/sporring/stackProcessing/blob/291d7e53f7540de3c8618dc178d4aeae9e080af4/notes/ConvolutionStreamingNotes.md), [chunk stages](https://github.com/sporring/stackProcessing/blob/291d7e53f7540de3c8618dc178d4aeae9e080af4/src/StackProcessing.Core/StackChunk.fs) and [I/O](https://github.com/sporring/stackProcessing/blob/291d7e53f7540de3c8618dc178d4aeae9e080af4/src/StackProcessing.Core/StackIO.fs).
- [Futhark C API and memory ownership](https://futhark.readthedocs.io/en/latest/c-api.html), [multicore backend](https://futhark.readthedocs.io/en/latest/man/futhark-multicore.html), [NumPy byte order](https://numpy.org/doc/stable/user/byteswapping.html) and [.NET native interop guidance](https://learn.microsoft.com/en-us/dotnet/standard/native-interop/best-practices).
