# Operation specifications

[Planar images in Rust](operations/planar.md) covers spatial rank, XY neighborhoods,
derivatives, structure tensors, stationary points, object editing, distances,
resampling and Fourier transforms.

[Cartesian vectors, matrices and PCA](operations/linear-algebra.md) specify scalar results and batched destinations.

[Physical boundary rules](operations/boundary.md) cover index mapping, periodic support and fill values.


See the [v0.2.0 Rust argument order](operations/argument-order.md) for updated numerical signatures.

[Whole volumes](operations/volume.md) and [paired binding calls](bindings.md#whole-volumes-and-z-windows) cover the direct and windowed forms.

[Local numerical packages](packages.md) define how the Python and .NET adapters locate the matching native library.

[Local HDF5 datasets](operations/hdf5.md) support logical region reads and staged writes.

[Local Zarr v3](operations/zarr.md) covers full storage blocks and resident arrays in logical order.

[One-file TIFF and BigTIFF](operations/tiff.md) covers the optional storage workspace.

[Integer derivatives, exceptional floats and sampling views](operations/qim3d-buffers.md) extend the dense defaults below.

Use [named symmetric matrices](operations/cpu-extension.md#named-symmetric-matrices) for structure tensors, Hessians and symmetric eigensystems in Rust.

See the [portable numerical contract](numerics.md) for rounding, integer plane types and caller-owned descriptor workspace.

Check [scalar type coverage](scalar-types.md) in Rust and each binding. Specify coefficient, accumulator, result and scratch types, overflow and NaN rules. Give a numerical or performance reason for exclusions.

See the [function signatures, calling examples and validation rules](windows.md) for the current Rust subset and the [whole-array contract](python.md) for Python.

A specification defines what to preserve. A reference driver records what a particular client does. A test compares an implementation with reviewed expectations. Differences between clients are valid when a wrapper can select the right convention explicitly.

| Operation | Scope | Upstream evidence | Implementation | Next check |
|---|---|---|---|---|
| [Six-connected slab labels](operations/slab-labels.md) | Local scans, face joins, compaction and replay | StackProcessing 6da38c0c | Rust and .NET | Host streaming comparison |
| [Int64 and UInt64 image samples](operations/integer64.md) | Exact selection, nonzero classification, sampling and sparse keys | [Issue #8](../notes/GITHUB_ISSUES.md) and consumer handovers | Rust, Python and .NET by operation | [Measurements and host trial](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/INTEGER64.md) |
| [Batched eigenproblems](operations/batched-eigen.md) | Six independent Float32 components | Float64 LAPACK | Rust, Python and .NET | [Host comparison](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/batched/README.md) |
| [Prepared dense replay](operations/equalization-noise.md#prepared-dense-replay-issue-3) | UInt8, Int8, UInt16, Int16 | Checked replay and F# shortcut | Rust and .NET | [Ordered replay timings](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/batched/README.md) |
| [FFT plans](operations/fft-plans.md) | Float32 and Complex64 XYZ, separate XY and Z | Direct Float64 DFT | Rust, Python and .NET | [Measure host pipelines](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/fft/README.md) |
| [Array revision 2](operations/array-round-two.md) | Mixed-output filters, per-axis extrema, wide Sobel and YX measurements | qim3d d2d9cc0 | [Independent checks including integer splines](../bindings/python/test_array_round_two.py) | [Release measurements and consumer handover](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/ARRAY_ROUND_TWO.md) |
| [Wide integer morphology](operations/wide-morphology.md) | Six non-flat operations on YX and ZYX | [Independent Python integer calculations](../bindings/python/test_wide_morphology.py) | Explicit wide arithmetic | Consumer adoption and [measurements](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/WIDE_MORPHOLOGY.md) on target hosts |
| [Sampling and filter extensions](operations/qim3d-extensions.md) | Whole YX and ZYX images | qim3d 55068cb and SciPy 1.18.1 | [Adapter checks](../bindings/python/test_extensions.py) | [Verify dispatch limits](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/QIM3D_EXTENSIONS.md) on target hosts |
| [Threshold](operations/threshold.md) | Typed levels on complete views and windows | F# chunk kernel and qim3d 1.7.0 | Rust and private adapters | Test installed builds |
| [Binary images](operations/binary-images.md) | Byte and packed masks, dense rows and ZYX planes | UInt16 predicates, logic, counts and directional filters | Rust, Python whole arrays and .NET | Verify consumer chains |
| [Ball morphology](operations/binary-morphology.md) | Dense samples and byte or packed masks, radii 0–32 | Squared distances and reflected directional passes | Rust exact and approximate, .NET and Python approximate | Verify chains within the consumer scheduler |
| [RGB and vectors](operations/cpu-extension.md#components-and-color) | Packed RGB8 and three independent Float32 components | F# lookup loop and StackProcessing magnitude | Rust and private .NET calls | Confirm real reader layouts and metadata |
| [Dense derivatives and rectangles](operations/array-analysis.md) | Gradient, Hessian, tensor eigenpairs, sliding extrema, integer Sobel | [Comparison](../reference/qim3d/analysis.py) | Rust and Python | Verify other CPUs and tensor degeneracies |
| [Whole-array filters](operations/array-filters.md) | Footprints, grayscale morphology, Gaussian boundaries and reflected Sobel | [SciPy comparisons](../reference/qim3d/array_filters.py) | Rust and Python | Verify public qim3d dispatch and fallback |
| [Cubic median](operations/median.md) | Zero or reflected exterior on nonsingleton axes, minimum and preferred typed scratch | [StackProcessing stages](../reference/stackprocessing/median.fsx) and full-sort oracle | Rust, Python and .NET volumes and windows, plus Rust and .NET planes | [Plane timings](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/median/PRODUCTION.md). Check pipeline speed and retention |
| [Neighborhood maximum](operations/maximum.md) | Selected axes in Rust ranks 1–4 | qim3d function and class, hand cases | Rust views and windows, Python and .NET ZYX calls | Validate host dispatch and fallback in real pipelines |
| [3D convolution](operations/convolution-3d.md) | Centered 3D convolution and cross-correlation | StackProcessing public stages and independent SciPy correlation | Eight types on views and windows, six .NET plane types | [Fused integer arithmetic](numerics.md) |
| [Sequential raw I/O](operations/raw-stream.md) | Headerless Float32 ZYX | [File benchmarks](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/CONVOLUTION.md) | Benchmark hosts only | Verify short reads, write failures and offset arithmetic before public use |
| [Separable 3D Gaussian](operations/gaussian-3d.md) | Up to three 1D passes, isotropic or anisotropic | StackProcessing and qim3d, separate expected results | Rust full XY output with caller scratch | Check coefficients and rounding on each target before adapter dispatch |
| [Single-axis convolution](operations/axis-pass.md) | Independent X, Y or Z pass on eight Rust and six binding types | C++ axis exports and F# differences 1–6 on M1 | Rust, C and .NET full XY planes | [Integer differences from C++](../reference/README.md#integer-plane-profiles) |
| [Pointwise operations](operations/pointwise-bindings.md) | Arithmetic, transforms, comparisons, thresholds and casts | F# stages including IEEE and rounding cases | Rust, C and .NET spans | Measure client throughput with pooled buffers |
| [Ordered equalization and noise](operations/equalization-noise.md) | Dense, sparse and binned replay, additive normal and Poisson, salt and pepper | StackProcessing b9f7a42b and independent fixtures | Rust, C and .NET | Host owns replay order and one generator per worker. Indexed replay is optional. |
| [Typed spans](operations/typed-spans.md) | Left-edge accumulation, statistics, projections, saturating casts and fused stretch | StackProcessing 37b8a8a7 and independent fixtures | Rust, C and .NET, eight types | Check end-to-end rentals and ordered merges |
| [Ordered reductions](operations/reduction-bindings.md) | Statistics, dense histograms, projection and three-component covariance | F# stages and hand cases | Rust, C and .NET spans and partials | Check real merge orders and conditioning |

See the [binding contract](bindings.md), [streaming checks](streaming.md) and [local checks](../bindings/README.md) for the subset tested across language boundaries.

Run the [reference scripts](../reference/README.md) only to refresh evidence. Keep lower-level checks alongside their public operation when they distinguish plausible implementations. The anchors here are the signed morphology line and its halo, convolution orientation and conversion, normalized Gaussian taps and the rounded intermediate passes. All neighborhood operations share the [borrowed window contract](../DESIGN.md#one-operation-on-a-chunk-or-a-list).

See [StackProcessing plane and slab operations](operations/stack-planes.md) for explicit-spacing geometry, banded signed distance, Sobel magnitude, fused derivatives and additive counts.

## Family specifications

The [StackProcessing index](stackprocessing.md) links each named public function in the pinned façade to a contract or host responsibility. The [inventory](../notes/INVENTORY.md) supplies source paths, revision pins, upstream tests, migration priorities and Python-only operations. API, K and other source abbreviations follow its [key](../notes/INVENTORY.md#reading-the-tables).

The [CPU operation interfaces](operations/cpu-extension.md) record the implemented Rust subsets and workspace requirements. The broader families below remain **drafts for review**. Only cases explicitly linked to executed checks have new runtime evidence. See [CPU measurements](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/EXTENSIONS.md) for the tested configurations.

| Family | Scope | Constraint that affects dispatch |
|---|---|---|
| [Intensity](operations/intensity.md) | Arithmetic, masks, conversion, generators and noise | Scalar order, byte semantics, RNG state |
| [Hessian, LoG and DoG](operations/keypoints.md#hessian-log-and-dog) | Float32 plane stencils, scores and stateless scale selection | Host rolling schedule and precision review |
| [Isosurface extraction](operations/surface.md) | Marching tetrahedra and surface area | Dense volume or bounded plane batches |
| [Subpixel extrema](operations/stationary.md) | Simultaneous gradient zeros and Hessian classification | Full volumes or four borrowed planes |
| [Physical measures](operations/measures.md) | Length, triangle area and binary volume | Borrowed batches and masks with Cartesian spacing |
| [Geometry drawing](operations/drawing.md) | Rasterize points, segments and triangles | Existing planes, volumes and positioned tiles |
| [Caller-owned geometry results](operations/geometry-batches.md) | Resumable extrema, contours, meshes and intersections | Fixed output capacity, no heap scratch |
| [Subpixel geometry](operations/zero-geometry.md) | Zero contours, surfaces, intersections and affine maps | Borrowed rows, plane pairs and primitive batches |
| [Harris and Förstner](operations/keypoints.md) | Float32 responses, volume coordinates and streamed extrema | Physical XY replication and Z support |
| [Filters](operations/filters.md) | Box, derivatives, Sobel, tensors, median and compound morphology | Pass order, signs, borders and support |
| [Statistics](operations/statistics.md) | Histograms, thresholds, equalization, statistics, projection, PCA and bias | Replay, ordered counts and precision |
| [Resampling and regions](operations/geometry.md) | Regions, channels, vectors, resizing and affine sampling | Strides, physical coordinates and mapped input extent |
| [Objects](operations/objects.md) | Signed distance, labels, object edits, surfaces and measures | Global equivalences, exterior connectivity and units |
| [Spectra](operations/spectra.md) | Complex samples, FFT and shift | Logical width, plan memory and Z batch length |
| [Registration](operations/registration.md) | Distances, matching, serial sections, manifests and keypoints | Transform direction, window coordinates and global cost |
| [Transport](operations/transport.md) | File metadata, TIFF, Zarr, HDF5 and host responsibilities | Codec buffers, ownership, axes and partial chunks |

### Client compatibility

Keep both existing public interfaces. Choose a shared kernel only for a proven parameter, layout and dtype subset. Leave the original operation available for other calls. Preserve Python classes, signatures, exception behavior, metadata, destination identity and lazy execution where applicable. Require a reviewed reason for any upstream change.

| Case | StackProcessing | qim3d 1.7.0 | Evidence and decision |
|---|---|---|---|
| Apply a threshold at equality | ≥, u8 0/1 | filters.Threshold uses >, NumPy bool | [Checked](operations/threshold.md). Select comparison and write canonical bytes directly into a validated destination. |
| Estimate Otsu on three zeros and three tens | 5 | operations.threshold returns 0 | [Checked](operations/statistics.md#threshold-estimation). Keep estimators separate. A constant 7 yields 7 versus ValueError. |
| Median of a single u8 value 7, side three | 0 (historical C++ cube) | 7 | [Checked](operations/filters.md#median-and-extrema). ChunkProcessing now returns 7 on all interfaces. Zero padding applies only on nonsingleton axes. |
| Center Sobel magnitude on a unit X ramp | 2 | 32 | [Checked](operations/filters.md#sobel). Preserve smoothing weights. A first F# finite difference on that ramp is −1. |
| Gaussian | XYZ, typed passes, zero exterior | SciPy axis order and Python options | [Checked subsets](operations/gaussian-3d.md). Preserve each pass and conversion. |
| Structure tensor | Descending eigenvalues | Ascending, default perturbation | [Source](operations/filters.md#structure-tensor-and-eigenvectors). Match noise and eigenvector selection before sharing. |
| Crop or trim | Geometric region | trim removes empty interior planes too | [Python check](../reference/qim3d/filters.py) on [1,0,2] yields [1,2]. Keep separate operations. |
| Color and vectors | Packed bytes or separately owned planes | RGB channel-last, tensor component-first | [Source](operations/geometry.md#vectors-and-color). Borrow each compatible layout independently. |

### Acceptance before implementation

1. Narrow a family to a public call with the [template](operations/TEMPLATE.md). Specify dtype, rank, shape, axes, units, defaults, errors, mutation, output lifetime and exact client reference. Use the original 2D or 3D domain until other ranks have evidence. Keep callbacks, scheduling, budget estimation and file policy in the host.
2. Follow the [memory contract](../DESIGN.md#memory). Validate sizes, active bytes, layout, coverage, aliasing and scratch before writing. Borrow inputs synchronously and use a disjoint caller-owned destination unless an operation explicitly permits aliasing. Count input retention, scratch per worker, passes and output separately. Specify replay or spill for global operations.
3. Add deterministic small tests before code. Include a failure, a non-cubic case, physical borders, a singleton list, uneven splits and wide halos where relevant. Check guard bytes and the final short output. Count each valid sample once in reductions. For stateful algorithms pin stream order, seeds and reset behavior.
4. Require exact integers, labels, masks and metadata. Specify absolute and relative tolerances per floating result with an independent oracle. Compare NaN locations, infinities and significant signed zeros separately. Run [upstream checks](../reference/README.md) only to refresh evidence. Compare [release benchmarks](../benchmarks/README.md) with stored matching inputs before switching client defaults.
