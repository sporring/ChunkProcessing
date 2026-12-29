# Change log

## 0.2.0 (unreleased)

* Rust's `Window::singleton(domain, view)` replaces `Window::dense`.
  It borrows one contiguous or strided view, which may cover a subregion.
  `Window::row` is now `Window::row_from` to make the starting coordinate explicit.

* Rust thresholding and pairwise comparisons share `types::Comparison`,
  also exported at the crate root. All six operators work with scalar
  thresholds. Use `LessOrEqual` and `GreaterOrEqual` for inclusive tests.
  Python and .NET retain their existing interfaces and threshold rules.

* Rust's `Scalar` trait is sealed. Rounding and conversion within kernels are
  private. Use `intensity::saturating_cast_into` for explicit conversions.
  Generic stretch calls need only `S: Scalar` and `D: Scalar`. Generic rank
  filters use `RankOutput<T>` for their destination type.

* Use `Boundary::Periodic` in Rust, `boundary="periodic"` in Python and
  `Boundary.Periodic` in .NET. Gaussian and median share physical boundary
  rules across volumes and windows. Rebuild both bindings with API revision 3.
* Rust spectral helpers and FFT plans share `Complex32`. Use `Complex<T>`
  for generic storage. The independent FFT implementation now lives in
  the test suite.

* `View::compare_into(rhs, comparison, dst)` accepts either a scalar threshold
  or a second image. Use `mask.logic_into(rhs, op, dst)` for binary inputs.
  The free `threshold_into` function still supports strided byte destinations.

* Rust now uses [`Shape<D>`](docs/API.md#rust-modules) for image dimensions
  across views, regions, windows, FFT planning and workspace queries.
  Plane windows expose `shape()`. Fixed plane convolution accepts a kernel
  view. XY convolution and slice registration infer dimensions from matching
  plane views. Python and .NET signatures are unchanged.

* [CPU dispatch](notes/CPU.md#default-image-kernels-by-build-target) now
  enables AVX2 UInt16 maximum on x86-64 Linux and macOS. Intel Mac builds
  group wide five-tap Float32 X passes with AVX and FMA. Windows retains
  ordinary maximum and convolution. These choices preserve the binding
  interfaces, numerical contracts and workspace requirements.
  On one Intel Mac, [five-tap Float32 X convolution below width 512](notes/CPU.md#deferred-intel-mac-optimization)
  took 16.8% longer in the median across ten shapes than in earlier
  development builds. We will recheck this at the next compiler upgrade.

* Development packages now identify themselves as `0.2.0.dev1` in Python
  and `0.2.0-dev.1` in Cargo and NuGet. Python and .NET require numerical
  API revision 3 within ABI 1 and verify their required native exports
  during initialization. See [binding compatibility](spec/bindings.md#numerical-compatibility).

* Python and .NET now expose [all 64 stretch pairs and two-field XYZ
  cross products](spec/operations/typed-spans.md). Use matched native builds.
  A direct stretch avoids intermediate quantization and storage. Rust adds
  `linear_algebra::cross_fields_into` for independent component slices.

* The [Rust modules](docs/API.md#rust-modules) follow the source tree.
  Use `linear_algebra`, `structure_tensor`, `intensity` and
  `fft`. Use `fft::compose_into` to combine two channels into complex samples
  in every build. The `fft` feature adds `fft::complex_into` for a complex
  Fourier transform.
  Use `color` for RGB operations. Shared views, `Vector3` and
  `SymmetricMatrix3` are available under `types` and at the crate root.
  [Complex samples](docs/API.md#vector-fields-and-complex-samples) are
  available under `types` as `Complex` and, with the FFT feature, `Complex32`.
* Import `convolution`, `derivative`, `gaussian` and `median` directly from
  `chunkprocessing`. Gaussian filtering and morphology share `types::Mode`.
* Rust [morphology](docs/API.md#morphology) groups structuring elements,
  extrema, connected components, object edits and distance transforms in
  `chunkprocessing::morphology`. The separate `objects` module is removed.
* [Rust numerical calls](spec/operations/argument-order.md) now put sources
  first and destinations last, including windowed median and labeling,
  FFT plans and sampling. Dense calls infer dimensions from views.
  Use `Pca::solve_into(scratch, (values, rows))` and
  `reductions::merge_counts_into(counts, dst)`. The Python, .NET and
  private C argument order is unchanged.
* [Paired image operations](docs/API.md#whole-volumes-and-z-windows)
  use short Rust names for complete views and `*_windowed_into` or
  `apply_windowed` for windows. Python adds `window` and .NET adds `*WindowInto`.
  The bindings expose the same direct stencils and volume computations,
  including resize, labeling, signed distance and structure tensors.
  Use `Native.WindowWorkspaceBytes` for large owner lists. Deploy the
  matching native binary with each adapter.
* Rust `BinaryPlaneWindow::bytes` and `BinaryPlaneWindow::packed` share
  `BallPass::dilate`, `erode` and `apply` with a matching `BinaryViewMut<2>`.
  The .NET and Python interfaces are unchanged.
* Rust `View`, `ViewMut` and `PlaneWindow` make storage and global Z
  explicit. .NET `Plane` accepts a byte offset. Packed binary operations
  and six-connected replay are available in the development sources.
  `stretch_into<S,D>` combines range mapping with conversion.

* Rust [unsigned distance and label bounds](spec/operations/dense-spatial.md)
  take the shape from the source view. Use `morphology::edt_into(src, line, dst)`
  and `morphology::boxes_into(labels, starts, stops, present)` or its ranked
  variant. Python and the native entry points keep their argument order.

* Rust [histogram queries](docs/API.md#histogram-queries) now distinguish
  `otsu_threshold()` and `moments_threshold()` from `moment(order, center)`.
  Use `mean!`, `var!`, `std!`, `skew!` and `kurt!` for population statistics.
  The .NET threshold methods are `Native.OtsuThreshold` and
  `Native.MomentsThreshold`.
* Rust [Ball](docs/API.md#ball-morphology-in-rust) uses `Ball::new(radius)?`
  for exact morphology. Select the directional algorithm with `ball.approximate()`
  before querying scratch or passes. Python and .NET keep their existing calls.
  Packed volumes now borrow planes directly throughout each pass.
  **Numerical change in all three languages.** Zonohedral erosion now
  reflects the offsets and reverses the passes. Opening and closing no
  longer translate interior blocks. Rebuild the managed and native parts
  together and regenerate expected results involving erosion.

* Float32 convolution and optimized median sweeps share the full-plane
  layout check. A contiguous input owner needs a single check per call
  regardless of its depth.

* Rust [structure tensor filtering](docs/API.md#structure-tensors-in-rust)
  now uses `StructureTensor` in place of `TensorPlan`. Call
  `structure_tensor_into` for a single operation. The six-component
  representation is now `SymmetricMatrix3` (formerly `SymmetricTensor3`).
  The borrowed layout, component order and binding signatures are unchanged.

* Rust [prepared filters](docs/API.md#reuse-rust-filters) use `apply` with
  the source first and destination last. Pass scratch before the destination.
  The new `gaussian_into` prepares temporary coefficients and scratch.
  Binary lines have named byte and packed erosion and dilation methods.
  `Rectangle` and `Neighborhood` now borrow dense views at execution and
  take the operation per call. Use `workspace_len` for scratch sizing,
  including on `Analysis` and `Spline`. Python, .NET and C signatures are unchanged.

* Rust [Fourier transforms](docs/API.md#fourier-transforms) now accept dense
  views directly. Reusable plans still support caller-owned workspace.
  Replace `Plan::columns(depth)` with `Plan::complex_1d(length)` and
  `z_slabs_in_place` with `complex_1d_in_place`. For Z, the batch size
  is the number of complex values per plane. Python and .NET are unchanged.

* Noise operations take a caller-owned [RandomGenerator](docs/API.md#noise-generation).
  In Rust replace the seed and offset arguments with `&mut rng`. In .NET
  the generator overloads supplement the indexed calls. No C ABI change.

* [Typed API consolidation](notes/TYPE_AUDIT.md) removes type-suffixed Rust
  and Python convenience calls. Use the generic entry points. .NET callers
  keep the same public overloads. Deploy matching native and managed builds.
* Rust dense equalization now accepts signed 8- and 16-bit spans with a
  custom output interval. Left-edge histogram replacement and accumulation
  accept the same eight source types.

## 0.1.0

First published release of the Rust library with Python wheels on PyPI
and .NET 10 packages on NuGet.

* Synchronous CPU kernels operate on borrowed data and write to
  caller-owned destinations. Supported operations include filters,
  geometry, segmentation, measurements, feature detection and real and
  complex Fourier transforms.
* Python API revision 1 adds `open_backend(path=None)` for selecting a
  matched numerical library, `BackendUnavailableError` for pre-execution
  fallback and `validate_sampling_source` for zero-copy layout checks.
* The Python interface works on resident arrays. Rust and .NET also
  support independently allocated planes for selected operations, including
  separate XY and Z Fourier passes. The host schedules work and retains
  the required input region.
* TIFF and BigTIFF, local Zarr v3 and HDF5 use separate optional native
  libraries. Building the numerical library requires none of them.
* The [candidate workflow](notes/PACKAGING.md) builds numerical and optional
  TIFF, Zarr and HDF5 packages for macOS arm64 and x64, Windows x64 and
  Linux x64. It checks installation before assembling the verified download. The Python wheel resolves the
  bundled library unless an explicit path override is given.
* Source version 0.1.0 is shared across the Rust, Python and managed
  components. The .NET assembly identity remains 1.0.0.0 so existing
  StackProcessing references continue to resolve.

Consult the [API guide](docs/API.md) for per-operation differences,
the [release definition](notes/RELEASE.md) for limits on layouts and
precision, and the [verification record](notes/BASELINE.md) for tested
configurations. PyPI and NuGet distribution are pending.
