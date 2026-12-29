# Change log

## 0.2.0 (unreleased)

* [Convolution](spec/operations/convolution-3d.md#orientation) now samples
  at `p − d` for a weight at offset `d`. Use `correlate_into` for `p + d`.
  Both use the same accumulator for a given pixel type. This changes standard
  Python and .NET correlation sums for 8- and 16-bit integers to Float32.
  Rust retains `correlate_wide_into` for explicit Float64 accumulation.
  Finite differences keep their documented signs. Rebuild the bindings and
  native library together for numerical API revision 4 and ABI 2.
* Integer Sobel supports wrapping and widened arithmetic. Use Rust
  `derivatives::sobel_wide_into` or Python `directional="wide"` to preserve
  falling edges on unsigned images. The saturating variant has been removed.
* Rust XY convolution and derivative calls now take `types::Boundary`.
  Choose `Boundary::Zero` or `Boundary::Nearest` for zero or replicated edges.

* Import Rust derivative operations from `derivatives`. The prepared type
  is `derivatives::Operator` and its sample trait is `derivatives::OperatorSample`.
  Use `partial_into` and `partial_windowed_into` for one-axis differences.
  Their arguments, numerical behavior and binding names are unchanged.

* Rust's `Convolution` is now `Kernel`. For complete images,
  `kernel.convolve(src, dst)` and `filter.apply(src, dst)` on Gaussian, box
  and structure tensor filters manage scratch automatically. Reuse storage
  with `convolve_with_workspace` or `apply_with_workspace`. Prepared windowed
  calls still take scratch. Rust methods named `workspace_len` are now
  `required_workspace`. The free functions and bindings are unchanged.

* Rust's `axis_input_range` is now `convolution::required_z_planes`.
  Import it from `convolution`. The .NET name remains `Native.AxisInputRange`.

* Rust's `color::map_rgb_into` now borrows three 256-entry tables. Pass
  `[&red, &green, &blue]` for independent curves or `[&curve; 3]` to share
  one curve. The .NET interface is unchanged.

* Rust numerical operations now return `ImageError`, including ball morphology
  and plane convolution. Use `?` across these calls without boxing. Match
  `Radius` for unsupported ball radii and `Coverage` for missing input planes.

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
  rules across volumes and windows. Rebuild both bindings with API revision 4.
* Rust spectral helpers and FFT plans share `Complex32`. Use `Complex<T>`
  for generic storage. The independent FFT implementation now lives in
  the test suite.

* `View::compare_into(rhs, comparison, dst)` accepts either a scalar threshold
  or a second image. Use `mask.logic_into(rhs, op, dst)` for binary inputs.
  For scalar thresholds use `compare_into` on a `View` or `Window` with a
  `ViewMut<u8, D>` destination. This replaces the two root threshold functions.
  Generic wrappers use `types::ComparisonOperand<T, D, Dest>`.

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
  API revision 4 within ABI 2 and verify their required native exports
  during initialization. See [binding compatibility](spec/bindings.md#numerical-compatibility).

* Python and .NET now expose [all 64 stretch pairs and two-field XYZ
  cross products](spec/operations/typed-spans.md). Use matched native builds.
  A direct stretch avoids intermediate quantization and storage. Rust adds
  `linear_algebra::cross_fields_into` for independent component slices.

* The [Rust modules](docs/API.md#rust-modules) follow the source tree.
  Structure tensor filters live in `derivatives`. Import PCA and symmetric
  eigensolvers from `linear_algebra`.
* Dense structure tensor plans return descending eigenvalues. In Python,
  replace `full=` with `vectors="largest"` (default), `"middle"`, `"smallest"`
  or `"full"`. See [choosing a direction](docs/API.md#choosing-a-structure-tensor-direction)
  for output shapes and ordering.
* Use `types::complex_from_cartesian_into` or `types::complex_from_polar_into`
  to combine two channels into complex samples. With the `fft` feature,
  use `forward_into` and `inverse_into` for complex Fourier transforms,
  or `forward_in_place` and `inverse_in_place` to replace the input.
  These names apply to free functions in `fft` and methods on `fft::Plan`.
* Use `color` for RGB operations. Shared views, `Vector3` and
  `SymmetricMatrix3` are available under `types` and at the crate root.
  [Complex samples](docs/API.md#vector-fields-and-complex-samples) are
  available under `types` and `fft` as `Complex`, `Complex32` and `Complex64` in every build.
* Use `convolution` for Gaussian smoothing and box filters, and `derivatives`
  for Gaussian derivatives and `GaussianDerivative` settings. The standalone
  `gaussian` module is retired. Filtering and morphology share `types::Boundary`.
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
  Import `mean!`, `var!`, `std!`, `skew!` and `kurt!` from `reductions` alongside `HistogramView`.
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
  take the operation per call. Use `required_workspace` for scratch sizing,
  including on `Operator` and `Spline`. Python, .NET and C signatures are unchanged.

* Rust [Fourier transforms](docs/API.md#fourier-transforms) now accept dense
  views directly. `forward_real_destructive_into` eliminates the real row
  copy. `inverse_real_destructive_into` reuses the spectrum as workspace.
  Both write a separate result. Use `forward_work_len()` and `inverse_work_len()`
  to size the plan's complex scratch. For independent slabs, call
  `forward_1d_in_place` or `inverse_1d_in_place` on a `Plan::complex_1d(length)`.
  For Z, the batch size is the number of complex values per plane.
  Python and .NET are unchanged.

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
