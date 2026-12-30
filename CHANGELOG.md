# Change log

## 0.2.0 (unreleased)

* Rust accepts [YX images](docs/API.md#two-dimensional-images) directly
  for convolution, smoothing, median, morphology and differential filters.
  Use `Vector2` and `SymmetricMatrix2` for XY fields. Planar structure tensors
  use rolling rows. Corner responses, strict peaks, scale-space peaks and
  subpixel stationary points now have 2D forms. Existing 3D plane operations
  retain their spatial conventions. Where the compiler cannot
  infer array length, annotate parameters such as `sigma: [f64; 3]`.

* Python and .NET support [planar images](spec/operations/planar.md)
  at numerical API revision 11. Python infers rank from the array. In
  .NET pass a `Shape2` for a standalone image. Region operations support
  independent full-width strips for local derivatives, structure tensors,
  distance and complete-domain object edits. Packed disk passes operate
  on UInt64 rows. A 3D image with depth one retains its Z boundaries.

* Rust YX views now support component labeling, object editing, distance
  transforms, crop, resize, coordinate sampling, splines and FFTs. For
  `fill_holes` the XY border closes four-connected background regions.
  The inclusive size limit still applies. In 3D a region touching an
  outer face remains open, including at depth one.

* Rust `Affine2` and `Affine3` now construct translations, scales,
  reflections, rotations and shears. Compose them in application order
  with `then`. Use `Mapping::from(map)` for Cartesian affine maps.
  The separate shear mapping is retired. Python `shear_plan` keeps its
  signature and uses affine arithmetic, which can change rounding near
  interpolation ties.

* Rust registration takes `Point3<f64>` and returns `Affine3` maps with
  named `linear` and `translation` fields. Use `map.transform(point)` and
  `map.inverse()?`. Planar registration uses `Point2<f64>`, `Matrix2`,
  `SymmetricMatrix2`, `Affine2`, `register_plane` and `affine_plane_into`.
  Planar RANSAC now takes named point pairs and returns `fit.transform`.
  Rust uses `plane` for XY operations, including `fit_plane_translation`,
  `register_plane_ransac`, `distance_plane_into`, `matching_plane_distance`,
  `resample_plane_into`, `euler_plane_into` and `EulerPlane`.
  Python and .NET signatures are unchanged.

* Rust histograms now count pixels directly with `view.histogram_into(&mut bins)?`
  or `view.binned_into(edges, &mut bins)?`. Use their `accumulate_` forms
  across chunks. Equalization takes matching `View` and `ViewMut` images,
  skipping padding and unused capacity. The .NET span API is unchanged.

* The Rust module `chunkprocessing::reductions` is now
  `chunkprocessing::statistics`. Import `HistogramView`,
  `Statistics`, `Moments3` and projection functions from the same module.

* Rust noise operations are methods of `noise::RandomGenerator`. Call
  `rng.add_normal_into`, `rng.add_poisson_into` or `rng.salt_and_pepper_into`
  with the source first and destination last. The .NET signatures are unchanged.

* Rust morphology now exposes `remove_small_objects` and `fill_holes` with
  separate workspace and windowed forms. Python and .NET calls are unchanged.

* Rust `Vector3` wraps an XYZ array and exposes field operations as methods.
  `Matrix3` supplies linear maps for projection and geometric transforms.
  Use `matrix.trace()` and `matrix.determinant()` for single matrices or
  their `_into` methods for fields. Symmetric eigensolvers are methods of
  `SymmetricMatrix3`. `linear_algebra::pca_into` handles resident channels.

* Measure lengths, unsigned surface areas and binary foreground volumes
  with explicit XY or XYZ spacing in Rust, Python and .NET. In Rust,
  `triangle.surface_area(spacing)` and `mesh.surface_area(spacing)` replace
  the free function. Import `geometry::SurfaceArea` for face slices and
  `geometry::Length` for segment slices.

* Rasterize points, segments and surface triangles directly into an
  existing image with Rust `geometry::Draw`, Python `draw_into` or .NET
  `Native.DrawInto`. Detector batches can go directly to two output
  planes. Optional Z bounds and in-place sorting support other sources.
  Rebuild both wrappers with the revision 11 native library (ABI 3).

* Rust `View::extrema` finds subpixel stationary points from the
  three partials. It classifies them using interpolated Hessian eigenvalues.
  Python and .NET add volume and plane batches, Hessian sampling, trace,
  determinant, intersections and affine transforms. Require a matching
  revision 11 native build. Image geometry methods on `View` pair allocating calls
  with resumable `_into` methods for caller-owned output. Pairwise
  intersection batches use the same Rust scan in both bindings.

* Surface extraction stays open at physical boundaries. Use `surface_caps`
  or .NET `SurfaceCapsPlaneInto` to add display geometry separately.
  Rust also adds subpixel zero contours, segment and triangle intersections,
  and in-place affine transformations on primitives and batches.

* Rust `geometry` groups spatial and scale extrema with marching tetrahedra
  and surface area. `types::Triangle<T>` holds three ordered `Point3<T>`
  vertices. The .NET binding adds `MarchingTetrahedraPlaneInto` and
  `SurfaceArea` for bounded streaming. Rebuild the managed assembly and
  native library together at numerical revision 11. ABI 3 is unchanged.

* Rust `derivatives` provides `harris_response3_into`, `forstner_response3_into`
  and `hessian_response3_into` with `HessianResponse`. On Float32 volumes,
  `View::fast_extrema` and `View::scale_extrema` return `Vec<Point3<usize>>`
  in scan order. Use `point.xyz()` for Cartesian coordinates and `point.zyx()`
  for array indexing. Import `Point3` from `types` or the crate root.
  Use `fast_extrema_plane_into` with `CriticalKind::Maximum`, `Minimum` or
  `Unknown` (either polarity) for spatial selection in a stream. The .NET interface is unchanged.

* Rust `View::clamp_into([lo, hi], dst)` replaces the two unary clamp
  variants and the separate extended clamp. It accepts all Float32 bounds,
  propagates NaN and applies the upper limit last. The .NET binding keeps
  its strict and extended checks. Both routes use one kernel.
* Use `src.stretch_into(input, output, dst)` on a numeric or binary view.
  The destination selects the output type. Import `SaturatingFrom` from
  `types`. Pointwise methods now live with the views they act on and
  the Rust `intensity` module has been removed.
* Rust `cast_into` and `saturating_cast_into` are methods of `View` and
  `BinaryView`. A mask converts to numeric zero or one, whether stored as
  bytes or packed bits. Numeric byte views preserve the original intensities
  when widening. Use `BinaryView::copy_into` for mask storage conversion.

* Rust histogram equalization now lives in `statistics`. Use
  `HistogramView::dense::<T>`, `integer`, `uniform` or `explicit` to borrow
  coordinates and counts once. Call `h.equalize_dense_into`,
  `h.equalize_bins_into` or `h.equalize_keys_into` according to the model.
  Use `h.equalizer([low, high])` for custom output bounds and
  `HistogramView::equalize_prepared_dense_into` for prefix-only replay.
  Existing .NET signatures remain unchanged.

* Rust pointwise arithmetic, comparisons, ranges, masking and unary transforms
  are methods on `View`. Import `Arithmetic`, `Comparison`, `Logic`, `Operand`
  and `Unary` from `chunkprocessing::types`.
  Use `View::bitwise_into` and `bitwise_not_into` for
  raw bytes, and `BinaryView::logic_into` and `not_into` for masks. Bitwise
  difference clears the bits set in the second byte. Logical difference
  keeps foreground only where the second mask is false. Python and .NET
  retain their existing interfaces and behavior.

* [Convolution](spec/operations/convolution-3d.md#orientation) now samples
  at `p − d` for a weight at offset `d`. Use `correlate_into` for `p + d`.
  Both use the same accumulator for a given pixel type. This changes standard
  Python and .NET correlation sums for 8- and 16-bit integers to Float32.
  Rust retains `correlate_wide_into` for explicit Float64 accumulation.
  Rebuild the bindings and
  native library together using ABI 3.
* Integer Sobel supports wrapping and widened arithmetic. Use Rust
  `derivatives::sobel_wide_into` or Python `directional="wide"` to preserve
  falling edges on unsigned images. The saturating variant has been removed.
* **Boundary defaults change in Rust, Python and .NET.** Filters with a
  selectable exterior now default to zero, including Gaussian smoothing.
  Select reflection explicitly to preserve the earlier Gaussian edges.
  Python gradient and Hessian analysis previously extended the nearest sample.
  See [physical boundary rules](spec/operations/boundary.md) for all modes.
* Rust uses `Boundary::Constant(value)` for a typed fill. Gaussian and Kernel
  accept one rule or separate ZYX rules. GaussianNumerics selects arithmetic
  independently. Python and .NET expose boundary and fill arguments for
  convolution and correlation on complete images and borrowed windows.

* Import Rust derivative operations from `derivatives`. The prepared type
  is `derivatives::Operator` and its sample trait is `derivatives::OperatorSample`.
  Use `partial_into` and `partial_windowed_into` for one-axis differences.
  The first derivative is now `(next − previous) / 2`. This reverses
  orders 1, 3 and 5 and all direct gradient components in Rust, Python
  and .NET. A rising unit ramp gives +1 in the interior. Call signatures
  in both bindings stay the same. Rebuild paired binaries for ABI 3.
* Use `derivatives::Partial::new(Axis::X, 1)?` for a reusable centered
  stencil or `derivatives::GaussianPartial::new([1.; 3], [0, 0, 1])?`
  for a sampled Gaussian derivative. Both support `boundary`, `boundaries`
  and `convolve`. Gaussian pass descriptors are private.
* Rust Gaussian derivatives now use `GaussianPartial` methods exclusively.
  Use `required_workspace` for floating output or `required_integer_workspace`
  for matching integer output. Both return element counts. The single first
  partial retains its optimized plane path and accepts one line for lower
  memory use. Both engines now share the same coefficient calculation.
  Scaling during coefficient construction can change the last bits of
  earlier results. Python and .NET signatures stay the same.

* Rust uses `Kernel::new`, `Kernel::separable`, `Gaussian::new` and
  `convolution::Box::new`. All four support `convolve`,
  `convolve_with_workspace` and `convolve_windowed`. The latter two
  reuse caller-owned storage sized by `required_workspace`. Structure
  tensor filters use `apply` with the same workspace convention.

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
  private. Use `View::saturating_cast_into` for explicit conversions.
  Generic stretch calls need only `S: Scalar` and `D: Scalar`. Generic rank
  filters use `RankOutput<T>` for their destination type.

* Use `Boundary::Periodic` in Rust, `boundary="periodic"` in Python and
  `Boundary.Periodic` in .NET. Gaussian and median share physical boundary
  rules across volumes and windows. Rebuild both bindings with the matching native library.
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
  API revision 11 within ABI 3 and verify their required native exports
  during initialization. See [binding compatibility](spec/bindings.md#numerical-compatibility).

* Python and .NET now expose [all 64 stretch pairs and two-field XYZ
  cross products](spec/operations/typed-spans.md). Use matched native builds.
  A direct stretch avoids intermediate quantization and storage. Rust adds
  `Vector3::cross_fields_into` for independent component slices.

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
  for Gaussian derivatives and `GaussianPartial` settings. The standalone
  `gaussian` module is retired. Filtering and morphology share `types::Boundary`.
* Rust [morphology](docs/API.md#morphology) groups structuring elements,
  extrema, connected components, object edits and distance transforms in
  `chunkprocessing::morphology`. The separate `objects` module is removed.
* [Rust numerical calls](spec/operations/argument-order.md) now put sources
  first and destinations last, including windowed median and labeling,
  FFT plans and sampling. Dense calls infer dimensions from views.
  Use `Pca::solve_into((values, rows))` and
  `statistics::merge_counts_into(counts, dst)`. The Python, .NET and
  private C argument order is unchanged.
* Rust [whole-image operations](spec/operations/argument-order.md#automatic-workspace)
  manage scratch by default. For example, use `median_into(src, radius, dst)`
  or `median_with_workspace_into(src, radius, work, dst)` to reuse a buffer.
  Named morphology methods share `apply_with_workspace` for pooled execution.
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

* Rust [unsigned distance and label bounds](spec/operations/dense-spatial.md)
  take the shape from the source view. Use `morphology::edt_into(src, dst)`
  and `morphology::bounding_boxes_into(labels, starts, stops, present)`.
  Bounding boxes follow the input axes directly for one through four dimensions.
  Python and the native entry points keep their argument order.

* Rust [histogram queries](docs/API.md#histogram-queries) now distinguish
  `otsu_threshold()` and `moments_threshold()` from `moment(order, center)`.
  Call `mean()`, `var()`, `std()`, `skew()` and `kurt()` directly on `HistogramView`.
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
