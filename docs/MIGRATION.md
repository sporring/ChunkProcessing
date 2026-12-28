# From v0.1.0 to v0.2.0 (in development)

This guide compares the Git tag `v0.1.0` with the working sources intended
for v0.2.0. The current Python development version is `0.2.0.dev1` and the Cargo and NuGet version is `0.2.0-dev.1`. Use a matching
local build of the [Python wheel and NuGet package](PACKAGING.md) or
[build from source](API.md#build-from-source). A package installed from
the public 0.1.0 release lacks these additions. Keep the numerical library
beside its matching adapter. An old `CHUNKPROCESSING_LIB` override can
select an incompatible binary.

## Binding compatibility

Use the distribution version to select packages. Use the public API
revision to select a numerical adapter. Let ChunkProcessing validate its
own native binary during initialization.

| Check | Python | .NET |
|---|---|---|
| Binding implements the required contract | `getattr(cp, "API_REVISION", 0) >= 2` | `Native.ApiRevision >= 2` |
| Native backend ready | `cp.open_backend()` succeeds | `Native.IsAvailable` |
| Failure detail | `cp.BackendUnavailableError` | `Native.UnavailableReason` |

A matching build reports ABI 1 and numerical API revision 2. A later
revision on ABI 1 is acceptable if all required exports are present.
A library without the revision query is too old for these bindings.
Replace stale overrides and restart after replacing a loaded file.
Storage backends have independent loading contracts. See the
[compatibility specification](../spec/bindings.md#numerical-compatibility).

## Choose a call by input layout

| Input | Rust | Python | .NET |
|---|---|---|---|
| One complete image | Short names taking `View` and `ViewMut` | `cp.*_into(src, …)` | `Native.*Into(shape, src, …)` or a flat span for threshold |
| Consecutive Z owners, possibly with a halo | `Window::slabs` with `*_windowed_into` or `apply_windowed` | `w = cp.window(shape, slabs, first_z=…)` then `w.*_into(z, …)` | `Native.*WindowInto(shape, slabs, z, …)` |
| One scheduled output plane | `PlaneWindow` where supported | Use a depth-one output on a window | Existing `*PlaneInto` methods |
| Independently tiled X, Y and Z | `Window::grid` for kernels supporting tiled rows | No general grid adapter | No general grid adapter |

Paired full-volume Rust calls infer the complete shape from the views. Keep
the window call for a global offset. Reuse plans for repeated applications.
Windowed labeling and object edits require **all** input owners and an entire
destination. For genuinely streamed labels use the Rust or .NET scan,
face merge, compaction and remapping calls. A label may change after a
bridge in the last plane.

See [paired calls and examples](API.md#whole-volumes-and-z-windows) and
the [operation contract](../spec/operations/volume.md) for precise
signatures. The numerical kernel controls halo coverage. Scheduling,
ownership and release stay with the caller.

## Rust source changes

Update imports in Rust callers. The [module map](API.md#rust-modules)
also covers the shorter crate-root exports. The module moves leave Python
and .NET method names, buffer layouts and the private native symbols intact.

| Previous Rust path | Development path |
|---|---|
| `components` | `color` for RGB and `linear_algebra` for XYZ. Existing `[x, y, z]` arguments work directly with [`types::Vector3`](API.md#vector-fields-and-complex-samples). |
| `tensor` | `structure_tensor`. For the matrix field itself use `types::SymmetricMatrix3` or `SymmetricMatrix3`. |
| `equalization` | Import `SparseKey`, `prepare_equalization` and all `equalize_*_into` functions directly from `intensity`. |
| `spectra` | Use `fft::FftPlan` and `fft::compose_into(a, b, polar, dst)` for the pair-based API. The `fft` feature adds `fft::Plan` and the one-call transforms, including `fft::complex_into(src, inverse, dst)`. |

Use `chunkprocessing::morphology` for structuring elements, footprint
ranks, extrema, labeling, bounding boxes, object edits and distance
transforms. Replace `objects::` with `morphology::`. Import `Ball`,
`Rectangle`, `Neighborhood`, `Operation`, `GreySample` and `Propagate`
from this same module. Import the shared `Mode` from `chunkprocessing::types`
or from the crate root. The Python and .NET calls are unchanged.

The Rust modules `convolution`, `derivative`, `gaussian` and `median` now
sit at the crate root. Replace the former `filters` imports with the
corresponding operation module. For example, use `median::median_into`,
`derivative::gradient_into` and `gaussian::gaussian_derivative_into`.
The `array_filters` module has been removed. Its explicit-border Gaussian call
is now `gaussian::gaussian_with_boundary_into`. Use `Gaussian::new(sigma)?`
for reflected ZYX smoothing. For explicit settings replace the old
three-argument constructor with `Gaussian::with_options(sigma, radius, options)?`.
The two previous numerical choices are `GaussianOptions::XYZ_ZERO` and
`GaussianOptions::ZYX_REFLECT`. Both are values that can be customized.
Changing `.boundary(...)` alone never changes the other settings. See
[Gaussian smoothing](../spec/operations/gaussian-3d.md#rust-calls).

`Convolution::new(kernel)?` and `Convolution::separable([kx, ky, kz])?`
borrow the caller's weights. The latter rounds each axis result to the
sample type. Both reuse caller storage through `apply` and `apply_windowed`.
These new configuration choices are Rust APIs. Python and .NET keep
their existing defaults and do not yet expose arbitrary combinations.

Replace both `chunkprocessing::geometry` and `chunkprocessing::sampling`
with `chunkprocessing::resampling`. The two former modules have been removed.
For example, use `use chunkprocessing::resampling::{resize_into, Interpolation, Mapping, Spline};`
for both endpoint resize and coordinate sampling. Python and .NET call names
are unchanged by this module rename.

For a complete image pass a `View` directly. Import the function from
the crate root or its operation module, such as `median::median_into`,
`resampling::resize_into` or `morphology::label_into`. For an existing
`Window`, insert `_windowed` before `_into` and place scratch before the
destination.
For example, use `maximum_windowed_into`, `threshold_windowed_into` and
`morphology::DistanceWorkspace::signed_windowed_into`. This preserves
global origins, partial outputs and halo checks. See the [complete list of changed Rust signatures](../spec/operations/argument-order.md).

- Pass `(window, radius, scratch, dst)` to `median::median_windowed_into`.
  Plane median takes `(planes, z, radius, scratch, dst)` with a contiguous
  `ViewMut<T, 2>` for one complete YX plane.
- Pass `(window, connectivity, parents, dst)` to `morphology::label_windowed_into`.
  For six-connected byte masks use `connected_components_windowed_into(window, parents, dst)`.
  Both destinations are contiguous `ViewMut` values covering the full domain.
- Dense Gaussian and Sobel variants, planar geometry, spectrum shift and
  sampling take views. Keep explicit source shape and strides for interleaved
  sampling. Pass workspace before output on splines and FFT plans.
- Use `pca.solve_into(scratch, (values, rows))` and
  `reductions::merge_counts_into(counts, dst)`. The output pair and
  changed merge name prevent accidentally reusing the old buffer order.
- Python, .NET and private C argument order stays the same.

For flat thresholding use `threshold_into` with a pair of views of shape
`[n]` for any positive sample count. Rust views require positive extents.
The Python and .NET span adapters still accept empty buffers. Their public
names and the private C entry points are unchanged by this Rust rename.

| Earlier code | Current code |
|---|---|
| `ImageView`, `ImageViewMut` | `View`, `ViewMut`. Keep ZYX extents and element strides. |
| `objects::edt_into(shape, src, dst, line)` | `morphology::edt_into(src, line, dst)` with matching contiguous `View` and `ViewMut`. Keep one Float64 triple per position on the longest axis. |
| `objects::boxes_into(shape, labels, starts, stops, present)` | `morphology::boxes_into(labels, starts, stops, present)` with a contiguous label `View`. Make the same change for `boxes_rank_into`. |
| Separate plane dimensions and implicitly positioned slices | `PlaneWindow::new(dims, first_z, &planes)?`. Pass the global output Z separately. Use `from_owners` for custom owners. |
| Typed convolution helpers | `convolve_into`, `convolve_axis_into`, `convolve_plane_into` and `convolve_axis_plane_into` infer sample and weight types. Keep `correlate_wide_into` for Float64 accumulation. |
| `Gaussian::apply_into` or typed helpers | `g.apply(view, work, dst)` or `g.apply_windowed(window, work, dst)`. A one-off `gaussian_into` allocates its own taps and workspace. |
| `TensorPlan`, six unnamed inputs or outputs | `StructureTensor` with `apply` or `apply_windowed`. Use `SymmetricMatrix3` with named XX, XY, XZ, YY, YZ, ZZ fields for tensors, Hessians, responses and eigensystems. |
| Footprint and rectangle `apply_into`, `rank_into`, `workspace` | [Prepared filters](API.md#reuse-rust-filters) take views, an operation and caller scratch before the destination. Use `apply`, `rank`, `workspace_len` and named filter methods. Analysis and spline sizing also use `workspace_len`. |
| `binary_lines`, `binary_plan`, `binary_branches` | [Ball](API.md#ball-morphology-in-rust) uses `Ball::new(radius)?`. Select `.approximate()` for directional passes. Use `.xy()` for two spatial dimensions. Query `passes`, `decompose` or `branches` on the chosen ball. |
| `Plan::columns`, `z_slabs_in_place` | [FFT](API.md#fourier-transforms) uses `fft::Plan::complex_1d(length)` and `complex_1d_in_place`. Batch size counts independent transforms. One-call real and complex transforms accept dense views. |
| Separate noise seed and first sample | Pass a mutable [RandomGenerator](API.md#noise-generation). Use `new`, `seeded` or `seeded_at`. Advance once per new sample and reuse halos. |
| `otsu(keys, counts)`, `moments(keys, counts)`, `quantile(keys, counts, q)` | Construct `HistogramView::integer`, `uniform` or `explicit`. Call `otsu_threshold()`, `moments_threshold()` or `quantile(q)`. `moment(order, center)` is a population moment. See [histogram queries](API.md#histogram-queries) for statistics macros. |
| Same-type `stretch_into` | `stretch_into::<S, D>` accepts independent source and destination types. Type inference normally suffices. The scale is computed in Float64. The per-sample map uses Float64 if either endpoint type is Int32, UInt32 or Float64, otherwise Float32. |

See the [typed function mapping](TYPE_AUDIT.md) for casts, histogram
accumulation, equalization, sampling, statistics and removed aliases.

## Binding changes

See the [consumer verification prompts](CONSUMER_PROMPTS.md) for qim3d and StackProcessing.

- **Python** uses `threshold_into`, `maximum_into`, `minimum_into` and
  `correlate_into` in place of the four old type-suffixed convenience
  functions. The module and `open_backend()` expose the same functions.
  Existing whole-array callers need no window construction. The new
  direct stencil names are distinct from the existing smoothed analysis
  functions. Read [Python layouts and eligibility](../spec/python.md).
- **.NET** supports offsets in `Plane`, full-XY slabs, `BinaryPlanXY`,
  `HistogramView`, generator overloads, six-connected label replay and
  [memory accounting](../spec/bindings.md#net-numerical-memory-accounting).
  Read the table from the **loaded assembly**. Use `WindowWorkspaceBytes`
  for new window calls and `PlaneWorkspaceBytes` for existing plane calls.
- **Mixed stretch** is available as `Native.StretchInto` and Python
  `stretch_into` for all 64 scalar pairs. A direct integer store rounds
  once. See [fusion conditions](../spec/operations/typed-spans.md#fusion-conditions)
  before replacing an existing cast. Use matching native and wrapper builds.
- **Two XYZ fields** use Rust `linear_algebra::cross_fields_into`, Python
  `cross3_into` or .NET `Native.Cross3Into`. Float32 and Float64 products
  round separately before subtraction. The Rust constant-vector call stays
  `cross_into`.
- **Packed masks** use caller-owned UInt64 rows. Threshold, comparison,
  Boolean algebra, counting and approximate morphology can stay packed.
  See [packed binary images](API.md#packed-binary-images) for row pitch
  and tail rules. Ordinary Python bool and .NET byte outputs remain available.

## Results to recheck

Zonohedral erosion now reflects offsets and reverses the order of the
directional passes. Regenerate expected erosion, opening and closing
results. Exact ball filtering and directional approximation have different
footprints. Selecting XY also changes the treatment of the Z exterior.
Check stretch values near rounding boundaries when moving to Float64
arithmetic. Int32 fixed and axis convolution now accumulate in Float64.
A unit coefficient preserves 16,777,217. See the [numerical rules](../spec/numerics.md). Preserve strict Python versus inclusive .NET thresholding,
the selected correlation precision and the distinction between reflected
ZYX and zero-exterior XYZ Gaussian smoothing.
