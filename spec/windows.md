# Borrowed image windows and operation interfaces

**Contract for the first CPU implementation.** This fixes the function-level subset of the [design](../DESIGN.md#one-operation-on-a-chunk-or-a-list). The Rust crate stays independent of both clients. [StackProcessing 27da9d6](https://github.com/sporring/stackProcessing/tree/27da9d61b87eb19ef5c9a8c1eab36496ef986897) and [qim3d 1.7.0](https://github.com/qim-center/qim3d/tree/6bebbc454d45f562ebd219231e6bccadf95a6c1c) own their public APIs.

```rust
let shape = Shape::new([3, 5, 7])?;
let src = View::new(&pixels, shape)?;
let dst = ViewMut::new(&mut result, shape)?;
maximum_into(src, [true; 3], dst)?;
```

For a streamed call use the windowed counterpart in the same module.
See [complete views and paired names](operations/volume.md).

```rust
let src = Window::slabs(shape, 0, &planes)?;
let dst = ViewMut::new(&mut result, Shape::new([1, height, width])?)?.at([z, 0, 0])?;
maximum_windowed_into(src, [true; 3], dst)?;
```

A `View` borrows one buffer for reading. A `ViewMut` borrows one buffer
exclusively for writing. Each describes a region and its strides in elements.
A `Window` provides read access across one or more views within a logical
domain, including any available halo.

## Coordinates and storage

Names are exported at the crate root. Window samples require `T: Copy`. Signatures below elide lifetimes and use D for const rank, T for scalar type, and Result<V> for Result<V, ImageError>. Constructors validate before returning. Rank is 1–4 with last axis X, usually ZYX or TZYX. Each extent is positive. Preserve singleton axes. Coordinates are global u64, zero-based and half-open. Rust views require nonempty extents. Python and .NET span adapters can handle empty threshold buffers.

```text
Shape<D>::new(extents: [u64; D]) -> Result<Self>
    .extents() -> [u64; D]
    .elements() -> Result<usize>
Region<D>::new(origin: [u64; D], shape: Shape<D>) -> Result<Self>
    .origin() -> [u64; D]
    .end() -> [u64; D]
    .shape() -> Shape<D>
    .intersection(other: Self) -> Option<Self>
    .expand(halo: Halo<D>, domain: Shape<D>) -> Result<Self>
Halo<D>::new(before: [u64; D], after: [u64; D]) -> Self
Boundary::{Zero, Reflect}.map(index: i128, length: u64) -> Option<u64>
```

A region includes its origin and excludes its end on every axis, so each
coordinate satisfies `origin[i] <= p[i] < end[i]`. If two regions touch
only at a face, edge or corner, `intersection` returns `None` in either order.

A shape need not fit memory. Only local dense allocations and element counts require an addressable product. Region creation checks end overflow. Expand requires an in-domain region, saturates outward and clips to the physical domain, including near u64::MAX. Zero maps outside to None. Reflect repeats edge samples with period 2n including negative indices. Both return None for length zero. Distinguish the modes even where maxima happen to agree.

```text
View<'a,T,D>::new(data: &'a [T], shape: Shape<D>) -> Result<Self>
View<'a,T,D>::strided(data: &'a [T], shape: Shape<D>, strides: [usize; D]) -> Result<Self>
    .at(origin: [u64; D]) -> Result<Self>
    .shape() -> Shape<D>
    .region() -> Region<D>
ViewMut<'a,T,D> has the same constructors with &'a mut [T] and the same methods.
```

A view starts at the slice's first sample. Use subslices for an offset. Only the reachable prefix must fit. Larger tails and row padding are untouched. Strides are **elements** in Rust, in logical axis order. Require unit X stride and positive, non-overlapping outer pitches, each at least the occupied span of the faster axes. Check local indexing and byte reach. Dense constructors derive C order. The adapters check dtype, alignment, byte order, divisibility of byte strides, active byte range, writeability and overlap before forming slices. Negative strides, transposed rows, interleaved components or broadcasting require separate adapter paths. No implicit layout conversion.

## Windows

```text
Window<'a,T,D>::whole(data: &'a [T], shape: Shape<D>) -> Result<Self>
Window<'a,T,D>::singleton(domain: Shape<D>, view: View<'a,T,D>) -> Result<Self>
Window<'a,T,D>::slabs(domain: Shape<D>, axis: usize, views: &'a [View<'a,T,D>]) -> Result<Self>
Window<'a,T,D>::grid(domain: Shape<D>, cell: Shape<D>, views: &'a [View<'a,T,D>]) -> Result<Self>
    .shape() -> Shape<D>
    .region() -> Region<D>
    .row_from(point: [u64; D]) -> Option<&'a [T]>
```

Shape is the logical domain, region is available coverage. All views must lie within the domain. `Window::singleton(domain, view)` borrows exactly one view. It may be
strided, cover a subregion and start at a nonzero global coordinate.
`Window::whole(data, shape)` is shorthand for a singleton covering the
full domain with contiguous samples at the origin.

Ordered slabs must exactly abut, with identical intervals on every other axis. Axis must be below D. A one-view slab list or valid one-cell grid uses singleton storage. A grid uses regular cells anchored at zero and clipped only at physical edges. Infer the local rectangular table from the first and last cells. Verify count, origins and sizes in X-fastest order. A smaller valid rectangle is allowed if it covers the operation. Empty lists, overlaps, gaps, duplicated cells, invalid cell shapes and reordered slots fail. No global adjacency table.

`window.row_from(point)` borrows the contiguous samples from the global
coordinate `point` up to the current view's exclusive X end. It returns
`None` outside local coverage. To continue across a view boundary, advance
X by the returned length and call again. Resolve slabs and grid cells outside the inner pixel loop. Owners and the small descriptor table are borrowed synchronously, with safe Rust enforcing destination exclusivity. No global index cache or assembly of a new center-plus-halo image.

### Reusing a window in a sweep

For a whole result use a `View`. To emit partial results from a resident
volume, construct `Window::whole` once. A list with one
owner selects singleton storage during construction. Reuse the window for
successive output regions while its coverage and owners remain valid.
Validate each output's full support before writing. A single view may
begin at a nonzero global coordinate and may have padding between planes.
For full XY convolution and median, check plane contiguity once per
intersected owner per call. If any needed plane spans multiple owners
or has padding between rows, use the general row kernel for the call.
Do not allocate or retain a depth-sized table. A sweep must agree with
one whole output, including clipped halos, word seams and physical borders.

## Full XY plane windows

Use `PlaneWindow` for kernels that emit one XY plane at a global Z coordinate.
The window describes available input independently of the output request.
Plane indices are zero-based `usize`. Shape extents use `u64`.

```text
PlaneWindow<'a,T,P = &'a [T]>
    ::new(shape: Shape<3>, first_z: usize, planes: &'a [&'a [T]]) -> Result<Self>
    ::from_owners(shape: Shape<3>, first_z: usize, planes: &'a [P]) -> Result<Self>
    .shape() -> Shape<3>
    .range() -> Range<usize>
    .plane(z: usize) -> Option<&'a [T]>
```

Dimensions describe the entire [depth, height, width] domain. A nonempty
table supplies consecutive independent planes starting at `first_z`.
Both constructors check positive extents, checked height × width, exact
active lengths and the checked exclusive Z end within depth. The domain
product need never fit local memory. The default table stores slices.
Operation signatures abbreviate `PlaneWindow<'_, T, impl AsRef<[T]>>`
as `PlaneWindow<T>`.
`from_owners` also accepts stable `P: AsRef<[T]>` descriptors in place.
The caller guarantees their order and the same immutable slice on each lookup.
The window borrows both table and pixels. Construction checks each entry
once without scanning pixels. Copying the window copies only metadata.

For [binary morphology](operations/binary-images.md), `BinaryPlaneWindow`
uses the same Z convention and borrows canonical byte or packed planes.
Its `shape()` always counts pixels. Use matching storage for the output.

```rust
let src = BinaryPlaneWindow::bytes(Shape::new([100, 512, 512])?, 40, &planes)?;
line.apply(src, op, 42, BinaryViewMut::bytes(&mut dst, Shape::new([512, 512])?)?)?;
```

Each operation computes support for the requested global output Z, clips
at physical ends and selects that subrange in constant time before writing.
Extra planes are allowed on either side. Reject missing interior support,
including a shifted table of the right length, without changing output or
scratch. Check identity of borrowed pointers, asymmetric halos, singleton
axes, coordinate overflow, wide windows reused across outputs and equality
with exact clipped input. Require zero heap allocations during construction
and execution. Window reuse requires keeping all borrowed planes live.

The C and .NET interfaces still require exactly the clipped interval with
explicit global indices. Dense arrays, single XY operations, fixed triples
of real neighbors for keypoint selection and multi-output distance slabs
retain their existing contracts.

## Operation signatures

```text
Window<T,D>::compare_into(self, level: T, comparison: Comparison, dst: ViewMut<u8,D>) -> Result<()>
maximum_windowed_into<const D, T: OrderedSample>(src: Window<T,D>, axes: [bool; D], dst: ViewMut<T,D>) -> Result<()>
minimum_windowed_into<const D, T: OrderedSample>(src: Window<T,D>, axes: [bool; D], dst: ViewMut<T,D>) -> Result<()>
correlate_windowed_into<T: ConvolutionSample>(src: Window<T,3>, kernel: View<T::Weight,3>, dst: ViewMut<T,3>) -> Result<()>
correlate_wide_windowed_into<T: Scalar, K: Copy + Into<f64>>(src: Window<T,3>, kernel: View<K,3>, dst: ViewMut<T,3>) -> Result<()>
resampling::resize_windowed_into<T: Scalar>(src: Window<T,3>, shape: Shape<3>, mode: Interpolation, dst: ViewMut<T,3>) -> Result<()>
resampling::resize_into<T: Scalar>(src: View<T,3>, mode: Interpolation, dst: ViewMut<T,3>) -> Result<()>
morphology::connected_components_into(src: View<u8,3>, dst: ViewMut<u32,3>) -> Result<u32>
morphology::connected_components_with_workspace_into(src: View<u8,3>, parents: &mut [u32], dst: ViewMut<u32,3>) -> Result<u32>
convolve_windowed_into<T: ConvolutionSample>(src: Window<T,3>, kernel: View<T::Weight,3>, dst: ViewMut<T,3>) -> Result<()>
convolve_axis_windowed_into<T: ConvolutionSample>(src: Window<T,3>, axis: Axis, taps: &[T::Weight], dst: ViewMut<T,3>) -> Result<()>
Kernel::new(kernel: View<W,3>) -> Result<Self>
Kernel::separable(kernels: [&[W];3]) -> Result<Self>
Kernel::axis(axis: Axis, taps: &[W]) -> Result<Self>
    .boundary(boundary: Boundary) -> Self
    .boundaries(boundaries: [Boundary; 3]) -> Self
    .correlate(src: View<T,3>, dst: ViewMut<T,3>) -> Result<()>
    .correlate_with_workspace(src: View<T,3>, workspace: &mut [T], dst: ViewMut<T,3>) -> Result<()>
    .correlate_windowed(src: Window<T,3>, workspace: &mut [T], dst: ViewMut<T,3>) -> Result<()>
    .required_workspace(domain: Shape<3>) -> Result<usize>
    .convolve(src: View<T,3>, dst: ViewMut<T,3>) -> Result<()>
    .convolve_with_workspace(src: View<T,3>, workspace: &mut [T], dst: ViewMut<T,3>) -> Result<()>
    .convolve_windowed(src: Window<T,3>, workspace: &mut [T], dst: ViewMut<T,3>) -> Result<()>
convolution::Box::new(radius: [usize;3]) -> Result<Self>  // As Gaussian below except is_identity
Gaussian::new(sigma: [f64;3]) -> Result<Self>
Gaussian::with_options(sigma: [f64;3], radius: Option<[usize;3]>, numerics: GaussianNumerics) -> Result<Self>
    .boundary(boundary: Boundary) -> Self
    .boundaries(boundaries: [Boundary; 3]) -> Self
    .is_identity() -> bool
    .radii() -> [usize;3]
    .required_workspace(domain: Shape<3>) -> Result<usize>
    .convolve_windowed<T: Scalar>(src: Window<T,3>, workspace: &mut [T], dst: ViewMut<T,3>) -> Result<()>
    .convolve<T: Scalar>(src: View<T,3>, dst: ViewMut<T,3>) -> Result<()>
    .convolve_with_workspace<T: Scalar>(src: View<T,3>, workspace: &mut [T], dst: ViewMut<T,3>) -> Result<()>
```

The [volume functions](operations/volume.md) infer the complete domain
from zero-origin views and borrow the source as a singleton window.
Resize and connected components both allow pitched input. Resize accepts pitched output and takes no
scratch. Component labels must be contiguous and match the input shape.
Reject shifted origins with Bounds and incompatible label storage with
Layout. Preserve all inactive storage and return before touching either
mutable buffer on validation errors. The window calls remain available
for multiple owners or explicit global coordinates.

See [scalar storage and rounding](scalar-types.md) for the eight numeric types. The destination's region alone selects the output. Validate domain and complete clipped support before the first write. Reject invalid requests with ImageError variants Rank, Extent, Overflow, Bounds, Layout, Buffer, Axis, Window, Coverage, Kernel, Radius or Workspace. Never pad at a seam. Window construction and prepared windowed calls with caller scratch allocate nothing. The [full-volume convenience methods](operations/volume.md) may reserve the documented workspace. The first three operations use one pass with only rank-bounded index state. No threads, pool management or callbacks. See the [plane interface](#full-xy-plane-windows) for single-plane outputs.

- [Threshold](operations/threshold.md) needs only matching samples. Preserve all six comparisons and canonical bytes.
- [Maximum](operations/maximum.md) uses radius one and half-sample reflection on true axes, zero radius on others. All false gives identity. Use [false,true,true,true] for spatial TZYX and all true for scalar size three. The typed axis mask excludes duplicate and out-of-rank selectors.
- [Convolution](operations/convolution-3d.md) reverses all kernel axes relative to the local center, independent of the view origin. Correlation keeps the stored order. Require positive odd sizes and finite weights, zero exterior, [type-dependent fused accumulation](operations/convolution-3d.md#rust-calls) for convolution and correlation, and fused f64 for `correlate_wide_windowed_into`. Input samples and sums must be finite. Support partial destinations, kernels wider than a cell and all three window layouts. The [prepared separable form](operations/convolution-3d.md#prepared-fixed-and-separable-kernels) accepts full XY output slabs and retains a bounded ring of intermediate planes.
- [Gaussian](operations/gaussian-3d.md) accepts nonnegative finite sigmas with representable coefficients, explicit radii or client defaults. Use `GaussianNumerics::COMPACT_F32` for the StackProcessing convention. Both presets default to zero exterior. Use `.boundary(Boundary::Reflect)` for reflected edges. Adapters resolve unsupported options, including SciPy-specific tiny positive sigma handling, before calling. The reusable plan allocates checked weight vectors once, outside execution. This first subset emits full XY planes or consecutive groups of them. Reject partial XY output. Accept any validated input layout covering the necessary planes. Omit zero-sigma axes. For XY area A, depth d and Z radius r, X-first needs A elements when both X and Y are active plus A × min(d,2r+1) if Z follows any active XY pass. Z-first uses A × max(0, active axis count − 1). Zero or one active axis always takes empty scratch. Compute each required XY intermediate once per X-first call and retain a rolling ring. Preserve per-pass dtype and boundary behavior. Reject short workspace before mutation, including workspace mutation. Each preset specifies support, order, precision and integer conversion. Changing only the boundary preserves all other settings. Compare using the existing shared fixtures.

## Maximum binding subset

Keep these private entry points beside the existing [probes](bindings.md). .NET `MaximumPlaneInto(depth,height,width,z,planes,output)` accepts the same ordered Plane records as convolution and a `Span<ushort>`. Bind `cp_v1_maximum_u16(depth,height,width,z,planes,count,dst,dst_len)` with u64 dimensions and counts, u16 pointers, and the existing C status rules. Require the exact clipped ascending Z neighborhood and element counts. Pin only active rentals for the synchronous call. The operation has no effect on StackProcessing maxOfPair.

Python `maximum_into(src, out)` accepts a plain aligned native C-order ZYX array of a [supported type](scalar-types.md). The footprint is 3×3×3. Preserve a matching disjoint writable output by identity. Invalid arrays raise ValueError before writes. An unavailable backend raises BackendUnavailableError. The host keeps footprint, Dask, kwargs and function/class validation. No new public client signatures. Python executes an entire dense array in one call. For an explicit sequence of owners use the [Python window interface](bindings.md#whole-volumes-and-z-windows). The [C slab entry point](bindings.md#batched-maximum-and-typed-convolution) remains available for native window checks.

## Acceptance

Use [reviewed fixtures](../tests/fixtures/) and independent whole-array oracles. Check error-before-write and guards, physical and internal boundaries, wide and asymmetric support, singleton, uneven slabs, nonzero grid starts, diagonal reads, missing cells, 64-bit origins, inactive time axes, padded rows, source addresses, allocation counts and concurrent disjoint calls. Compare generalized convolution against the existing release plane kernel on matching asymmetric inputs. Keep timing outside normal tests.

## Owner lookup in threshold and radius-one extrema

After coverage validation, threshold intersects the output with each
touched slab on any split axis. Compare contiguous active samples in one call
where possible. Skip pitch gaps, oversized tails and unused owners.
For complete X rows in leading-axis slabs of rank three or four, maximum
and minimum resolve support on that axis once per output slice. In 3D
this is the Z axis. At most three
borrowed owners are needed, even for an arbitrarily long or uneven list.
When the split axis is inactive use only the center. Preserve the existing reduction
order, including repeated last rows in a short group and the X-last pass.
Keep direct dense and singleton access. Other axes, partial rows and
grids must still resolve physical borders in global coordinates.

No pointer survives the call. Require bitwise equivalence on the same
inputs and axes, zero allocation requests, unchanged caller workspace,
and rejection of incomplete support before writes. Measure fixed pixel
addresses with 1 to 32 descriptors separately from independently
allocated planes. Compare against d5d67cd on dense, clipped and fragmented
layouts. Require a reproducible drop in long-list time without a material
dense-path regression before adopting a specialization.

## Reusing owners across operations

Resolve ownership at the coarsest granularity that preserves the requested
mapping. Keep all public interfaces, pass order and workspace queries unchanged.
Never join adjacent allocations. A validated list with uniform thickness
may use its relative coordinate to locate an owner directly. Uneven lists
must still support arbitrary positive thickness and a short final slab.

* `resampling::crop_windowed_into` translates the destination origin by the checked
  offset and copies only the intersected runs. Threshold and identity
  Gaussian may use the same traversal. Preserve unused pitches and tails.
* `resampling::resize_windowed_into` uses global endpoint mapping including singleton
  axes. For whole source rows, validate the extreme required samples on
  each axis before writing. Monotonic coordinates imply coverage in between.
  Borrow at most four source rows at once, one for nearest. Preserve sample
  selection at integral coordinates, the original X, Y, Z Float64
  interpolation sequence and final conversion. Do not fetch a successor
  at an exact coordinate. Rows split along X and general affine mappings
  still require owner-aware sampling.
* `Gaussian::convolve_windowed` and its full-volume counterpart must preserve both boundary
  profiles, skipped passes, block tails and per-pass rounding. Reuse an
  input row across X taps where possible. Any local plane references
  must be bounded independently of radius and image size. Retain the
  general path for wider or fragmented supports.

Check guarded and pitched partial outputs, nonzero origins, singleton
axes, seams, missing coverage, exact selected bits and zero heap requests.
Compare matched single-worker timings for dense, fixed-address slab,
uneven and independently allocated inputs. Keep timing gates outside
routine tests. Require lower long-list times and no material dense
regression before adopting a specialization.

For `resampling::affine_windowed_into`, retain the two-pass validation and the
strict upper exterior for linear interpolation. The Z support can change
along an output row. For complete XY owners, cache at most two owner
references and check membership on each mapped sample. Test a decreasing
Z coordinate across uneven slabs, X seams, and incomplete coverage.

## Shared Rust types

Shared sample policies, ranges, shapes, regions, halos, boundary rules,
views and windows live under [src/types](../crates/chunkprocessing/src/types).
These types remain available at the crate root, including `View`,
`ViewMut`, `Window`, `PlaneWindow`, `BinaryPlaneWindow`, `BinaryView` and `BinaryViewMut`.
Grouping the definitions must preserve borrowing, layout, validation
and scratch requirements. Plans and parameters specific to an algorithm
stay with that algorithm.

## Shared logical shapes in the Rust API

Validate positive extents once with `Shape::new([d, h, w])?`. Pass that value
to dense and strided view constructors, regions, whole windows, and both
plane-window constructors. A grid takes two shapes, the domain and nominal
cell. Origins, strides, offsets and halo sizes remain arrays in their own
units. The last axis varies fastest. Reuse `shape()` from any input view or
plane window when allocating or validating related storage.

Plane windows accept global depth up to the addressable Z index limit.
Validate each XY area and the borrowed Z interval independently of total
volume size. Only operations requiring local storage for the full volume
may require the full product to fit. FFT volume constructors and the Gaussian
integer derivative scratch query take `Shape<3>`. FFT batch depth and 1D
signal length remain scalar. Both strict keypoint selectors take `Shape<2>`
for the common YX plane.

The fixed plane convolution takes a contiguous origin-zero ZYX kernel view.
The in-plane axis convolution and registration slice shift take matching
contiguous origin-zero YX views. Ignore trailing pool capacity. Reject
incompatible shapes, noncontiguous storage and shifted origins before
writes. Keep all existing arithmetic, thresholds, tie rules, physical
boundaries and scratch limits. The private ABI retains its explicit
dimensions, active lengths and alias checks.

## Propagating Rust validation errors

The numerical crate uses one validation error type, `ImageError`. A Rust
function returning `Result<T, ImageError>` can use `?` across view
construction, morphology and convolution. Propagating these errors requires
no boxing, downcasting or heap allocation. Match on variants for recovery.
The error implements `Display` and `std::error::Error` for reporting.

For plane convolution and ball morphology, use the following variants.

| Invalid request | `ImageError` variant |
|---|---|
| Ball radius above 32 pixels | `Radius` |
| Invalid tap count, kernel extents or coefficients | `Kernel` |
| Z pass on an XY-only operation | `Axis` |
| Output plane outside the domain or shifted view where the origin must be zero | `Bounds` |
| Wrong length of a plane buffer | `Buffer` |
| Incompatible shapes, strides, mask encodings or nonzero padding bits | `Layout` |
| Empty plane list | `Window` |
| Valid window missing required input planes | `Coverage` |
| Insufficient scratch | `Workspace` |
| Unrepresentable size or offset | `Overflow` |

Propagate the original validation failure before writing outputs. Keep the
native status codes and Python and .NET exception conventions unchanged.
