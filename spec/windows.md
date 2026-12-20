# Borrowed image windows and operation interfaces

**Contract for the first CPU implementation.** This fixes the function-level subset of the [design](../DESIGN.md#one-operation-on-a-chunk-or-a-list). The Rust crate stays independent of both clients. [StackProcessing 27da9d6](https://github.com/sporring/stackProcessing/tree/27da9d61b87eb19ef5c9a8c1eab36496ef986897) and [qim3d 1.7.0](https://github.com/qim-center/qim3d/tree/6bebbc454d45f562ebd219231e6bccadf95a6c1c) own their public APIs.

```rust
let src = Window::whole(&pixels, [3, 5, 7])?;
let dst = ImageViewMut::new(&mut result, [3, 5, 7])?;
maximum_into(src, [true; 3], dst)?;
```

For a streamed call the kernel signature stays the same.

```rust
let src = Window::slabs(shape, 0, &planes)?;
let dst = ImageViewMut::new(&mut result, [1, height, width])?.at([z, 0, 0])?;
maximum_into(src, [true; 3], dst)?;
```

## Coordinates and storage

Names are exported at the crate root. Window samples require `T: Copy`. Signatures below elide lifetimes and use D for const rank, T for scalar type, and Result<V> for Result<V, ImageError>. Constructors validate before returning. Rank is 1–4 with last axis X, usually ZYX or TZYX. Each extent is positive. Preserve singleton axes. Coordinates are global u64, zero-based and half-open. Empty dense threshold remains available via the original slice API.

```text
Shape<D>::new(extents: [u64; D]) -> Result<Self>
    .extents() -> [u64; D]
    .elements() -> Result<usize>
Region<D>::new(origin: [u64; D], extents: [u64; D]) -> Result<Self>
    .origin() -> [u64; D]
    .end() -> [u64; D]
    .shape() -> Shape<D>
    .intersection(other: Self) -> Option<Self>
    .expand(halo: Halo<D>, domain: Shape<D>) -> Result<Self>
Halo<D>::new(before: [u64; D], after: [u64; D]) -> Self
Boundary::{Zero, Reflect}.map(index: i128, length: u64) -> Option<u64>
```

A shape need not fit memory. Only local dense allocations and element counts require an addressable product. Region creation checks end overflow. Touching regions have no intersection. Expand requires an in-domain region, saturates outward and clips to the physical domain, including near u64::MAX. Zero maps outside to None. Reflect repeats edge samples with period 2n including negative indices. Both return None for length zero. Distinguish the modes even where maxima happen to agree.

```text
ImageView<'a,T,D>::new(data: &'a [T], extents: [u64; D]) -> Result<Self>
ImageView<'a,T,D>::strided(data: &'a [T], extents: [u64; D], strides: [usize; D]) -> Result<Self>
    .at(origin: [u64; D]) -> Result<Self>
    .region() -> Region<D>
ImageViewMut<'a,T,D> has the same constructors with &'a mut [T] and the same methods.
```

A view starts at the slice's first sample. Use subslices for an offset. Only the reachable prefix must fit. Larger tails and row padding are untouched. Strides are **elements** in Rust, in logical axis order. Require unit X stride and positive, non-overlapping outer pitches, each at least the occupied span of the faster axes. Check local indexing and byte reach. Dense constructors derive C order. The adapters check dtype, alignment, byte order, divisibility of byte strides, active byte range, writeability and overlap before forming slices. Negative strides, transposed rows, interleaved components or broadcasting require separate adapter paths. No implicit layout conversion.

## Windows

```text
Window<'a,T,D>::whole(data: &'a [T], extents: [u64; D]) -> Result<Self>
Window<'a,T,D>::dense(domain: Shape<D>, view: ImageView<'a,T,D>) -> Result<Self>
Window<'a,T,D>::slabs(domain: Shape<D>, axis: usize, views: &'a [ImageView<'a,T,D>]) -> Result<Self>
Window<'a,T,D>::grid(domain: Shape<D>, cell: [u64; D], views: &'a [ImageView<'a,T,D>]) -> Result<Self>
    .shape() -> Shape<D>
    .region() -> Region<D>
    .row(point: [u64; D]) -> Option<&'a [T]>
```

Shape is the logical domain, region is available coverage. All views must lie within the domain. Dense permits a subregion. Whole is its zero-origin full-image shorthand. Ordered slabs must exactly abut, with identical intervals on every other axis. Axis must be below D. A singleton slab list takes the dense route. A grid uses regular cells anchored at zero and clipped only at physical edges. Infer the local rectangular table from the first and last cells. Verify count, origins and sizes in X-fastest order. A smaller valid rectangle is allowed if it covers the operation. Empty lists, overlaps, gaps, duplicated cells, invalid cell shapes and reordered slots fail. No global adjacency table.

Row returns the original contiguous samples starting at point through the current view's X end, or None outside coverage. Walk row spans across allocations. Resolve slabs and grid cells outside the inner pixel loop. Owners and the small descriptor table are borrowed synchronously, with safe Rust enforcing destination exclusivity. No global index cache or assembly of a new center-plus-halo image.

## Operation signatures

```text
threshold_window_into<const D, T: Copy + PartialOrd>(src: Window<T,D>, level: T, comparison: Comparison, dst: ImageViewMut<u8,D>) -> Result<()>
maximum_into<const D, T: Scalar>(src: Window<T,D>, axes: [bool; D], dst: ImageViewMut<T,D>) -> Result<()>
minimum_into<const D, T: Scalar>(src: Window<T,D>, axes: [bool; D], dst: ImageViewMut<T,D>) -> Result<()>
correlate_wide_into<T: Scalar, K: Copy + Into<f64>>(src: Window<T,3>, kernel: ImageView<K,3>, dst: ImageViewMut<T,3>) -> Result<()>
geometry::resize_into<T: Scalar>(src: Window<T,3>, shape: Shape<3>, mode: Interpolation, dst: ImageViewMut<T,3>) -> Result<()>
convolve_into(src: Window<f32,3>, kernel: ImageView<f32,3>, dst: ImageViewMut<f32,3>) -> Result<()>
Gaussian::new(sigma: [f64;3], radius: Option<[usize;3]>, mode: GaussianMode) -> Result<Self>
    .is_identity() -> bool
    .radii() -> [usize;3]
    .workspace_len(domain: Shape<3>) -> Result<usize>
    .apply_into<T: Scalar>(src: Window<T,3>, dst: ImageViewMut<T,3>, workspace: &mut [T]) -> Result<()>
    .apply_u16(src: Window<u16,3>, dst: ImageViewMut<u16,3>, workspace: &mut [u16]) -> Result<()>
    .apply_f32(src: Window<f32,3>, dst: ImageViewMut<f32,3>, workspace: &mut [f32]) -> Result<()>
```

See [scalar storage and rounding](scalar-types.md) for the eight numeric types. The destination's region alone selects the output. Validate domain and complete clipped support before the first write. Reject invalid requests with ImageError variants Rank, Extent, Overflow, Bounds, Layout, Buffer, Axis, Window, Coverage, Kernel or Workspace. Never pad at a seam. No heap allocation during window construction or application. The first three operations use one pass with only rank-bounded index state. No threads, pool management or callbacks. Existing slice and plane entry points stay available.

- [Threshold](operations/threshold.md) needs only matching samples. Preserve both explicit comparisons and canonical bytes.
- [Maximum](operations/maximum.md) uses radius one and half-sample reflection on true axes, zero radius on others. All false gives identity. Use [false,true,true,true] for spatial TZYX and all true for scalar size three. The typed axis mask excludes duplicate and out-of-rank selectors.
- [Convolution](operations/convolution-3d.md) uses the supplied kernel's local ZYX order, independent of its view origin. Require positive odd sizes and finite weights, zero exterior, fused f32 accumulation for convolve_into and fused f64 for correlate_wide_into. Input samples and sums must be finite. Support partial destinations, kernels wider than a cell and all three window layouts. The existing specialized plane loop remains the benchmark control.
- [Gaussian](operations/gaussian-3d.md) accepts nonnegative finite sigmas with representable coefficients, explicit radii or client defaults. GaussianMode::XyzZero selects the StackProcessing convention. GaussianMode::ZyxReflect selects half-sample reflection with fused accumulation at every radius. Adapters resolve unsupported options, including SciPy-specific tiny positive sigma handling, before calling. The reusable plan allocates checked weight vectors once, outside execution. This first subset emits full XY planes or consecutive groups of them. Reject partial XY output. Accept any validated input layout covering the necessary planes. Omit zero-sigma axes. For XY area A, depth d and Z radius r, X-first needs A elements when both X and Y are active plus A × min(d,2r+1) if Z follows any active XY pass. Z-first uses A × max(0, active axis count − 1). Zero or one active axis always takes empty scratch. Compute each required XY intermediate once per X-first call and retain a rolling ring. Preserve per-pass dtype and boundary behavior. Reject short workspace before mutation, including workspace mutation. Use f32 and nearest-even saturation for StackProcessing, f64 and integer truncation toward zero for the reflected profile. Compare using the existing shared fixtures.

## Maximum binding subset

Keep these private entry points beside the existing [probes](bindings.md). .NET `MaximumPlaneInto(depth,height,width,z,planes,output)` accepts the same ordered Plane records as convolution and a `Span<ushort>`. Bind `cp_v1_maximum_u16(depth,height,width,z,planes,count,dst,dst_len)` with u64 dimensions and counts, u16 pointers, and the existing C status rules. Require the exact clipped ascending Z neighborhood and element counts. Pin only active rentals for the synchronous call. The operation has no effect on StackProcessing maxOfPair.

Python `maximum(lib, volume, size, *, output=None)` targets a plain aligned native C-order 3D UInt16 array and integer size 3. Preserve a matching disjoint writable output by identity. Reject overlapping destinations before any writes. Unsupported inputs, sizes or unavailable dispatch return NotImplemented for original-client fallback. The host keeps footprint, Dask, kwargs and function/class validation. No new public client signatures. Python executes an entire dense array in one call. The [C slab entry point](bindings.md#batched-maximum-and-typed-convolution) remains available for native window checks.

## Acceptance

Use [reviewed fixtures](../tests/fixtures/) and independent whole-array oracles. Check error-before-write and guards, physical and internal boundaries, wide and asymmetric support, singleton, uneven slabs, nonzero grid starts, diagonal reads, missing cells, 64-bit origins, inactive time axes, padded rows, source addresses, allocation counts and concurrent disjoint calls. Compare generalized convolution against the existing release plane kernel on matching asymmetric inputs. Keep timing outside normal tests.
