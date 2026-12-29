# Rust API reference

ChunkProcessing operates on borrowed image data. Use `View` for a complete
input image and `ViewMut` for its destination. When a neighborhood spans
independent allocations, use `Window`, `PlaneWindow` or `BinaryPlaneWindow`
and provide the required neighboring samples. The destination identifies
the region to write.
The caller controls buffer lifetimes and schedules each synchronous call.

This reference describes the v0.2.0 development crate with the `fft` feature
enabled. Each module starts with whole-image operations and shared types.
Follow **Streaming** for windows, planes, slabs and incremental operations.
Each type links to its streaming methods in the same module.

Check how much input each operation needs. For example,
`connected_components_windowed_into` requires the entire image, even when
its planes are stored separately. Use `label_plane_into` to scan one
plane at a time with six-connectivity.

Paths start at `chunkprocessing::`, and common operations also have shorter
crate-root imports. The [API guide](../API.md) introduces the design with
worked examples. The [operation specifications](../../spec/README.md) give
further numerical details.

Numerical operations share `ImageError`. In a function returning
`Result<(), chunkprocessing::ImageError>`, use `?` to propagate failures
from views, morphology, convolution and other numerical calls. The
[API guide](../API.md#rust-modules) shows how to combine them.

To browse searchable rustdoc, including trait implementations and source links,
run `cargo doc --locked --no-deps -p chunkprocessing --features fft` and open
`target/doc/chunkprocessing/index.html`.

## Contents

- [color](#color)
- [convolution](#convolution) · [Streaming](#convolution-for-streaming)
- [derivatives](#derivatives) · [Streaming](#derivatives-for-streaming)
- [fft](#fft) · [Streaming](#fft-for-streaming)
- [intensity](#intensity)
- [keypoints](#keypoints) · [Streaming](#keypoints-for-streaming)
- [linear_algebra](#linear_algebra)
- [median](#median) · [Streaming](#median-for-streaming)
- [morphology](#morphology) · [Streaming](#morphology-for-streaming)
- [noise](#noise)
- [reductions](#reductions) · [Streaming](#reductions-for-streaming)
- [registration](#registration)
- [resampling](#resampling) · [Streaming](#resampling-for-streaming)
- [types](#types) · [Streaming](#types-for-streaming)

## color

- [join_rgb_into](#colorjoin_rgb_into) · [map_rgb_into](#colormap_rgb_into) · [rgb_scale_into](#colorrgb_scale_into) · [split_rgb_into](#colorsplit_rgb_into)

### `color::join_rgb_into`

```rust
pub fn join_rgb_into(
    [r, g, b]: [&[u8]; 3],
    dst: &mut [u8],
) -> Result<(), ImageError>
```

Combine separate red, green and blue channels into one RGB image.

Each output pixel stores its red, green and blue values in that order.

**Arguments**

- `[r, g, b]` — Separate red, green and blue channels of equal length.
- `dst` — Space for three interleaved bytes per input pixel.

### `color::map_rgb_into`

```rust
pub fn map_rgb_into(
    src: &[u8],
    [red, green, blue]: [&[u8; 256]; 3],
    dst: &mut [u8],
) -> Result<(), ImageError>
```

Adjust the colors of an RGB image by mapping each channel through a lookup table.

Each pixel’s red value selects an entry in the red table. The green and blue values select entries in their own tables in the same way. Pass `[&curve; 3]` to apply one curve to all three channels without copying it.

**Arguments**

- `src` — Interleaved RGB bytes, three per pixel.
- `[red, green, blue]` — Three borrowed tables, each with one entry per byte value.
- `dst` — Interleaved RGB bytes in the same order and length as `src`.

**Errors**

Returns `ImageError::Buffer` before writing if the lengths differ or either buffer contains an incomplete pixel.

**Examples**

```rust
use chunkprocessing::color::map_rgb_into;

let invert = std::array::from_fn(|i| 255 - i as u8);
let keep = std::array::from_fn(|i| i as u8);
let src = [10, 20, 30];
let mut dst = [0; 3];
map_rgb_into(&src, [&invert, &keep, &keep], &mut dst)?;
assert_eq!(dst, [245, 20, 30]);
map_rgb_into(&src, [&invert; 3], &mut dst)?;
assert_eq!(dst, [245, 235, 225]);
```

### `color::rgb_scale_into`

```rust
pub fn rgb_scale_into(
    src: &[u8],
    [low, high]: [f64; 2],
    [r, g, b]: [&mut [f32]; 3],
) -> Result<(), ImageError>
```

Split RGB bytes into floating channels scaled to the requested interval.

**Arguments**

- `src` — Interleaved RGB bytes, three per pixel.
- `[low, high]` — Increasing endpoints for byte values 0 and 255. Both must fit finite Float32.
- `[r, g, b]` — Separate red, green and blue channels of equal length.

### `color::split_rgb_into`

```rust
pub fn split_rgb_into(
    src: &[u8],
    [r, g, b]: [&mut [u8]; 3],
) -> Result<(), ImageError>
```

Split interleaved RGB bytes into three independent channel slices.

**Arguments**

- `src` — Interleaved RGB bytes, three per pixel.
- `[r, g, b]` — Separate red, green and blue channels of equal length.

## convolution

**Whole images and shared types** · [Streaming](#convolution-for-streaming)

- [Axis](#convolutionaxis) · [box_filter](#convolutionbox_filter) · [ConvolutionSample](#convolutionconvolutionsample) · [convolve_axis_into](#convolutionconvolve_axis_into)
- [convolve_into](#convolutionconvolve_into) · [correlate_into](#convolutioncorrelate_into) · [correlate_wide_into](#convolutioncorrelate_wide_into) · [Gaussian](#convolutiongaussian)
- [gaussian_into](#convolutiongaussian_into) · [gaussian_lines_into](#convolutiongaussian_lines_into) · [gaussian_propagate_into](#convolutiongaussian_propagate_into) · [gaussian_with_boundary_into](#convolutiongaussian_with_boundary_into)
- [GaussianOptions](#convolutiongaussianoptions) · [GaussianSupport](#convolutiongaussiansupport) · [Kernel](#convolutionkernel) · [PassOrder](#convolutionpassorder)
- [Precision](#convolutionprecision) · [Rounding](#convolutionrounding)

### `convolution::Axis`

```rust
pub enum Axis {
    X,
    Y,
    Z,
}
```

Spatial coordinate for a one-dimensional pass.

- `X` — Contiguous column coordinate.
- `Y` — Row coordinate.
- `Z` — Plane coordinate.

### `convolution::box_filter`

```rust
pub fn box_filter(radius: [usize; 3]) -> Result<Gaussian, ImageError>
```

Prepare a box filter that averages nearby samples with equal weights using the same rolling storage as Gaussian smoothing.

**Arguments**

- `radius` — Nonnegative half width in samples.

### `convolution::ConvolutionSample`

```rust
pub trait ConvolutionSample: Scalar + ConvolutionDispatch<Self::Weight> {
    type Weight: Copy + Into<f64>;
}
```

The pixel type sets the precision of the kernel weights and the running sum.

For example, a `u16` image can use fractional weights such as `[0.25f32, 0.5, 0.25]` while both input and output remain `u16`. Rust infers the coefficient type from the image at compile time.

Convolution accumulates in `f64` for `i32`, `u32` and `f64` pixels and in `f32` for the other supported pixel types.

#### `ConvolutionSample::Weight`

```rust
type Weight: Copy + Into<f64>
```

The type of each kernel coefficient is `f64` for `f64` pixels and `f32` for all other supported pixel types.

### `convolution::convolve_axis_into`

```rust
pub fn convolve_axis_into<T: ConvolutionSample>(
    src: View<'_, T, 3>,
    axis: Axis,
    taps: &[T::Weight],
    dst: ViewMut<'_, T, 3>,
) -> Result<(), ImageError>
```

Convolve along one axis with zero exterior.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `axis` — Spatial direction of the one-dimensional pass.
- `taps` — Odd-length kernel centered at the middle entry and reversed along the axis.
- `dst` — Writable view of the target shape, with one result per output position.

### `convolution::convolve_into`

```rust
pub fn convolve_into<T: ConvolutionSample>(
    src: View<'_, T, 3>,
    kernel: View<'_, T::Weight, 3>,
    dst: ViewMut<'_, T, 3>,
) -> Result<(), ImageError>
```

Convolve an image with a centered 3D kernel and zero exterior.

A coefficient at offset `d` multiplies the sample at `p - d`. Use `correlate_into` for `p + d` with the same `ConvolutionSample` precision.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `kernel` — Odd ZYX kernel. Convolution reverses the weights on all three axes.
- `dst` — Writable view of the target shape, with one result per output position.

### `convolution::correlate_into`

```rust
pub fn correlate_into<T: ConvolutionSample>(
    src: View<'_, T, 3>,
    kernel: View<'_, T::Weight, 3>,
    dst: ViewMut<'_, T, 3>,
) -> Result<(), ImageError>
```

Cross-correlate a complete image with a centered 3D kernel and zero exterior.

Each weight at offset `d` multiplies the sample at `p + d`. The summation precision and output conversion match `convolve_into`.

**Arguments**

- `src` — Complete input image in ZYX order.
- `kernel` — Odd finite ZYX weights in sampling order.
- `dst` — Output image with the same shape and pixel type as `src`.

### `convolution::correlate_wide_into`

```rust
pub fn correlate_wide_into<T: Scalar, K: Copy + Into<f64>>(
    src: View<'_, T, 3>,
    kernel: View<'_, K, 3>,
    dst: ViewMut<'_, T, 3>,
) -> Result<(), ImageError>
```

Cross-correlate with Float64 accumulation for all scalar types.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `kernel` — Odd ZYX coefficient view. The center aligns with the output voxel, without reversing taps.
- `dst` — Writable view of the target shape, with one result per output position.

### `convolution::Gaussian`

```rust
pub struct Gaussian { /* private fields */ }
```

Separable smoothing with reusable normalized taps, indexed in ZYX order.

Start with `Self::new` and `Self::apply` for a complete image. `Self::apply_windowed` uses the same taps across independently owned planes. Use `Self::boundary` to change only the exterior, or `Self::with_options` to select support, pass order, precision and integer conversion separately.

**Streaming methods** · [`Gaussian::apply_windowed`](#gaussianapply_windowed)

#### `Gaussian::new`

```rust
pub fn new(sigma: [f64; 3]) -> Result<Self, ImageError>
```

Prepare separable ZYX smoothing with reflected edges, four-sigma support, Float64 accumulation and truncating integer stores.

**Arguments**

- `sigma` — ZYX standard deviations in samples. Zero skips the corresponding pass.

#### `Gaussian::with_options`

```rust
pub fn with_options(
    sigma: [f64; 3],
    radius: Option<[usize; 3]>,
    options: GaussianOptions,
) -> Result<Self, ImageError>
```

Prepare Gaussian smoothing with explicit kernel, boundary and arithmetic settings. Sigma (in samples) and optional radii are in ZYX order, independent of pass order. An explicit radius overrides the support formula. Zero sigma skips that axis. Integer conversion occurs after each active pass.

Change only the integer rounding rule for a reflected three-tap filter.

**Arguments**

- `sigma` — ZYX standard deviations in samples. Zero skips the corresponding pass.
- `radius` — Optional ZYX half widths, overriding the automatic support rule.
- `options` — Boundary rule, pass order, support and arithmetic settings.

```rust
use chunkprocessing::{Shape, Gaussian, GaussianOptions, Rounding, View, ViewMut};
let shape = Shape::new([1, 1, 3])?;
let src = View::new(&[0u16, 2, 0], shape)?;
let options = GaussianOptions { rounding: Rounding::NearestEven, ..Default::default() };
let g = Gaussian::with_options([0., 0., 1.], Some([0, 0, 1]), options)?;
let mut out = [0; 3];
g.apply(src, ViewMut::new(&mut out, shape)?)?;
assert_eq!(out, [1, 1, 1]);
```

#### `Gaussian::boundary`

```rust
pub fn boundary(self, boundary: Boundary) -> Self
```

Choose how the Gaussian filter samples beyond the physical image boundary. The coefficients and workspace requirements stay the same.

**Arguments**

- `boundary` — Extension rule at a physical image edge. Interior chunk seams require real input samples.

#### `Gaussian::is_identity`

```rust
pub fn is_identity(&self) -> bool
```

Return whether the filter skips all three axes. If so, the caller can reuse the input directly.

#### `Gaussian::radii`

```rust
pub fn radii(&self) -> [usize; 3]
```

Return the number of neighboring samples needed on each side along Z, Y and X. Active one-tap axes also have radius zero.

#### `Gaussian::required_workspace`

```rust
pub fn required_workspace(&self, domain: Shape<3>) -> Result<usize, ImageError>
```

Return the number of input-typed scratch elements needed to smooth the image. Pass the full logical shape, including for windowed output. Zero or one active axis requires no scratch. ZYX needs at most two XY planes. XYZ needs one if both X and Y are active, plus a ring of up to the Z tap count (capped by depth) when Z follows X or Y.

**Arguments**

- `domain` — Full physical image shape, including parts outside the borrowed region.

#### `Gaussian::apply`

```rust
pub fn apply<T: Scalar>(
    &self,
    src: View<'_, T, 3>,
    dst: ViewMut<'_, T, 3>,
) -> Result<(), ImageError>
```

Smooth a complete image, reusing the prepared coefficients.

This temporarily allocates `Self::required_workspace` sample elements. Identity and single-axis passes allocate nothing. Use `Self::apply_with_workspace` to provide reusable storage.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `dst` — Writable view of the target shape, with one result per output position.

```rust
use chunkprocessing::{Shape, Gaussian, View, ViewMut};
let shape = Shape::new([2, 2, 2])?;
let src = View::new(&[1f32; 8], shape)?;
let g = Gaussian::new([1.; 3])?;
let mut out = [0.; 8];
g.apply(src, ViewMut::new(&mut out, shape)?)?;
assert_eq!(out, [1.; 8]);
```

#### `Gaussian::apply_with_workspace`

```rust
pub fn apply_with_workspace<T: Scalar>(
    &self,
    src: View<'_, T, 3>,
    work: &mut [T],
    dst: ViewMut<'_, T, 3>,
) -> Result<(), ImageError>
```

Smooth a complete image without allocating temporary storage.

**Arguments**

- `src` — Complete input image in ZYX order.
- `work` — At least `Self::required_workspace` elements of the sample type.
- `dst` — Writable image with the same shape as `src`.

### `convolution::gaussian_into`

```rust
pub fn gaussian_into<T: Scalar>(
    src: View<'_, T, 3>,
    sigma: [f64; 3],
    radius: Option<[usize; 3]>,
    options: GaussianOptions,
    dst: ViewMut<'_, T, 3>,
) -> Result<(), ImageError>
```

Smooth a complete image with a Gaussian filter, allocating coefficients and scratch for this call. See `Gaussian::apply` for reuse.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `sigma` — ZYX standard deviations in samples. Zero skips the corresponding pass.
- `radius` — Optional ZYX half widths, overriding the automatic support rule.
- `options` — Boundary rule, pass order, support and arithmetic settings.
- `dst` — Writable view of the target shape, with one result per output position.

### `convolution::gaussian_lines_into`

```rust
pub fn gaussian_lines_into<T: Scalar, U: Scalar>(
    src: View<'_, T, 3>,
    plan: &Gaussian,
    passes: [(usize, Boundary); 3],
    cval: f64,
    work: &mut [U],
    dst: ViewMut<'_, U, 3>,
) -> Result<(), ImageError>
```

Smooth an image with a Gaussian filter, choosing the pass order and boundary rule for each axis. Borrow the original input on the first pass. Preserve one input line before replacing it on later passes.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `plan` — Gaussian coefficients and active axes for this shape.
- `passes` — Axis and boundary pairs in execution order.
- `cval` — Exterior sample used by constant extension.
- `work` — Reusable line storage. Reserve at least the longest input axis in elements.
- `dst` — Writable view of the target shape, with one result per output position.

### `convolution::gaussian_propagate_into`

```rust
pub fn gaussian_propagate_into<T: OperatorSample>(
    src: View<'_, T, 3>,
    p: &GaussianDerivative,
    work: &mut [T],
    dst: ViewMut<'_, T, 3>,
) -> Result<(), ImageError>
```

Smooth with Gaussian weights and propagate NaNs only from samples with positive weight, without scanning the entire input first. Supply one typed line long enough for every pass after the first. For active axes in ZYX order, one YX plane per intermediate pass enables block processing with the same numerical rules.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `p` — Use `derivatives::GaussianDerivative` to specify scales, radii, pass order and boundaries. Set all derivative orders to zero for smoothing.
- `work` — One typed line long enough for every pass after the first. Extra plane storage may enable blocking.
- `dst` — Writable view of the target shape, with one result per output position.

### `convolution::gaussian_with_boundary_into`

```rust
pub fn gaussian_with_boundary_into<T: Scalar>(
    src: View<'_, T, 3>,
    plan: &Gaussian,
    boundary: Boundary,
    cval: f64,
    work: &mut [T],
    dst: ViewMut<'_, T, 3>,
) -> Result<(), ImageError>
```

Smooth a dense image with a Gaussian filter and an explicit boundary rule. This call uses ZYX passes, Float64 accumulation and truncating stores. Use `Gaussian::apply` for the plan’s own boundary and any arithmetic settings.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `plan` — Gaussian coefficients and active axes for this shape.
- `boundary` — Boundary convention for samples outside the image.
- `cval` — Exterior sample used by constant extension.
- `work` — At least `plan.required_workspace(src.shape())?` elements of the sample type.
- `dst` — Writable view of the target shape, with one result per output position.

### `convolution::GaussianOptions`

```rust
pub struct GaussianOptions {
    pub order: PassOrder,
    pub boundary: Boundary,
    pub precision: Precision,
    pub rounding: Rounding,
    pub support: GaussianSupport,
}
```

Independent choices for `super::Gaussian::with_options`.

- `order` — Pass scheduling, independent of coefficient storage.
- `boundary` — Physical exterior at each pass.
- `precision` — Precision for coefficients and sums.
- `rounding` — Integer conversion at the end of each pass.
- `support` — Support when explicit radii are absent.

#### `GaussianOptions::XYZ_ZERO`

```rust
pub const XYZ_ZERO: Self
```

Compact Float32 smoothing with nearest-even stores, as used for structure tensors.

#### `GaussianOptions::ZYX_REFLECT`

```rust
pub const ZYX_REFLECT: Self
```

Four-sigma Float64 smoothing with truncating stores for the whole-array adapters.

### `convolution::GaussianSupport`

```rust
pub enum GaussianSupport {
    Compact,
    FourSigma,
}
```

Automatic Gaussian support when the caller omits explicit radii.

- `Compact` — Round ceil(2σ + 1) up to an odd length.
- `FourSigma` — Radius floor(4σ + 0.5).

### `convolution::Kernel`

```rust
pub struct Kernel<'a, W>(/* private fields */);
```

A convolution kernel that borrows either a 3D array of weights or three one-dimensional kernels.

Use `Kernel::convolve` for a complete image and `Kernel::convolve_windowed` for a borrowed window. Both reverse each kernel axis and treat samples outside the image as zero, as in `crate::convolve_into`.

**Streaming methods** · [`Kernel::convolve_windowed`](#kernelconvolve_windowed)

#### `Kernel::new`

```rust
pub fn new(kernel: View<'a, W, 3>) -> Result<Self, ImageError>
```

Prepare a 3D convolution by borrowing a ZYX kernel with odd side lengths and finite weights. Accumulate all taps before storing.

**Arguments**

- `kernel` — Borrowed finite coefficients with positive odd ZYX extents. X varies fastest.

#### `Kernel::separable`

```rust
pub fn separable(kernels: [&'a [W]; 3]) -> Result<Self, ImageError>
```

Build a separable 3D kernel by borrowing one 1D kernel per axis.

Each pass stores in the sample type with saturating nearest-even integer conversion. This can differ from applying the outer product in one pass.

**Arguments**

- `kernels` — Coefficient slices in execution order X, Y, Z. Each slice must contain an odd number of finite weights. Their lengths may differ.

```rust
use chunkprocessing::{Kernel, Shape, View, ViewMut};
let shape = Shape::new([1, 1, 3])?;
let src = View::new(&[1u16, 3, 5], shape)?;
let kx = [0.5f32];
let ky = [2.];
let kz = [1.];
let kernel = Kernel::separable([&kx, &ky, &kz])?;
let mut dst = [0; 3];
kernel.convolve(src, ViewMut::new(&mut dst, shape)?)?;
assert_eq!(dst, [0, 4, 4]);
```

#### `Kernel::required_workspace`

```rust
pub fn required_workspace(&self, shape: Shape<3>) -> Result<usize, ImageError>
```

Return the number of sample elements needed as scratch for this kernel. Fixed kernels need none. Separable kernels need one XY plane and min(depth, Z tap count) rolling planes.

**Arguments**

- `shape` — Logical image dimensions in array order, fastest axis last.

#### `Kernel::convolve`

```rust
pub fn convolve<T: ConvolutionSample<Weight = W>>(
    &self,
    src: View<'_, T, 3>,
    dst: ViewMut<'_, T, 3>,
) -> Result<(), ImageError>
```

Convolve a complete image into the caller’s destination.

Fixed kernels allocate nothing. Separable kernels temporarily allocate `Self::required_workspace` sample elements. To reuse storage across calls, use `Self::convolve_with_workspace`.

**Arguments**

- `src` — Complete input image in ZYX order.
- `dst` — Writable image with the same shape as `src`.

#### `Kernel::convolve_with_workspace`

```rust
pub fn convolve_with_workspace<T: ConvolutionSample<Weight = W>>(
    &self,
    src: View<'_, T, 3>,
    work: &mut [T],
    dst: ViewMut<'_, T, 3>,
) -> Result<(), ImageError>
```

Convolve a complete image without allocating temporary storage.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `work` — Exclusive element storage sized by required_workspace for this operation and shape. Reuse after the call returns.
- `dst` — Writable view of the target shape, with one result per output position.

### `convolution::PassOrder`

```rust
pub enum PassOrder {
    Xyz,
    Zyx,
}
```

Order of the active one-dimensional passes. Parameters remain ZYX.

- `Xyz` — Contiguous axis first. Retain filtered XY planes for Z.
- `Zyx` — Depth first. Retain at most two intermediate planes.

### `convolution::Precision`

```rust
pub enum Precision {
    F32,
    F64,
}
```

Coefficient normalization and accumulation precision.

- `F32` — Float32 coefficients and one fused operation per tap.
- `F64` — Float64 coefficients and one fused operation per symmetric pair.

### `convolution::Rounding`

```rust
pub enum Rounding {
    NearestEven,
    Truncate,
}
```

Conversion to the integer image type after each pass.

- `NearestEven` — Round to nearest, breaking ties toward even.
- `Truncate` — Discard the fractional part toward zero.

### Convolution for streaming

- [convolve_axis_plane_into](#convolutionconvolve_axis_plane_into) · [convolve_axis_windowed_into](#convolutionconvolve_axis_windowed_into) · [convolve_plane_into](#convolutionconvolve_plane_into) · [convolve_windowed_into](#convolutionconvolve_windowed_into)
- [convolve_xy_plane_into](#convolutionconvolve_xy_plane_into) · [correlate_wide_windowed_into](#convolutioncorrelate_wide_windowed_into) · [correlate_windowed_into](#convolutioncorrelate_windowed_into) · [Gaussian::apply_windowed](#gaussianapply_windowed)
- [gaussian_windowed_into](#convolutiongaussian_windowed_into) · [GaussianPass](#convolutiongaussianpass) · [Kernel::convolve_windowed](#kernelconvolve_windowed) · [required_z_planes](#convolutionrequired_z_planes)

#### `convolution::convolve_axis_plane_into`

```rust
pub fn convolve_axis_plane_into<T: ConvolutionSample>(
    src: PlaneWindow<'_, T, impl AsRef<[T]>>,
    z: usize,
    axis: Axis,
    taps: &[T::Weight],
    dst: &mut [T],
) -> Result<(), ImageError>
```

Convolve along the selected axis to produce one full XY plane from a window covering the range returned by `required_z_planes`. Uses finite taps and assumes finite floating samples with representable partials.

**Arguments**

- `src` — Borrowed planes covering the clipped support at z.
- `z` — Global zero-based index of the output plane.
- `axis` — Spatial direction of the one-dimensional pass.
- `taps` — Odd-length kernel reversed about its middle entry for convolution.
- `dst` — Exclusive output for one full XY plane.

#### `convolution::convolve_axis_windowed_into`

```rust
pub fn convolve_axis_windowed_into<T: ConvolutionSample>(
    src: Window<'_, T, 3>,
    axis: Axis,
    taps: &[T::Weight],
    dst: ViewMut<'_, T, 3>,
) -> Result<(), ImageError>
```

Convolve along one axis with zero exterior.

**Arguments**

- `src` — Logical source with all interior neighbors required for the destination region.
- `axis` — Spatial direction of the one-dimensional pass.
- `taps` — Odd-length kernel centered at the middle entry and reversed along the axis.
- `dst` — Output view defining the requested global region.

#### `convolution::convolve_plane_into`

```rust
pub fn convolve_plane_into<T: ConvolutionSample>(
    src: PlaneWindow<'_, T, impl AsRef<[T]>>,
    z: usize,
    kernel: View<'_, T::Weight, 3>,
    dst: &mut [T],
) -> Result<(), ImageError>
```

Convolve one XY plane with the supplied 3D kernel.

Shapes and flattened weights use ZYX order. Supply full, X-contiguous planes in ascending Z, covering at least z ± half the kernel depth clipped to the volume. The caller supplies finite input and non-overflowing sums. Validation precedes all writes. No allocation or halo assembly is needed.

**Arguments**

- `src` — Borrowed planes covering the clipped support at z.
- `z` — Global zero-based index of the output plane.
- `kernel` — Contiguous coefficients at the origin with odd ZYX extents. X varies fastest. Only the active view contributes weights.
- `dst` — Exclusive output for one full XY plane.

#### `convolution::convolve_windowed_into`

```rust
pub fn convolve_windowed_into<T: ConvolutionSample>(
    src: Window<'_, T, 3>,
    kernel: View<'_, T::Weight, 3>,
    dst: ViewMut<'_, T, 3>,
) -> Result<(), ImageError>
```

Convolve the destination region with a centered 3D kernel. Omit exterior taps. The destination selects the output region. See `ConvolutionSample` for precision and `correlate_wide_windowed_into` for explicit Float64 accumulation. Supply finite samples and weights with representable floating results.

**Arguments**

- `src` — Logical source with all interior neighbors required for the destination region.
- `kernel` — Odd ZYX kernel. Convolution reverses the weights on all three axes.
- `dst` — Output view defining the requested global region.

```rust
use chunkprocessing::{Shape, convolve_windowed_into, View, ViewMut, Window};
let shape = Shape::new([1, 1, 3])?;
let src = Window::whole(&[10u16,20,30], shape)?;
let kernel = View::new(&[1f32,2.,3.], shape)?;
let mut dst = [0u16;3];
convolve_windowed_into(src, kernel, ViewMut::new(&mut dst, shape)?)?;
assert_eq!(dst, [40,100,120]);
```

#### `convolution::convolve_xy_plane_into`

```rust
pub fn convolve_xy_plane_into(
    src: View<'_, f32, 2>,
    axis: Axis,
    taps: &[f32],
    boundary: Boundary,
    dst: ViewMut<'_, f32, 2>,
) -> Result<(), ImageError>
```

Convolve a single Float32 plane along X or Y without reading adjacent Z planes. The source covers the complete physical XY plane.

**Arguments**

- `src` — Contiguous YX input plane at the origin.
- `axis` — Spatial direction of the one-dimensional pass.
- `taps` — Odd-length kernel reversed about its middle entry for convolution.
- `boundary` — `Boundary::Zero` or `Boundary::Nearest` (repeat the edge sample). Other modes return `ImageError::Kernel` before writing.
- `dst` — Contiguous output at the origin with the same shape as `src`.

#### `convolution::correlate_wide_windowed_into`

```rust
pub fn correlate_wide_windowed_into<T: Scalar, K: Copy + Into<f64>>(
    src: Window<'_, T, 3>,
    kernel: View<'_, K, 3>,
    dst: ViewMut<'_, T, 3>,
) -> Result<(), ImageError>
```

Cross-correlate the requested region in ZYX order using fused binary64 accumulation and a single rounded store. A fixed row block keeps partial sums independent of image and kernel size.

**Arguments**

- `src` — Logical source with all interior neighbors required for the destination region.
- `kernel` — Odd ZYX coefficient view. The center aligns with the output voxel, without reversing taps.
- `dst` — Output view defining the requested global region.

#### `convolution::correlate_windowed_into`

```rust
pub fn correlate_windowed_into<T: ConvolutionSample>(
    src: Window<'_, T, 3>,
    kernel: View<'_, T::Weight, 3>,
    dst: ViewMut<'_, T, 3>,
) -> Result<(), ImageError>
```

Cross-correlate a destination region using the same arithmetic as `correlate_into`.

**Arguments**

- `src` — Input window covering the destination and all in-domain neighbors.
- `kernel` — Odd finite ZYX weights in sampling order.
- `dst` — Output view identifying the global region to write.

#### `Gaussian::apply_windowed`

```rust
pub fn apply_windowed<T: Pixel>(
    &self,
    src: Window<'_, T, 3>,
    work: &mut [T],
    dst: ViewMut<'_, T, 3>,
) -> Result<(), ImageError>
```

Smooth a borrowed window into a full-XY region with caller scratch. Only physical image edges use the selected boundary rule. To stream periodic Z, supply both halos in local order and request only the center. The caller retains or retrieves opposite-end planes.

**Arguments**

- `src` — Logical source with all interior neighbors required for the destination region.
- `work` — Exclusive element storage sized by required_workspace for this operation and shape. Reuse after the call returns.
- `dst` — Output view defining the requested global region.

#### `convolution::gaussian_windowed_into`

```rust
pub fn gaussian_windowed_into<T: Pixel>(
    src: Window<'_, T, 3>,
    sigma: [f64; 3],
    radius: Option<[usize; 3]>,
    options: GaussianOptions,
    dst: ViewMut<'_, T, 3>,
) -> Result<(), ImageError>
```

Apply Gaussian smoothing to the requested XY planes, allocating coefficients and scratch for this call. For repeated calls use `Gaussian::new`, `Gaussian::required_workspace` and `Gaussian::apply_windowed` to reuse both.

**Arguments**

- `src` — Logical source with all interior neighbors required for the destination region.
- `sigma` — ZYX standard deviations in samples. Zero skips the corresponding pass.
- `radius` — Optional ZYX half widths, overriding the automatic support rule.
- `options` — Boundary rule, pass order, support and arithmetic settings.
- `dst` — Output view defining the requested global region.

#### `convolution::GaussianPass`

```rust
pub struct GaussianPass { /* private fields */ }
```

Allocation-free StackProcessing pass description. The optional size is the public odd window length, unlike the radii accepted by Gaussian.

##### `GaussianPass::new`

```rust
pub fn new(sigma: f64, window_size: Option<u32>) -> Result<Self, ImageError>
```

Plan a nonnegative scale and an optional odd width. Zero scale skips the pass.

**Arguments**

- `sigma` — Smoothing standard deviation in samples. Zero skips smoothing.
- `window_size` — Optional odd support width including the center.

##### `GaussianPass::is_identity`

```rust
pub fn is_identity(self) -> bool
```

Return whether this axis needs no smoothing pass.

##### `GaussianPass::radius`

```rust
pub fn radius(self) -> usize
```

Return the number of input samples needed on either side of each output sample.

##### `GaussianPass::tap_count`

```rust
pub fn tap_count(self) -> usize
```

Return the length of the coefficient buffer for `Self::write_taps`.

##### `GaussianPass::write_taps`

```rust
pub fn write_taps(self, dst: &mut [f32]) -> Result<(), ImageError>
```

Write the Gaussian coefficients for this axis into an exactly sized buffer without allocating a temporary.

**Arguments**

- `dst` — Exactly tap_count() float elements. An identity pass uses an empty slice.

#### `Kernel::convolve_windowed`

```rust
pub fn convolve_windowed<T: ConvolutionSample<Weight = W>>(
    &self,
    src: Window<'_, T, 3>,
    work: &mut [T],
    dst: ViewMut<'_, T, 3>,
) -> Result<(), ImageError>
```

Convolve the destination region using a borrowed input window. Separable kernels require full XY output slabs and the clipped Z halo. Fixed kernels accept arbitrary covered regions.

**Arguments**

- `src` — Logical source with all interior neighbors required for the destination region.
- `work` — Exclusive element storage sized by required_workspace for this operation and shape. Reuse after the call returns.
- `dst` — Output view defining the requested global region.

#### `convolution::required_z_planes`

```rust
pub fn required_z_planes(
    depth: usize,
    z: usize,
    axis: Axis,
    tap_count: usize,
) -> Result<Range<usize>, ImageError>
```

Return the input planes needed to compute one output plane with `convolve_axis_plane_into`.

The range uses global Z indices and excludes its upper endpoint. X and Y passes need only plane `z`. A Z pass also needs up to `tap_count / 2` planes on either side, clipped at the ends of the volume.

**Arguments**

- `depth` — Total plane count in the logical volume.
- `z` — Global zero-based index of the output plane.
- `axis` — Spatial direction of the one-dimensional pass.
- `tap_count` — Positive odd number of coefficients.

**Errors**

Returns `ImageError::Bounds` if `z >= depth` and `ImageError::Kernel` if the tap count is even or too large for a Float32 slice on this target.

**Examples**

```rust
use chunkprocessing::convolution::{required_z_planes, Axis};

assert_eq!(required_z_planes(20, 10, Axis::X, 5)?, 10..11);
assert_eq!(required_z_planes(20, 10, Axis::Z, 5)?, 8..13);
assert_eq!(required_z_planes(20, 0, Axis::Z, 5)?, 0..3);
```

## derivatives

**Whole images and shared types** · [Streaming](#derivatives-for-streaming)

- [gaussian_derivative_into](#derivativesgaussian_derivative_into) · [gaussian_derivative_workspace_bytes](#derivativesgaussian_derivative_workspace_bytes) · [gaussian_integer_derivative_into](#derivativesgaussian_integer_derivative_into) · [gaussian_partial_into](#derivativesgaussian_partial_into)
- [GaussianDerivative](#derivativesgaussianderivative) · [gradient_into](#derivativesgradient_into) · [hessian_into](#derivativeshessian_into) · [laplacian_into](#derivativeslaplacian_into)
- [partial_into](#derivativespartial_into) · [sobel_into](#derivativessobel_into) · [sobel_magnitude_into](#derivativessobel_magnitude_into) · [sobel_wide_into](#derivativessobel_wide_into)
- [SobelSample](#derivativessobelsample) · [structure_tensor_into](#derivativesstructure_tensor_into) · [WideSobel](#derivativeswidesobel)

### `derivatives::gaussian_derivative_into`

```rust
pub fn gaussian_derivative_into<T: Scalar, U: OperatorSample>(
    src: View<'_, T, 3>,
    params: &GaussianDerivative,
    work: &mut [U],
    dst: ViewMut<'_, U, 3>,
) -> Result<(), ImageError>
```

Compute a Gaussian derivative by filtering along each selected axis in sequence. Reuse the destination between axes and preserve a single line before overwriting.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `params` — Gaussian scales, orders, support radii, pass order and boundary choices.
- `work` — Reusable line storage. Reserve at least the longest input axis in elements.
- `dst` — Writable view of the target shape, with one result per output position.

### `derivatives::gaussian_derivative_workspace_bytes`

```rust
pub fn gaussian_derivative_workspace_bytes(
    shape: Shape<3>,
    params: &GaussianDerivative,
) -> Result<usize, ImageError>
```

Return the scratch size in bytes for an integer Gaussian derivative, including aligned Float64 storage for taps, a line and the rolling cache.

**Arguments**

- `shape` — Logical image dimensions in array order, fastest axis last.
- `params` — Gaussian scales, orders, support radii, pass order and boundary choices.

### `derivatives::gaussian_integer_derivative_into`

```rust
pub fn gaussian_integer_derivative_into<T: Scalar>(
    src: View<'_, T, 3>,
    p: &GaussianDerivative,
    work: &mut [f64],
    dst: ViewMut<'_, T, 3>,
) -> Result<(), ImageError>
```

Compute Gaussian derivatives of an integer image and round to the input type only at the final write. Supply the byte query divided by eight in Float64 elements. Round only on the final store.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `p` — Gaussian scales, orders, support radii, pass order and boundary choices.
- `work` — Float64 elements, using gaussian_derivative_workspace_bytes divided by eight. Quantization occurs only on final output.
- `dst` — Writable view of the target shape, with one result per output position.

### `derivatives::gaussian_partial_into`

```rust
pub fn gaussian_partial_into<T: OperatorSample>(
    src: View<'_, T, 3>,
    plan: Gaussian,
    boundary: Boundary,
    (axis, sigma): (usize, f64),
    work: &mut [T],
    dst: ViewMut<'_, T, 3>,
) -> Result<(), ImageError>
```

Estimate the first derivative along one axis using a sampled Gaussian derivative and smooth the other active axes. Consume the plan to reuse its tap storage for the odd weights.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `plan` — Gaussian coefficients and active axes for this shape.
- `boundary` — Use `Boundary::Reflect` or `Boundary::Nearest`.
- `(axis, sigma)` — ZYX axis number and its original scale in samples. Zero is accepted only for an inactive axis and skips that pass.
- `work` — At least `plan.required_workspace(src.shape())?` elements of the sample type.
- `dst` — Writable view of the target shape, with one result per output position.

### `derivatives::GaussianDerivative`

```rust
pub struct GaussianDerivative {
    pub sigma: [f64; 3],
    pub radius: Option<[usize; 3]>,
    pub orders: [u8; 3],
    pub passes: [(usize, Boundary); 3],
    pub cval: f64,
}
```

Parameters of a separable sampled Gaussian derivative.

- `sigma` — Standard deviations in ZYX order. Zero skips the pass.
- `radius` — Optional support radii along Z, Y and X.
- `orders` — Derivative order 0 through 6 per axis. At least one must be nonzero for derivatives. Use all zeros for propagation-only smoothing.
- `passes` — Axis and boundary pairs in execution order, including skipped axes.
- `cval` — Exterior sample used by constant extension.

### `derivatives::gradient_into`

```rust
pub fn gradient_into(
    src: View<'_, f32, 3>,
    boundary: Boundary,
    dst: Vector3<ViewMut<'_, f32, 3>>,
) -> Result<(), ImageError>
```

Estimate how quickly image intensity changes along X, Y and Z at each voxel.

Each component uses the centered difference `(previous - next) / 2` with unit voxel spacing. For example, if intensity increases by one per step along X, the interior X component is `-1`.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `boundary` — Use `Boundary::Zero` or `Boundary::Nearest` in XY. The Z exterior is zero. Other modes return `ImageError::Kernel` before writing.
- `dst` — Three output views in X, Y, Z order, all covering the same region.

### `derivatives::hessian_into`

```rust
pub fn hessian_into(
    src: View<'_, f32, 3>,
    boundary: Boundary,
    dst: SymmetricMatrix3<ViewMut<'_, f32, 3>>,
) -> Result<(), ImageError>
```

Compute the Hessian, the symmetric matrix of second derivatives of image intensity at each voxel.

The diagonal entries XX, YY and ZZ measure curvature along each axis. The mixed entries XY, XZ and YZ measure how the slope along one axis changes along another. For example, at an interior voxel the intensity function `x² + 3xy` gives XX = 2 and XY = 3.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `boundary` — Use `Boundary::Zero` or `Boundary::Nearest` in XY. The Z exterior is zero. Other modes return `ImageError::Kernel` before writing.
- `dst` — Six separate writable fields in XX, XY, XZ, YY, YZ, ZZ order.

### `derivatives::laplacian_into`

```rust
pub fn laplacian_into(
    src: View<'_, f32, 3>,
    boundary: Boundary,
    dst: ViewMut<'_, f32, 3>,
) -> Result<(), ImageError>
```

Compute the Laplacian by summing the X, Y and Z second derivatives at each voxel. A bright peak on a darker background gives a negative response at its center.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `boundary` — Use `Boundary::Zero` or `Boundary::Nearest` in XY. The Z exterior is zero. Other modes return `ImageError::Kernel` before writing.
- `dst` — Writable view of the target shape, with one result per output position.

### `derivatives::partial_into`

```rust
pub fn partial_into(
    src: View<'_, f32, 3>,
    axis: usize,
    order: usize,
    dst: ViewMut<'_, f32, 3>,
) -> Result<(), ImageError>
```

Compute a partial derivative along one axis of a complete image.

Samples outside the image count as zero. The first-order stencil computes `(previous - next) / 2`, so a rising ramp gives a negative interior result. Use `partial_windowed_into` for a subregion.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `axis` — Index in array order, 0 for Z, 1 for Y or 2 for X.
- `order` — Finite difference order from 1 through 6.
- `dst` — Writable view of the target shape, with one result per output position.

**Example**

```rust
use chunkprocessing::{derivatives::partial_into, Shape, View, ViewMut};

let shape = Shape::new([1, 1, 3])?;
let src = View::new(&[1.0, 2.0, 3.0], shape)?;
let mut dst = [0.0; 3];
partial_into(src, 2, 1, ViewMut::new(&mut dst, shape)?)?;
assert_eq!(dst, [-1.0, -1.0, 1.0]);
```

### `derivatives::sobel_into`

```rust
pub fn sobel_into(
    src: View<'_, f32, 3>,
    dst: ViewMut<'_, f32, 3>,
) -> Result<(), ImageError>
```

Measure edge strength at each voxel using the magnitude of the 3D Sobel gradient. Smooth each transverse axis with normalized weights and treat samples outside the volume as zero.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `dst` — Writable view of the target shape, with one result per output position.

### `derivatives::sobel_magnitude_into`

```rust
pub fn sobel_magnitude_into<T: SobelSample>(
    src: View<'_, T, 3>,
    rank: usize,
    dst: ViewMut<'_, T::Output, 3>,
) -> Result<(), ImageError>
```

Measure edge strength in a plane or volume using unnormalized Sobel weights and reflected boundaries. Integer arithmetic wraps.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `rank` — Number of active spatial dimensions, two or three.
- `dst` — Writable view of the target shape, with one result per output position.

### `derivatives::sobel_wide_into`

```rust
pub fn sobel_wide_into<T: WideSobel>(
    src: View<'_, T, 3>,
    rank: usize,
    dst: ViewMut<'_, T::Output, 3>,
) -> Result<(), ImageError>
```

Measure edge strength in an integer image while preserving both rising and falling edges, even for unsigned samples.

The unnormalized Sobel filter reflects the image at its edges. It computes signed 64-bit directional responses, sums their squares exactly in `u128` and takes the square root in `f64`. For example, a 2D `u32` image with one row `[10, 0]` gives `[40.0, 40.0]`, as does the reversed row.

**Arguments**

- `src` — Contiguous ZYX image of signed or unsigned 8-, 16- or 32-bit integers.
- `rank` — Use 2 for a single XY plane of shape `[1, height, width]` or 3 for a volume.
- `dst` — Contiguous image with the same shape as `src`. For 8-bit input, each `u16` stores the bits of a binary16 magnitude. For 16- and 32-bit input, the output types are `f32` and `f64`, respectively.

### `derivatives::SobelSample`

```rust
pub trait SobelSample: Scalar + Arithmetic<Self::Output> {
    type Output;
}
```

A sample type accepted by `sobel_magnitude_into`.

Floating-point images keep their precision. For integer images, use `WideSobel` when the calculation must preserve signed differences. In generic code, `T: SobelSample` is sufficient. The kernel selects the arithmetic for `T` internally.

#### `SobelSample::Output`

```rust
type Output
```

Storage type for each magnitude. For 8-bit integers, `u16` holds binary16 bits. For 16- and 32-bit integers, use `f32` and `f64` respectively.

### `derivatives::structure_tensor_into`

```rust
pub fn structure_tensor_into(
    src: View<'_, f32, 3>,
    sigma: Option<(f64, usize)>,
    rho: Option<(f64, usize)>,
    dst: SymmetricMatrix3<ViewMut<'_, f32, 3>>,
) -> Result<(), ImageError>
```

Compute the structure tensor at each voxel to describe how intensity varies in different directions. This call allocates temporary coefficients and scratch.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `sigma` — Initial smoothing as (scale, radius) in samples. None or zero scale skips this stage.
- `rho` — Product integration as (scale, radius) in samples. None or zero scale skips this stage.
- `dst` — Six separate writable fields in XX, XY, XZ, YY, YZ, ZZ order.

### `derivatives::WideSobel`

```rust
pub trait WideSobel:
    SobelSample
    + Into<i64>
    + MagnitudeConversion { }
```

An integer sample type accepted by `sobel_wide_into`.

Use `T: WideSobel` for signed or unsigned 8-, 16- and 32-bit inputs. The kernel converts the magnitude to `SobelSample::Output`, the same destination type used by `sobel_magnitude_into`.

### Derivatives for streaming

Use the plane or windowed functions when you supply the neighboring planes. For repeated structure tensor calculations, prepare [`StructureTensor`](#derivativesstructuretensor) once. Use [`apply_windowed`](#structuretensorapply_windowed) to write a slab or [`apply`](#structuretensorapply) for a whole volume.

[`Operator::apply`](#operatorapply) streams through a contiguous volume internally. Its workspace depends on the XY plane size, while the input and each output component must cover the whole volume.

- [gradient_plane_into](#derivativesgradient_plane_into) · [gradient_plane_with_boundary_into](#derivativesgradient_plane_with_boundary_into) · [gradient_windowed_into](#derivativesgradient_windowed_into) · [hessian_plane_into](#derivativeshessian_plane_into)
- [hessian_plane_with_boundary_into](#derivativeshessian_plane_with_boundary_into) · [hessian_windowed_into](#derivativeshessian_windowed_into) · [Kind](#derivativeskind) · [laplacian_plane_into](#derivativeslaplacian_plane_into)
- [laplacian_plane_with_boundary_into](#derivativeslaplacian_plane_with_boundary_into) · [laplacian_windowed_into](#derivativeslaplacian_windowed_into) · [Method](#derivativesmethod) · [Operator](#derivativesoperator)
- [OperatorSample](#derivativesoperatorsample) · [partial_windowed_into](#derivativespartial_windowed_into) · [sobel_windowed_into](#derivativessobel_windowed_into) · [structure_tensor_windowed_into](#derivativesstructure_tensor_windowed_into)
- [StructureTensor](#derivativesstructuretensor)

#### `derivatives::gradient_plane_into`

```rust
pub fn gradient_plane_into(
    src: PlaneWindow<'_, f32, impl AsRef<[f32]>>,
    z: usize,
    dst: Vector3<&mut [f32]>,
) -> Result<(), ImageError>
```

Estimate the X, Y and Z components of the intensity gradient on one XY plane.

Use the adjacent planes for the Z derivative and zero outside the volume. As in `gradient_into`, a unit rise along X gives an interior X component of −1.

**Arguments**

- `src` — Center plane and its immediate Z neighbors, clipped to the volume.
- `z` — Global plane index, starting at zero.
- `dst` — One full XY plane per result component.

#### `derivatives::gradient_plane_with_boundary_into`

```rust
pub fn gradient_plane_with_boundary_into(
    src: PlaneWindow<'_, f32, impl AsRef<[f32]>>,
    z: usize,
    boundary: Boundary,
    dst: Vector3<&mut [f32]>,
) -> Result<(), ImageError>
```

Estimate the intensity gradient on one XY plane using zero or repeated edge values.

The X, Y and Z components follow the sign convention of `gradient_plane_into`.

The boundary rule applies only at the physical X and Y edges. The Z derivative uses the adjacent planes and zero beyond the volume.

**Arguments**

- `src` — Center plane and its immediate Z neighbors, clipped to the volume.
- `z` — Global plane index, starting at zero.
- `boundary` — Use `Boundary::Zero` or `Boundary::Nearest` in XY. The Z exterior is zero. Other modes return `ImageError::Kernel` before writing.
- `dst` — One full XY plane per result component.

#### `derivatives::gradient_windowed_into`

```rust
pub fn gradient_windowed_into(
    src: Window<'_, f32, 3>,
    boundary: Boundary,
    dst: Vector3<ViewMut<'_, f32, 3>>,
) -> Result<(), ImageError>
```

Compute the same intensity gradient as `gradient_into` for a range of complete XY planes. Supply one neighboring plane on either side wherever it exists in the image.

**Arguments**

- `src` — Logical source with all interior neighbors required for the destination region.
- `boundary` — Use `Boundary::Zero` or `Boundary::Nearest` in XY. The Z exterior is zero. Other modes return `ImageError::Kernel` before writing.
- `dst` — Three output views in X, Y, Z order, all covering the same region.

#### `derivatives::hessian_plane_into`

```rust
pub fn hessian_plane_into(
    src: PlaneWindow<'_, f32, impl AsRef<[f32]>>,
    z: usize,
    dst: SymmetricMatrix3<&mut [f32]>,
) -> Result<(), ImageError>
```

Compute the six second derivatives that describe local curvature on one XY plane. Use zero outside the volume and the same component order as `hessian_into`.

**Arguments**

- `src` — Borrowed planes covering the clipped support at z.
- `z` — Global zero-based index of the output plane.
- `dst` — Six separate writable fields in XX, XY, XZ, YY, YZ, ZZ order.

#### `derivatives::hessian_plane_with_boundary_into`

```rust
pub fn hessian_plane_with_boundary_into(
    src: PlaneWindow<'_, f32, impl AsRef<[f32]>>,
    z: usize,
    boundary: Boundary,
    dst: SymmetricMatrix3<&mut [f32]>,
) -> Result<(), ImageError>
```

Compute the six Hessian components on one XY plane using zero or repeated edge values. The rule applies only in X and Y. Samples beyond the volume in Z count as zero.

**Arguments**

- `src` — Borrowed planes covering the clipped support at z.
- `z` — Global zero-based index of the output plane.
- `boundary` — Use `Boundary::Zero` or `Boundary::Nearest` in XY. The Z exterior is zero. Other modes return `ImageError::Kernel` before writing.
- `dst` — Six separate writable fields in XX, XY, XZ, YY, YZ, ZZ order.

#### `derivatives::hessian_windowed_into`

```rust
pub fn hessian_windowed_into(
    src: Window<'_, f32, 3>,
    boundary: Boundary,
    dst: SymmetricMatrix3<ViewMut<'_, f32, 3>>,
) -> Result<(), ImageError>
```

Compute the same six second derivatives as `hessian_into` for a range of complete XY planes. Supply one neighboring plane on either side wherever it exists in the image.

**Arguments**

- `src` — Logical source with all interior neighbors required for the destination region.
- `boundary` — Use `Boundary::Zero` or `Boundary::Nearest` in XY. The Z exterior is zero. Other modes return `ImageError::Kernel` before writing.
- `dst` — Six separate writable fields in XX, XY, XZ, YY, YZ, ZZ order.

#### `derivatives::Kind`

```rust
pub enum Kind {
    Gradient,
    Hessian,
    Largest,
    Middle,
    Smallest,
    Full,
}
```

Choose the quantity that `Operator::apply` computes at each voxel.

Each component occupies one output slice in the order given below. Derivatives follow array order (ZYX). Eigenvectors use Cartesian order (XYZ).

- `Gradient` — Three first derivatives in Z, Y, X order.
- `Hessian` — Six second derivatives in ZZ, ZY, ZX, YY, YX, XX order. Requires `Method::Centered`.
- `Largest` — Three descending tensor eigenvalues and the XYZ direction of greatest variation.
- `Middle` — Three descending tensor eigenvalues and the XYZ direction of intermediate variation.
- `Smallest` — Three descending tensor eigenvalues and the XYZ direction of least variation.
- `Full` — Three descending tensor eigenvalues, then three XYZ triples in the same order.

#### `derivatives::laplacian_plane_into`

```rust
pub fn laplacian_plane_into(
    src: PlaneWindow<'_, f32, impl AsRef<[f32]>>,
    z: usize,
    dst: [&mut [f32]; 1],
) -> Result<(), ImageError>
```

Compute the Laplacian on one XY plane by summing the three axial second differences.

Use the adjacent planes for the Z term and zero outside the volume.

**Arguments**

- `src` — Center plane and its immediate Z neighbors, clipped to the volume.
- `z` — Global plane index, starting at zero.
- `dst` — One full XY plane per result component.

#### `derivatives::laplacian_plane_with_boundary_into`

```rust
pub fn laplacian_plane_with_boundary_into(
    src: PlaneWindow<'_, f32, impl AsRef<[f32]>>,
    z: usize,
    boundary: Boundary,
    dst: [&mut [f32]; 1],
) -> Result<(), ImageError>
```

Compute the Laplacian on one XY plane using zero or repeated edge values.

The boundary rule applies only at the physical X and Y edges. The Z derivative uses the adjacent planes and zero beyond the volume.

**Arguments**

- `src` — Center plane and its immediate Z neighbors, clipped to the volume.
- `z` — Global plane index, starting at zero.
- `boundary` — Use `Boundary::Zero` or `Boundary::Nearest` in XY. The Z exterior is zero. Other modes return `ImageError::Kernel` before writing.
- `dst` — One full XY plane per result component.

#### `derivatives::laplacian_windowed_into`

```rust
pub fn laplacian_windowed_into(
    src: Window<'_, f32, 3>,
    boundary: Boundary,
    dst: ViewMut<'_, f32, 3>,
) -> Result<(), ImageError>
```

Compute the Laplacian for consecutive XY planes using the same stencil as `laplacian_into`.

**Arguments**

- `src` — Logical source with all interior neighbors required for the destination region.
- `boundary` — Use `Boundary::Zero` or `Boundary::Nearest` in XY. The Z exterior is zero. Other modes return `ImageError::Kernel` before writing.
- `dst` — Output view defining the requested global region.

#### `derivatives::Method`

```rust
pub enum Method {
    Centered,
    Gaussian,
    Centered4,
}
```

Choose how `Operator` differentiates the image at scale `sigma`.

- `Centered` — Smooth once, then take centered differences. At an edge, repeat the nearest smoothed sample. The first derivative is half the difference between the next and previous samples. For a Hessian, use three-point second differences on the diagonal and successive first differences for the mixed terms.
- `Gaussian` — Differentiate with a sampled first derivative of the Gaussian along one axis and smooth along the other two. Requires positive `sigma`. If the sampled radius rounds to zero, the derivative is zero.
- `Centered4` — Use a fourth-order centered first difference over five positions. Extend the input by repeating its nearest edge samples before smoothing, so the stencil can use smoothed values beyond the image.

#### `derivatives::Operator`

```rust
pub struct Operator { /* private fields */ }
```

Compute the gradient, Hessian or structure tensor eigenpairs of a dense 3D image.

Use `Kind::Gradient` to measure how fast intensity changes along each axis or `Kind::Hessian` to measure local curvature. Derivatives are in voxel units, with one sample step along each axis. The image edges use nearest-neighbor extension as described by `Method`.

For local orientation, the operator averages gradient outer products at scale `rho` and diagonalizes the resulting structure tensor. `Kind::Largest` gives the direction of greatest variation, often the normal to a surface. `Kind::Smallest` can trace a fiber along which intensity varies little. Choose `Kind::Middle` for the intermediate direction or `Kind::Full` for all three. A direction is unique up to sign only when its eigenvalue is distinct. In a constant region no direction is preferred. For the six matrix entries themselves, see `StructureTensor`, which has its own derivative and boundary rules.

Prepare coefficients once with `Operator::new`. For each image shape, size the scratch buffer with `Operator::required_workspace`. Reuse the operator and buffer across calls to `Operator::apply`. For a given operator, scratch size depends only on the height and width of an XY plane.

**Example**

A ramp rises by 100 per Z step, 10 per Y step and 1 per X step. At the first X column the centered difference repeats the edge value, halving the X derivative.

```rust
use chunkprocessing::{derivatives::{Kind, Method, Operator}, Shape, View};

let shape = Shape::new([3, 3, 3])?;
let ramp: [f32; 27] = std::array::from_fn(|i| {
    let (z, y, x) = (i / 9, i / 3 % 3, i % 3);
    (100 * z + 10 * y + x) as f32
});
let src = View::new(&ramp, shape)?;
let operator = Operator::new(Kind::Gradient, Method::Centered, 0.0, 0.0)?;
let mut work = vec![0.0; operator.required_workspace(shape)?];
let [mut dz, mut dy, mut dx] = [[0.0; 27]; 3];
operator.apply(src, &mut work, &mut [&mut dz, &mut dy, &mut dx])?;
assert_eq!([dz[13], dy[13], dx[13]], [100.0, 10.0, 1.0]);
assert_eq!(dx[12], 0.5);
```

##### `Operator::new`

```rust
pub fn new(
    kind: Kind,
    method: Method,
    sigma: f64,
    rho: f64,
) -> Result<Self, ImageError>
```

Prepare the coefficients for a reusable differential operator.

Both scales are isotropic standard deviations in samples. Each Gaussian has radius `floor(4 * scale + 0.5)`. The operator borrows no image data.

**Arguments**

- `kind` — Selects the result and the output slice order listed in `Kind`.
- `method` — Differentiation rule. Only `Method::Centered` supports a Hessian.
- `sigma` — Scale for smoothing the image before differentiation or for the sampled Gaussian derivative. Zero skips smoothing for centered methods.
- `rho` — Scale for averaging gradient products. Zero keeps each voxel’s own product. Pass zero for gradients and Hessians, which do not use this scale.

**Errors**

Returns `ImageError::Kernel` for negative or nonfinite scales, a Hessian with an unsupported method, or `Method::Gaussian` with zero `sigma`.

##### `Operator::required_workspace`

```rust
pub fn required_workspace(&self, shape: Shape<3>) -> Result<usize, ImageError>
```

Return the scratch length for this differential operator in elements of the input type. The count excludes the input, outputs and the operator’s coefficients.

For an XY plane of height `H` and width `W`, a gradient needs `2 * H * W` elements for Gaussian derivatives, `5 * H * W` for centered differences or `7 * H * W + 12 * (H + W)` for fourth-order differences. A Hessian uses the centered count. Each tensor mode adds `3 * H * W` elements to the corresponding gradient count.

**Arguments**

- `shape` — Logical image dimensions in array order, fastest axis last.

##### `Operator::apply`

```rust
pub fn apply<T: OperatorSample>(
    &self,
    src: View<'_, T, 3>,
    work: &mut [T],
    out: &mut [&mut [T]],
) -> Result<(), ImageError>
```

Compute the selected gradient, Hessian or structure tensor eigensystem at every voxel using the supplied workspace.

Each output slice follows the input’s flattened ZYX order, with X varying fastest. For tensor modes the first three slices hold descending eigenvalues. Slices 3–5 hold the selected XYZ direction. In `Kind::Full`, slices 3–5, 6–8 and 9–11 hold the largest, middle and smallest directions. The solver flips a vector if its component product is negative.

**Arguments**

- `src` — A contiguous Float32 or Float64 volume. Supply finite samples with representable intermediate results.
- `work` — At least `self.required_workspace(src.shape())?` elements. The unused tail is left untouched.
- `out` — One independent writable slice per component in `Kind` order, each with exactly `src.shape().elements()?` entries of the input type.

**Errors**

Before writing, returns `ImageError::Layout` for noncontiguous input, `ImageError::Buffer` for the wrong number or length of output slices, or `ImageError::Workspace` for insufficient scratch.

#### `derivatives::OperatorSample`

```rust
pub trait OperatorSample: Scalar { }
```

Sample type shared by the input, workspace and output of `Operator`. The supported types are `f32` and `f64`.

#### `derivatives::partial_windowed_into`

```rust
pub fn partial_windowed_into(
    src: Window<'_, f32, 3>,
    axis: usize,
    order: usize,
    dst: ViewMut<'_, f32, 3>,
) -> Result<(), ImageError>
```

Compute the same partial derivative as `partial_into` over the destination region. Supply neighboring samples across chunk boundaries. Only samples outside the logical image count as zero.

**Arguments**

- `src` — Logical source with all interior neighbors required for the destination region.
- `axis` — Index in array order, 0 for Z, 1 for Y or 2 for X.
- `order` — Finite difference order from 1 through 6.
- `dst` — Output view defining the requested global region.

#### `derivatives::sobel_windowed_into`

```rust
pub fn sobel_windowed_into(
    src: Window<'_, f32, 3>,
    dst: ViewMut<'_, f32, 3>,
) -> Result<(), ImageError>
```

Measure Sobel edge strength in the destination region using neighboring samples from the borrowed window. Smooth Z then Y/X for the first two differences, X then Y for the last. Reuse the same 3 by 3 neighborhood of row segments for all three.

**Arguments**

- `src` — Logical source with all interior neighbors required for the destination region.
- `dst` — Output view defining the requested global region.

#### `derivatives::structure_tensor_windowed_into`

```rust
pub fn structure_tensor_windowed_into(
    src: Window<'_, f32, 3>,
    sigma: Option<(f64, usize)>,
    rho: Option<(f64, usize)>,
    dst: SymmetricMatrix3<ViewMut<'_, f32, 3>>,
) -> Result<(), ImageError>
```

Compute the structure tensor in the requested region using neighboring samples from the window. This call allocates temporary coefficients and scratch.

`sigma` smooths the image and `rho` smooths the gradient products. Each is an optional (standard deviation, radius) pair in samples. Use `StructureTensor` to reuse coefficients and supply scratch.

**Arguments**

- `src` — Logical source with all interior neighbors required for the destination region.
- `sigma` — Initial smoothing as (scale, radius) in samples. None or zero scale skips this stage.
- `rho` — Product integration as (scale, radius) in samples. None or zero scale skips this stage.
- `dst` — Six separate writable fields in XX, XY, XZ, YY, YZ, ZZ order.

```rust
use chunkprocessing::{Shape, structure_tensor_windowed_into, SymmetricMatrix3, ViewMut, Window};
let ramp: [f32; 27] = std::array::from_fn(|i| (i % 3) as f32);
let shape = Shape::new([3; 3])?;
let src = Window::whole(&ramp, shape)?;
let mut fields = [[0.; 27]; 6];
let [xx, xy, xz, yy, yz, zz] = fields.each_mut().map(|p| ViewMut::new(p, shape));
let dst = SymmetricMatrix3::from_array([xx?, xy?, xz?, yy?, yz?, zz?]);
structure_tensor_windowed_into(src, None, None, dst)?;
assert_eq!(fields.map(|p| p[13]), [1., 0., 0., 0., 0., 0.]);
```

#### `derivatives::StructureTensor`

```rust
pub struct StructureTensor { /* private fields */ }
```

Reusable structure tensor filter. Each output matrix is the outer product of the image gradient, optionally smoothed over a neighborhood. Use `Self::required_workspace` and `Self::apply_with_workspace` for allocation-free execution.

##### `StructureTensor::new`

```rust
pub fn new(
    sigma: Option<(f64, usize)>,
    rho: Option<(f64, usize)>,
) -> Result<Self, ImageError>
```

Prepare optional smoothing of the input (`sigma`) and gradient products (`rho`). Each pair gives the standard deviation and radius in samples. Omit either stage with `None` or a zero standard deviation.

**Arguments**

- `sigma` — Initial smoothing as (scale, radius) in samples. None or zero scale skips this stage.
- `rho` — Product integration as (scale, radius) in samples. None or zero scale skips this stage.

##### `StructureTensor::required_workspace`

```rust
pub fn required_workspace(
    &self,
    domain: Shape<3>,
    out: Region<3>,
) -> Result<usize, ImageError>
```

Return the number of Float32 scratch elements needed to emit a full-XY region.

**Arguments**

- `domain` — Full physical image shape, including parts outside the borrowed region.
- `out` — Global full-XY output region whose depth and position determine required scratch.

##### `StructureTensor::apply`

```rust
pub fn apply(
    &self,
    src: View<'_, f32, 3>,
    dst: SymmetricMatrix3<ViewMut<'_, f32, 3>>,
) -> Result<(), ImageError>
```

Compute the six structure tensor components for a complete image.

This temporarily allocates `Self::required_workspace` Float32 elements. The gradient fields alone occupy three full volumes. For bounded slabs use `Self::apply_windowed` with caller storage.

**Arguments**

- `src` — Complete input image in ZYX order.
- `dst` — Six writable images with the same shape in XX, XY, XZ, YY, YZ, ZZ order.

##### `StructureTensor::apply_with_workspace`

```rust
pub fn apply_with_workspace(
    &self,
    src: View<'_, f32, 3>,
    work: &mut [f32],
    dst: SymmetricMatrix3<ViewMut<'_, f32, 3>>,
) -> Result<(), ImageError>
```

Compute the six components of the structure tensor using caller-provided scratch.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `work` — Float32 elements from required_workspace for the domain and output region.
- `dst` — Six separate writable fields in XX, XY, XZ, YY, YZ, ZZ order.

##### `StructureTensor::apply_windowed`

```rust
pub fn apply_windowed(
    &self,
    src: Window<'_, f32, 3>,
    work: &mut [f32],
    dst: SymmetricMatrix3<ViewMut<'_, f32, 3>>,
) -> Result<(), ImageError>
```

Compute the structure tensor for a slab, writing its six components to independent buffers covering the same XY planes. All six views must have the same origin and shape.

**Arguments**

- `src` — Logical source with all interior neighbors required for the destination region.
- `work` — Float32 elements from required_workspace for the domain and output region.
- `dst` — Six separate writable fields in XX, XY, XZ, YY, YZ, ZZ order.

## fft

**Whole images and shared types** · [Streaming](#fft-for-streaming)

- [Complex](#fftcomplex) · [Component](#fftcomponent) · [component_into](#fftcomponent_into) · [conjugate_into](#fftconjugate_into)
- [forward_in_place](#fftforward_in_place) · [forward_into](#fftforward_into) · [forward_real_destructive_into](#fftforward_real_destructive_into) · [forward_real_into](#fftforward_real_into)
- [inverse_in_place](#fftinverse_in_place) · [inverse_into](#fftinverse_into) · [inverse_real_destructive_into](#fftinverse_real_destructive_into) · [inverse_real_into](#fftinverse_real_into)
- [Plan](#fftplan) · [shift_into](#fftshift_into)

### `fft::Complex`

```rust
#[repr(C)]
pub struct Complex<T> {
    pub re: T,
    pub im: T,
}
```

The real and imaginary components are `re` and `im`. Use `Complex::new(re, im)` or the precision aliases `Complex32` and `Complex64`. See [num-complex](https://docs.rs/num-complex/0.4.6/num_complex/struct.Complex.html) for methods.

### `fft::Component`

```rust
pub enum Component {
    Real,
    Imaginary,
    Magnitude,
    Phase,
}
```

Real-valued representation to extract from complex samples.

- `Real` — Real component.
- `Imaginary` — Imaginary component.
- `Magnitude` — Euclidean modulus.
- `Phase` — Phase angle in radians.

### `fft::component_into`

```rust
pub fn component_into(
    src: &[Complex32],
    component: Component,
    dst: &mut [f32],
) -> Result<(), ImageError>
```

Extract the requested scalar component of each complex sample.

**Arguments**

- `src` — Borrowed samples in contiguous row-major order.
- `component` — Scalar quantity to extract from each complex sample.
- `dst` — Separate storage of the matching logical size.

### `fft::conjugate_into`

```rust
pub fn conjugate_into(
    src: &[Complex32],
    dst: &mut [Complex32],
) -> Result<(), ImageError>
```

Negate each imaginary component and preserve the real part.

**Arguments**

- `src` — Borrowed samples in contiguous row-major order.
- `dst` — Separate storage of the matching logical size.

### `fft::forward_in_place`

```rust
pub fn forward_in_place(
    data: ViewMut<'_, Complex32, 3>,
) -> Result<(), ImageError>
```

Replace a complex image with its unscaled Fourier spectrum.

**Arguments**

- `data` — Contiguous complex volume in ZYX order.

### `fft::forward_into`

```rust
pub fn forward_into(
    src: View<'_, Complex32, 3>,
    dst: ViewMut<'_, Complex32, 3>,
) -> Result<(), ImageError>
```

Compute the unscaled Fourier transform of a complex volume, preserving the input.

**Arguments**

- `src` — Contiguous complex samples in ZYX order.
- `dst` — Separate full spectrum of the same shape.

### `fft::forward_real_destructive_into`

```rust
pub fn forward_real_destructive_into(
    src: ViewMut<'_, f32, 3>,
    dst: ViewMut<'_, Complex32, 3>,
) -> Result<(), ImageError>
```

Transform a disposable real image into a separate packed complex spectrum.

This lends each X row directly to the FFT, avoiding a temporary row and a copy of every input sample. The caller retains both buffers. To keep the image intact, use `forward_real_into`.

**Arguments**

- `src` — Writable contiguous image. Its contents are unspecified after execution.
- `dst` — Complex spectrum of shape `[D, H, W / 2 + 1]`, with integer division.

### `fft::forward_real_into`

```rust
pub fn forward_real_into(
    src: View<'_, f32, 3>,
    dst: ViewMut<'_, Complex32, 3>,
) -> Result<(), ImageError>
```

Transform real samples into a packed spectrum of shape `[D,H,W/2+1]`. Preserves the input using a temporary row of W floats. If the input can be overwritten, `forward_real_destructive_into` avoids copying each row.

**Arguments**

- `src` — Borrowed samples in contiguous row-major order.
- `dst` — Complex bins in ZYX order with X length floor(W/2) + 1.

### `fft::inverse_in_place`

```rust
pub fn inverse_in_place(
    data: ViewMut<'_, Complex32, 3>,
) -> Result<(), ImageError>
```

Replace a full complex spectrum with its normalized inverse transform.

**Arguments**

- `data` — Contiguous unshifted spectrum in ZYX order.

### `fft::inverse_into`

```rust
pub fn inverse_into(
    src: View<'_, Complex32, 3>,
    dst: ViewMut<'_, Complex32, 3>,
) -> Result<(), ImageError>
```

Reconstruct a complex volume from a full spectrum, dividing by the sample count.

**Arguments**

- `src` — Contiguous unshifted complex spectrum, preserved on return.
- `dst` — Separate complex image of the same shape.

### `fft::inverse_real_destructive_into`

```rust
pub fn inverse_real_destructive_into(
    src: ViewMut<'_, Complex32, 3>,
    dst: ViewMut<'_, f32, 3>,
) -> Result<(), ImageError>
```

Reconstruct a real image in `dst` using the packed spectrum in `src` as workspace.

The inverse Z and Y passes reuse `src` for intermediate values. The final X pass writes normalized real samples to `dst`. This saves a full spectrum copy. Use `inverse_real_into` if you need the original spectrum again.

**Arguments**

- `src` — Writable packed spectrum. Its contents are unspecified after execution.
- `dst` — Spatial samples at the original width, including odd widths.

### `fft::inverse_real_into`

```rust
pub fn inverse_real_into(
    src: View<'_, Complex32, 3>,
    dst: ViewMut<'_, f32, 3>,
) -> Result<(), ImageError>
```

Reconstruct a real image in `dst` while preserving the original spectrum in `src`. This allocates one writable copy of the spectrum. Use `inverse_real_destructive_into` to avoid that allocation.

**Arguments**

- `src` — Borrowed spectrum in unshifted frequency order.
- `dst` — Spatial samples at the original width, including odd widths.

### `fft::Plan`

```rust
pub struct Plan(/* private fields */);
```

Immutable, shareable transform. Planning allocates tables. Execution borrows only the supplied buffers. Give concurrent calls separate scratch.

**Streaming methods** · [`Plan::complex_1d`](#plancomplex_1d) · [`Plan::forward_1d_in_place`](#planforward_1d_in_place) · [`Plan::inverse_1d_in_place`](#planinverse_1d_in_place)

#### `Plan::real`

```rust
pub fn real(shape: Shape<3>) -> Result<Self, ImageError>
```

Prepare a reusable Fourier transform between real images and packed complex spectra. Keep the original width for the inverse.

**Arguments**

- `shape` — Logical image dimensions in array order, fastest axis last.

#### `Plan::complex`

```rust
pub fn complex(shape: Shape<3>) -> Result<Self, ImageError>
```

Prepare forward and inverse Fourier transforms for complex data with a full spectrum.

**Arguments**

- `shape` — Logical image dimensions in array order, fastest axis last.

#### `Plan::forward_work_len`

```rust
pub fn forward_work_len(&self) -> usize
```

Return the forward scratch length in `Complex32` elements. The preserving real forward also requires a separate row of W Float32 samples.

#### `Plan::inverse_work_len`

```rust
pub fn inverse_work_len(&self) -> usize
```

Return the inverse scratch length in `Complex32` elements. The preserving real inverse also requires a writable packed spectrum.

#### `Plan::forward_real_into`

```rust
pub fn forward_real_into(
    &self,
    src: &[f32],
    row: &mut [f32],
    work: &mut [Complex32],
    dst: &mut [Complex32],
) -> Result<(), ImageError>
```

Compute the packed Fourier spectrum of a real image while preserving the input. Supply a reusable row of at least W floats.

**Arguments**

- `src` — Borrowed samples in contiguous row-major order.
- `row` — Reusable real buffer for at least one row of width W.
- `work` — At least `Self::forward_work_len` complex scratch elements.
- `dst` — Complex bins in ZYX order with X length floor(W/2) + 1.

#### `Plan::forward_real_destructive_into`

```rust
pub fn forward_real_destructive_into(
    &self,
    src: &mut [f32],
    work: &mut [Complex32],
    dst: &mut [Complex32],
) -> Result<(), ImageError>
```

Transform a disposable real image into a separate packed spectrum without a row copy.

**Arguments**

- `src` — Exclusive real image of the planned shape. Its contents are unspecified after execution. Use `Self::forward_real_into` to preserve them.
- `work` — At least `Self::forward_work_len` complex scratch elements.
- `dst` — Packed complex spectrum with X length floor(W/2) + 1.

#### `Plan::inverse_real_into`

```rust
pub fn inverse_real_into(
    &self,
    src: &[Complex32],
    spectrum: &mut [Complex32],
    work: &mut [Complex32],
    dst: &mut [f32],
) -> Result<(), ImageError>
```

Reconstruct a real image from its packed spectrum. Preserve the input using a separate writable packed spectrum. Supply at least src.len() complex values in spectrum in addition to `Self::inverse_work_len`.

**Arguments**

- `src` — Borrowed spectrum in unshifted frequency order.
- `spectrum` — Temporary packed spectrum with at least as many complex elements as the input.
- `work` — At least `Self::inverse_work_len` complex scratch elements.
- `dst` — Spatial samples at the original width, including odd widths.

#### `Plan::inverse_real_destructive_into`

```rust
pub fn inverse_real_destructive_into(
    &self,
    src: &mut [Complex32],
    work: &mut [Complex32],
    dst: &mut [f32],
) -> Result<(), ImageError>
```

Reconstruct a real image in `dst` using the packed spectrum in `src` as workspace.

The intermediate results overwrite the spectrum. The normalized real output goes into a separate buffer. Use `Self::inverse_real_into` to preserve the spectrum with an additional caller-owned buffer.

**Arguments**

- `src` — Writable packed spectrum. Its contents are unspecified after execution.
- `work` — At least `Self::inverse_work_len` complex scratch elements.
- `dst` — Spatial samples at the original width, including odd widths.

#### `Plan::forward_into`

```rust
pub fn forward_into(
    &self,
    src: &[Complex32],
    work: &mut [Complex32],
    dst: &mut [Complex32],
) -> Result<(), ImageError>
```

Compute the unscaled Fourier transform of a complex volume, preserving the input.

**Arguments**

- `src` — Complex samples of the planned shape.
- `work` — At least `Self::forward_work_len` complex scratch elements.
- `dst` — Separate full spectrum of the same shape.

#### `Plan::inverse_into`

```rust
pub fn inverse_into(
    &self,
    src: &[Complex32],
    work: &mut [Complex32],
    dst: &mut [Complex32],
) -> Result<(), ImageError>
```

Reconstruct a complex volume from a full spectrum, dividing by the sample count.

**Arguments**

- `src` — Unshifted spectrum of the planned shape, preserved on return.
- `work` — At least `Self::inverse_work_len` complex scratch elements.
- `dst` — Separate complex image of the same shape.

#### `Plan::forward_in_place`

```rust
pub fn forward_in_place(
    &self,
    data: &mut [Complex32],
    work: &mut [Complex32],
) -> Result<(), ImageError>
```

Replace a complex volume or interleaved 1D batch with its unscaled Fourier transform.

**Arguments**

- `data` — All complex samples in the planned layout.
- `work` — At least `Self::forward_work_len` complex scratch elements.

#### `Plan::inverse_in_place`

```rust
pub fn inverse_in_place(
    &self,
    data: &mut [Complex32],
    work: &mut [Complex32],
) -> Result<(), ImageError>
```

Replace a full complex spectrum or interleaved 1D batch with its normalized inverse.

**Arguments**

- `data` — All complex bins in the planned layout.
- `work` — At least `Self::inverse_work_len` complex scratch elements.

### `fft::shift_into`

```rust
pub fn shift_into(
    src: View<'_, Complex32, 3>,
    dst: ViewMut<'_, Complex32, 3>,
) -> Result<(), ImageError>
```

Shift each frequency axis into a separate destination. Both views must be contiguous, start at the origin and have matching extents.

**Arguments**

- `src` — Borrowed samples in contiguous row-major order.
- `dst` — Separate storage of the matching logical size.

### FFT for streaming

- [Plan::complex_1d](#plancomplex_1d) · [Plan::forward_1d_in_place](#planforward_1d_in_place) · [Plan::inverse_1d_in_place](#planinverse_1d_in_place)

#### `Plan::complex_1d`

```rust
pub fn complex_1d(length: usize) -> Result<Self, ImageError>
```

Prepare a one-dimensional Fourier transform for batches of equal-length signals. The number of signals can vary between calls to `Self::forward_1d_in_place` and `Self::inverse_1d_in_place`.

**Arguments**

- `length` — Positive number of samples along the transformed axis.

#### `Plan::forward_1d_in_place`

```rust
pub fn forward_1d_in_place<T: AsMut<[Complex32]>>(
    &self,
    blocks: &mut [T],
    batch_size: usize,
    work: &mut [Complex32],
) -> Result<(), ImageError>
```

Transform a batch of independent signals along one complete axis.

Sample `t` of signal `b` is at `t * batch_size + b` in the logical concatenation of the blocks. Each block contains one or more complete sample positions. For a Z transform, pass one or more planes per block and the number of complex values per plane as `batch_size`.

**Arguments**

- `blocks` — Exclusive consecutive blocks. Each contains whole sample positions across the batch.
- `batch_size` — Number of independent signals at each position along the transformed axis.
- `work` — At least `Self::forward_work_len` complex scratch elements.

#### `Plan::inverse_1d_in_place`

```rust
pub fn inverse_1d_in_place<T: AsMut<[Complex32]>>(
    &self,
    blocks: &mut [T],
    batch_size: usize,
    work: &mut [Complex32],
) -> Result<(), ImageError>
```

Invert a batch of complex spectra, dividing each signal by its length.

**Arguments**

- `blocks` — Consecutive blocks in the layout of `Self::forward_1d_in_place`.
- `batch_size` — Number of independent signals at each position along the axis.
- `work` — At least `Self::inverse_work_len` complex scratch elements.

## intensity

- [Arithmetic](#intensityarithmetic) · [arithmetic_into](#intensityarithmetic_into) · [cast_into](#intensitycast_into) · [clamp_extended_into](#intensityclamp_extended_into)
- [compare_into](#intensitycompare_into) · [equalize_bins_into](#intensityequalize_bins_into) · [equalize_dense_into](#intensityequalize_dense_into) · [equalize_keys_into](#intensityequalize_keys_into)
- [equalize_prepared_dense_into](#intensityequalize_prepared_dense_into) · [Logic](#intensitylogic) · [logic_into](#intensitylogic_into) · [mask_into](#intensitymask_into)
- [not_into](#intensitynot_into) · [Operand](#intensityoperand) · [prepare_equalization](#intensityprepare_equalization) · [range_into](#intensityrange_into)
- [saturating_cast_into](#intensitysaturating_cast_into) · [SaturatingFrom](#intensitysaturatingfrom) · [SparseKey](#intensitysparsekey) · [stretch_into](#intensitystretch_into)
- [Unary](#intensityunary) · [unary_into](#intensityunary_into)

### `intensity::Arithmetic`

```rust
pub enum Arithmetic {
    Add,
    Subtract,
    Multiply,
    Divide,
    DivideIeee,
    MinimumRight,
    MaximumRight,
    Minimum,
    Maximum,
}
```

Elementwise Float32 operation in operand order.

- `Add` — Sum both operands.
- `Subtract` — Subtract the right operand from the left.
- `Multiply` — Multiply both operands.
- `Divide` — Divide with denominator validation.
- `DivideIeee` — IEEE division, including zero divisors. Divide retains checked behavior.
- `MinimumRight` — Strict comparison, taking the right operand on ties and unordered pairs.
- `MaximumRight` — Choose the left operand only when strictly greater.
- `Minimum` — Select the least sample in the footprint.
- `Maximum` — Select the greatest sample in the footprint.

### `intensity::arithmetic_into`

```rust
pub fn arithmetic_into(
    a: Operand<'_>,
    b: Operand<'_>,
    op: Arithmetic,
    out: &mut [f32],
) -> Result<(), ImageError>
```

Apply a binary operation without materializing broadcast operands.

**Arguments**

- `a` — Left operand, either one scalar or an aligned slice.
- `b` — Right operand, either one scalar or an aligned slice.
- `op` — Operation to apply in operand order.
- `out` — Writable result storage with one element per active input position.

### `intensity::cast_into`

```rust
pub fn cast_into<T: Copy, U: From<T>>(
    a: &[T],
    out: &mut [U],
) -> Result<(), ImageError>
```

Convert each sample using the destination’s From implementation.

**Arguments**

- `a` — First operand in sample order.
- `out` — Writable result storage with one element per active input position.

### `intensity::clamp_extended_into`

```rust
pub fn clamp_extended_into(
    src: &[f32],
    lo: f32,
    hi: f32,
    dst: &mut [f32],
) -> Result<(), ImageError>
```

Limit each intensity by applying the lower bound first and the upper bound last. A NaN in any operand propagates even when the bounds are reversed.

**Arguments**

- `src` — Active input samples in logical order, excluding unused capacity.
- `lo` — Lower intensity bound.
- `hi` — Upper intensity bound.
- `dst` — Writable result storage with one element per active input position.

### `intensity::compare_into`

```rust
pub fn compare_into<T: PartialOrd>(
    a: &[T],
    b: &[T],
    comparison: Comparison,
    out: &mut [u8],
) -> Result<(), ImageError>
```

Compare equal-length inputs and write byte 1 for true and 0 for false.

**Arguments**

- `a` — First operand in sample order.
- `b` — Second operand in sample order.
- `comparison` — Compare each sample of `a` with its counterpart in `b` using `Comparison`.
- `out` — Writable result storage with one element per active input position.

### `intensity::equalize_bins_into`

```rust
pub fn equalize_bins_into<T: Scalar>(
    src: &[T],
    edges: &[f64],
    counts: &[u64],
    prefix: &[u64],
    rank: &mut [u64],
    dst: &mut [T],
) -> Result<(), ImageError>
```

Equalize image intensities using bins defined by their left edges and caller-owned occurrence ranks.

**Arguments**

- `src` — Active input samples in logical order, excluding unused capacity.
- `edges` — Increasing left edges in input intensity units.
- `counts` — Bin populations in increasing coordinate order, including empty bins.
- `prefix` — Cumulative counts starting at zero, with one more entry than bins.
- `rank` — One mutable occurrence counter per bin. Preserve across successive spans and restart for each new sweep.
- `dst` — Writable result storage with one element per active input position.

### `intensity::equalize_dense_into`

```rust
pub fn equalize_dense_into<T: DenseSample>(
    src: &[T],
    counts: &[u64],
    prefix: &[u64],
    rank: &mut [u64],
    dst: &mut [T],
) -> Result<(), ImageError>
```

Equalize image intensities using a histogram with one bin per possible input value. Preserve ranks across spans in logical order.

**Arguments**

- `src` — Active input samples in logical order, excluding unused capacity.
- `counts` — Bin populations in increasing coordinate order, including empty bins.
- `prefix` — Cumulative counts starting at zero, with one more entry than bins.
- `rank` — One mutable occurrence counter per bin. Preserve across successive spans and restart for each new sweep.
- `dst` — Writable result storage with one element per active input position.

### `intensity::equalize_keys_into`

```rust
pub fn equalize_keys_into<T: SparseKey>(
    src: &[T],
    keys: &[T],
    counts: &[u64],
    prefix: &[u64],
    rank: &mut [u64],
    dst: &mut [T],
) -> Result<(), ImageError>
```

Equalize image intensities using a sparse histogram, interpolating between sorted keys. For Int64 and UInt64 use exact integer keys and rational masses, with one nearest-even rounding at the final destination.

**Arguments**

- `src` — Active input samples in logical order, excluding unused capacity.
- `keys` — Strictly increasing coordinates, one per count.
- `counts` — Bin populations in increasing coordinate order, including empty bins.
- `prefix` — Cumulative counts starting at zero, with one more entry than bins.
- `rank` — One mutable occurrence counter per bin. Preserve across successive spans and restart for each new sweep.
- `dst` — Writable result storage with one element per active input position.

### `intensity::equalize_prepared_dense_into`

```rust
pub fn equalize_prepared_dense_into<T: DenseSample>(
    src: &[T],
    prefix: &[u64],
    rank: &mut [u64],
    dst: &mut [T],
) -> Result<(), ImageError>
```

Equalize the next input slice in O(samples) using the cumulative counts from `prepare_equalization`. Keep the prefix immutable, preserving rank in stream order. Only visited bins are checked. On error discard the destination and advancing ranks.

**Arguments**

- `src` — Active input samples in logical order, excluding unused capacity.
- `prefix` — Cumulative counts starting at zero, with one more entry than bins.
- `rank` — One mutable occurrence counter per bin. Preserve across successive spans and restart for each new sweep.
- `dst` — Writable result storage with one element per active input position.

### `intensity::Logic`

```rust
pub enum Logic {
    And,
    Or,
    Xor,
    Difference,
}
```

Bitwise byte operations and directional mask difference.

- `And` — Bitwise intersection.
- `Or` — Bitwise union.
- `Xor` — Bitwise exclusive or.
- `Difference` — One for a nonzero left sample and a zero right sample.

### `intensity::logic_into`

```rust
pub fn logic_into(
    a: &[u8],
    b: &[u8],
    op: Logic,
    out: &mut [u8],
) -> Result<(), ImageError>
```

Apply the selected bitwise operation to each pair of input bytes and write a separate output slice.

**Arguments**

- `a` — First operand in sample order.
- `b` — Second operand in sample order.
- `op` — Operation to apply in operand order.
- `out` — Writable result storage with one element per active input position.

### `intensity::mask_into`

```rust
pub fn mask_into<T: Copy>(
    a: &[T],
    mask: &[u8],
    outside: T,
    out: &mut [T],
) -> Result<(), ImageError>
```

Select the input where the mask is nonzero and the outside value elsewhere.

**Arguments**

- `a` — First operand in sample order.
- `mask` — One mask value per sample. Nonzero selects foreground.
- `outside` — Replacement value where the mask is false.
- `out` — Writable result storage with one element per active input position.

### `intensity::not_into`

```rust
pub fn not_into(a: &[u8], out: &mut [u8]) -> Result<(), ImageError>
```

Write 1 where the input byte is zero and 0 elsewhere.

**Arguments**

- `a` — First operand in sample order.
- `out` — Writable result storage with one element per active input position.

### `intensity::Operand`

```rust
pub enum Operand<'a> {
    Samples(&'a [f32]),
    Scalar(f32),
}
```

Per-sample or broadcast input to a pointwise Float32 operation.

- `Samples` — Borrow one value per output sample.
- `Scalar` — Reuse a single value at every position.

### `intensity::prepare_equalization`

```rust
pub fn prepare_equalization(
    counts: &[u64],
    prefix: &mut [u64],
    rank: &mut [u64],
) -> Result<(), ImageError>
```

Prepare a histogram for repeated equalization by writing `counts.len() + 1` cumulative counts and resetting one occurrence rank per bin.

**Arguments**

- `counts` — Bin populations in increasing coordinate order, including empty bins.
- `prefix` — Writable counts.len() + 1 entries. Entry zero is initialized to zero.
- `rank` — One counter per bin, reset to zero.

### `intensity::range_into`

```rust
pub fn range_into(
    a: &[f32],
    [lo, hi]: [f32; 2],
    out: &mut [u8],
) -> Result<(), ImageError>
```

Write 1 for values in the closed interval and 0 otherwise.

**Arguments**

- `a` — First operand in sample order.
- `[lo, hi]` — Lower and upper input limits, in increasing order.
- `out` — Writable result storage with one element per active input position.

### `intensity::saturating_cast_into`

```rust
pub fn saturating_cast_into<T: Copy, U: SaturatingFrom<T>>(
    src: &[T],
    dst: &mut [U],
) -> Result<(), ImageError>
```

Convert samples with saturation and nearest-even rounding for integer destinations.

**Arguments**

- `src` — Active input samples in logical order, excluding unused capacity.
- `dst` — Writable result storage with one element per active input position.

### `intensity::SaturatingFrom`

```rust
pub trait SaturatingFrom<T> {
    // Required method
    fn saturated(x: T) -> Self;
}
```

Conversion between numeric pixel types, selected at compile time.

#### `SaturatingFrom::saturated`

```rust
fn saturated(x: T) -> Self
```

Convert one pixel using the destination’s saturation rules.

### `intensity::SparseKey`

```rust
pub trait SparseKey: Copy { }
```

Sparse model keys with a type-specific interpolation and rounding rule.

### `intensity::stretch_into`

```rust
pub fn stretch_into<S, D>(
    src: &[S],
    [lo, hi]: [f64; 2],
    [start, end]: [f64; 2],
    dst: &mut [D],
) -> Result<(), ImageError>
where
    S: Scalar,
    D: Scalar,
```

Map intensities from an input window to an output range and convert to the destination type in one pass without scratch storage.

Clamp outside the increasing input interval. Output endpoints may be reversed. Use Float64 if either type is u32, i32 or f64, otherwise Float32. Round integer outputs to nearest even and saturate (NaN maps to zero). Invalid ranges and unequal lengths leave the output untouched.

**Arguments**

- `src` — Active input samples in logical order, excluding unused capacity.
- `[lo, hi]` — Input window in source units. Values outside the window clip to the corresponding endpoint.
- `[start, end]` — Output endpoints. A decreasing pair reverses contrast.
- `dst` — Writable result storage with one element per active input position.

```rust
use chunkprocessing::intensity::stretch_into;
let mut pixels = [0u8; 3];
stretch_into(&[0u16, 2048, 4096], [0., 4096.], [0., 255.], &mut pixels)?;
assert_eq!(pixels, [0, 128, 255]);
```

### `intensity::Unary`

```rust
pub enum Unary {
    Abs,
    Log,
    Sqrt,
    Square,
    ShiftScale(f32, f32),
    Invert(f32),
    Clamp(f32, f32),
    ClampIeee(f32, f32),
}
```

Single-input pointwise Float32 transform.

- `Abs` — Absolute value.
- `Log` — Natural logarithm.
- `Sqrt` — Square root.
- `Square` — Multiply the sample by itself.
- `ShiftScale` — Add the first parameter and multiply by the second.
- `Invert` — Subtract each sample from the supplied maximum.
- `Clamp` — Limit values to the ordered lower and upper bounds.
- `ClampIeee` — Propagate NaN and order -0 before +0 when choosing bounds.

### `intensity::unary_into`

```rust
pub fn unary_into(
    a: &[f32],
    op: Unary,
    out: &mut [f32],
) -> Result<(), ImageError>
```

Apply a single transform to each input sample.

**Arguments**

- `a` — First operand in sample order.
- `op` — Operation to apply in operand order.
- `out` — Writable result storage with one element per active input position.

## keypoints

**Whole images and shared types** · [Streaming](#keypoints-for-streaming)

- [hessian_response3_into](#keypointshessian_response3_into) · [HessianResponse](#keypointshessianresponse) · [tensor_response3_into](#keypointstensor_response3_into) · [TensorResponse](#keypointstensorresponse)

### `keypoints::hessian_response3_into`

```rust
pub fn hessian_response3_into(
    src: SymmetricMatrix3<&[f32]>,
    kind: HessianResponse,
    sigma: f64,
    dst: &mut [f32],
) -> Result<(), ImageError>
```

Score each voxel for a blob, tube or sheet using the six independent entries of its Hessian.

**Arguments**

- `src` — Six aligned upper-triangular component slices in XX, XY, XZ, YY, YZ, ZZ order.
- `kind` — Formula for reducing each symmetric matrix to a scalar response.
- `sigma` — Detector scale in samples used for sixth-power normalization.
- `dst` — One response per input matrix.

### `keypoints::HessianResponse`

```rust
pub enum HessianResponse {
    Blob,
    Tube,
    Sheet,
}
```

Scale-normalized score from a symmetric Hessian.

- `Blob` — Absolute determinant.
- `Tube` — Product of the two smaller absolute eigenvalues divided by the stabilized largest.
- `Sheet` — Product of the largest and smallest absolute eigenvalues divided by the stabilized middle.

### `keypoints::tensor_response3_into`

```rust
pub fn tensor_response3_into(
    src: SymmetricMatrix3<&[f32]>,
    kind: TensorResponse,
    dst: &mut [f32],
) -> Result<(), ImageError>
```

Compute a Harris or Förstner corner score at each voxel from the six components of its structure tensor.

**Arguments**

- `src` — Six aligned upper-triangular component slices in XX, XY, XZ, YY, YZ, ZZ order.
- `kind` — Formula for reducing each symmetric matrix to a scalar response.
- `dst` — One response per input matrix.

### `keypoints::TensorResponse`

```rust
pub enum TensorResponse {
    Harris(f32),
    Forstner,
}
```

Corner response from a symmetric structure tensor.

- `Harris` — Determinant minus the supplied coefficient times the cubed trace.
- `Forstner` — Determinant divided by trace above the trace cutoff.

### Keypoints for streaming

- [strict_maxima_plane_into](#keypointsstrict_maxima_plane_into) · [strict_scale_extrema_plane_into](#keypointsstrict_scale_extrema_plane_into)

#### `keypoints::strict_maxima_plane_into`

```rust
pub fn strict_maxima_plane_into(
    planes: [&[f32]; 3],
    shape: Shape<2>,
    threshold: f64,
    indices: &mut [i32],
) -> Result<usize, ImageError>
```

Find peaks in the center response plane that meet the threshold and exceed all 26 neighbors. Return the number of interior XY offsets written.

**Arguments**

- `planes` — Previous, center and next response planes in Z order. Supply real neighbors.
- `shape` — Common YX dimensions of every response plane.
- `threshold` — Inclusive cutoff. NaN selects nothing. Ties with neighbors are rejected.
- `indices` — Writable row-major XY offsets. Reserve one per interior pixel and read only the returned prefix.

#### `keypoints::strict_scale_extrema_plane_into`

```rust
pub fn strict_scale_extrema_plane_into(
    lower: Option<[&[f32]; 3]>,
    current: [&[f32]; 3],
    upper: Option<[&[f32]; 3]>,
    shape: Shape<2>,
    contrast: f64,
    indices: &mut [i32],
) -> Result<usize, ImageError>
```

Find strict peaks and troughs across space and scale in precomputed difference images. Return the number of offsets written. Use `None` only at a scale endpoint.

**Arguments**

- `lower` — Previous scale, or None at the first scale.
- `current` — Three consecutive response planes centered on the plane being tested.
- `upper` — Next scale, or None at the final scale.
- `shape` — Common YX dimensions of every response plane.
- `contrast` — Finite nonnegative cutoff on absolute response. Supply at least one adjacent scale.
- `indices` — Writable row-major XY offsets. Reserve one per interior pixel and read only the returned prefix.

## linear_algebra

- [angle_into](#linear_algebraangle_into) · [cross_fields_into](#linear_algebracross_fields_into) · [cross_into](#linear_algebracross_into) · [dot_into](#linear_algebradot_into)
- [eigen3](#linear_algebraeigen3) · [magnitude_into](#linear_algebramagnitude_into) · [outer_product3_into](#linear_algebraouter_product3_into) · [Pca](#linear_algebrapca)
- [project_into](#linear_algebraproject_into) · [squared_magnitude_into](#linear_algebrasquared_magnitude_into) · [symmetric_eigensystem3_into](#linear_algebrasymmetric_eigensystem3_into) · [symmetric_eigenvalues3_into](#linear_algebrasymmetric_eigenvalues3_into)
- [symmetric_eigenvector3_into](#linear_algebrasymmetric_eigenvector3_into)

### `linear_algebra::angle_into`

```rust
pub fn angle_into(
    v: Vector3<&[f32]>,
    r: Vector3<f32>,
    out: &mut [f32],
) -> Result<(), ImageError>
```

Write angles to a nonzero reference in radians. A near-zero input vector gives NaN.

**Arguments**

- `v` — Three aligned component slices in XYZ order.
- `r` — One reference vector in XYZ order, shared by every position.
- `out` — Writable result storage with one element per active input position.

### `linear_algebra::cross_fields_into`

```rust
pub fn cross_fields_into<T: Copy + Mul<Output = T> + Sub<Output = T>>(
    a: Vector3<&[T]>,
    b: Vector3<&[T]>,
    dst: Vector3<&mut [T]>,
) -> Result<(), ImageError>
```

Write the right-handed cross product of two independently stored XYZ fields.

All nine spans must have the same length. Empty fields are valid. Float32 and Float64 use two separately rounded products per difference. Other Rust element types follow their own multiplication and subtraction rules. Use `cross_into` for a constant Float32 reference vector.

**Arguments**

- `a` — Left XYZ field with one equal-length slice per component.
- `b` — Right XYZ field with one equal-length slice per component.
- `dst` — Three independent result slices in XYZ order, each covering the requested samples.

```rust
use chunkprocessing::linear_algebra::cross_fields_into;
let mut dst = [[0f64; 1]; 3];
cross_fields_into([&[1.], &[0.], &[0.]], [&[0.], &[1.], &[0.]],
                  dst.each_mut().map(|d| &mut d[..]))?;
assert_eq!(dst, [[0.], [0.], [1.]]);
```

### `linear_algebra::cross_into`

```rust
pub fn cross_into(
    v: Vector3<&[f32]>,
    r: Vector3<f32>,
    out: Vector3<&mut [f32]>,
) -> Result<(), ImageError>
```

Write each input vector crossed with the reference vector in XYZ order.

**Arguments**

- `v` — Three aligned component slices in XYZ order.
- `r` — One reference vector in XYZ order, shared by every position.
- `out` — Three independent result slices in XYZ order, each covering the requested samples.

### `linear_algebra::dot_into`

```rust
pub fn dot_into(
    v: Vector3<&[f32]>,
    r: Vector3<f32>,
    out: &mut [f32],
) -> Result<(), ImageError>
```

Take the dot product of each vector with the same reference vector.

**Arguments**

- `v` — Three aligned component slices in XYZ order.
- `r` — One reference vector in XYZ order, shared by every position.
- `out` — Writable result storage with one element per active input position.

### `linear_algebra::eigen3`

```rust
pub fn eigen3(
    matrix: SymmetricMatrix3<f64>,
) -> Result<([f64; 3], [[f64; 3]; 3]), ImageError>
```

Compute eigenvalues and eigenvectors of a real symmetric three-by-three matrix.

Return eigenvalues in descending algebraic order and their corresponding unit eigenvectors as rows. The direction within a repeated eigenspace is not unique. Nonfinite entries return `ImageError::Kernel`. For many independent Float32 samples use `symmetric_eigensystem3_into`.

**Arguments**

- `matrix` — The six upper-triangular entries of one real symmetric matrix.

### `linear_algebra::magnitude_into`

```rust
pub fn magnitude_into(
    [x, y, z]: Vector3<&[f32]>,
    out: &mut [f32],
) -> Result<(), ImageError>
```

Write the Euclidean length of each vector given separate XYZ components.

**Arguments**

- `[x, y, z]` — Aligned X, Y and Z components in Cartesian order.
- `out` — Writable result storage with one element per active input position.

### `linear_algebra::outer_product3_into`

```rust
pub fn outer_product3_into(
    [gx, gy, gz]: Vector3<&[f32]>,
    dst: SymmetricMatrix3<&mut [f32]>,
) -> Result<(), ImageError>
```

Form the six independent entries of the outer product of each XYZ gradient with itself.

**Arguments**

- `[gx, gy, gz]` — Gradient components in XYZ order, one sample per position.
- `dst` — Six separate writable fields in XX, XY, XZ, YY, YZ, ZZ order.

### `linear_algebra::Pca`

```rust
pub struct Pca { /* private fields */ }
```

Running multichannel statistics for principal component analysis.

#### `Pca::new`

```rust
pub fn new(c: usize) -> Result<Self, ImageError>
```

Allocate running covariance state for the requested channel count.

**Arguments**

- `c` — Number of aligned component channels.

#### `Pca::update`

```rust
pub fn update<T: Copy + Into<f64>>(
    &mut self,
    components: &[&[T]],
) -> Result<(), ImageError>
```

Update the running covariance statistics with the next set of aligned component slices.

**Arguments**

- `components` — One equally long slice per channel, in the order used to build the model.

#### `Pca::covariance_into`

```rust
pub fn covariance_into(&self, dst: &mut [f64]) -> Result<(), ImageError>
```

Compute the covariance matrix from the accumulated samples and write it in row-major order.

**Arguments**

- `dst` — Square row-major matrix with one row per channel.

#### `Pca::solve_into`

```rust
pub fn solve_into(
    &self,
    scratch: &mut [f64],
    (values, rows): (&mut [f64], &mut [f64]),
) -> Result<(), ImageError>
```

Find the principal directions and their variances from the accumulated covariance matrix. The eigenvalues run from largest to smallest. Row `i` of the output matrix is the unit direction associated with eigenvalue `i`.

**Arguments**

- `scratch` — C squared Float64 elements for the covariance solver.
- `(values, rows)` — Space for C eigenvalues and C squared row-major eigenvector entries.

### `linear_algebra::project_into`

```rust
pub fn project_into(
    [x, y, z]: Vector3<&[f32]>,
    basis: [Vector3<f32>; 3],
    dst: Vector3<&mut [f32]>,
) -> Result<(), ImageError>
```

Multiply each XYZ vector by a three-row basis into three output slices.

**Arguments**

- `[x, y, z]` — Aligned X, Y and Z components in Cartesian order.
- `basis` — Three XYZ basis rows. The result contains one dot product per row.
- `dst` — Three independent result slices in XYZ order, each covering the requested samples.

### `linear_algebra::squared_magnitude_into`

```rust
pub fn squared_magnitude_into(
    [x, y, z]: Vector3<&[f32]>,
    out: &mut [f32],
) -> Result<(), ImageError>
```

Sum the squares of corresponding XYZ components.

**Arguments**

- `[x, y, z]` — Aligned X, Y and Z components in Cartesian order.
- `out` — Writable result storage with one element per active input position.

### `linear_algebra::symmetric_eigensystem3_into`

```rust
pub fn symmetric_eigensystem3_into(
    a: SymmetricMatrix3<&[f32]>,
    out: [&mut [f32]; 12],
) -> Result<(), ImageError>
```

Solve a batch of XX, XY, XZ, YY, YZ, ZZ matrices in Float64. Write three descending Float32 eigenvalues followed by their three unit XYZ vectors. Largest absolute component positive, XYZ tie order. Repeated roots use coordinate axes for diagonal matrices or a fixed-order Jacobi basis. Nonfinite matrices yield twelve NaNs. All spans have equal active length.

**Arguments**

- `a` — Equal-length Float32 slices in XX, XY, XZ, YY, YZ, ZZ order.
- `out` — Three descending eigenvalue slices followed by three XYZ direction triples, all of matching length.

### `linear_algebra::symmetric_eigenvalues3_into`

```rust
pub fn symmetric_eigenvalues3_into(
    a: SymmetricMatrix3<&[f32]>,
    out: [&mut [f32]; 3],
) -> Result<(), ImageError>
```

Write three descending algebraic eigenvalues per XX, XY, XZ, YY, YZ, ZZ sample. Nonfinite matrices yield NaNs locally. The six inputs and three outputs must have identical lengths. No workspace or heap allocation is needed.

**Arguments**

- `a` — Equal-length Float32 slices in XX, XY, XZ, YY, YZ, ZZ order.
- `out` — One writable slice per eigenvalue, largest first.

### `linear_algebra::symmetric_eigenvector3_into`

```rust
pub fn symmetric_eigenvector3_into(
    a: SymmetricMatrix3<&[f32]>,
    index: usize,
    out: Vector3<&mut [f32]>,
) -> Result<(), ImageError>
```

Write XYZ for the requested unit eigenvector (0 largest, 2 smallest). See `symmetric_eigensystem3_into` for ordering, signs and exceptional values.

**Arguments**

- `a` — Equal-length Float32 slices in XX, XY, XZ, YY, YZ, ZZ order.
- `index` — Direction index in descending eigenvalue order, 0 largest through 2 smallest.
- `out` — Writable X, Y and Z components of the selected unit direction.

## median

**Whole images and shared types** · [Streaming](#median-for-streaming)

- [median_into](#medianmedian_into) · [median_output_into](#medianmedian_output_into) · [median_preferred_scratch_len](#medianmedian_preferred_scratch_len) · [median_scratch_len](#medianmedian_scratch_len)
- [median_scratch_len_for](#medianmedian_scratch_len_for) · [median_with_boundary_into](#medianmedian_with_boundary_into) · [MedianOutput](#medianmedianoutput) · [MedianSample](#medianmediansample)

### `median::median_into`

```rust
pub fn median_into<T: MedianSample>(
    src: View<'_, T, 3>,
    radius: usize,
    work: &mut [T],
    dst: ViewMut<'_, T, 3>,
) -> Result<(), ImageError>
```

Replace each sample with the median of its neighborhood, using zero outside the image and skipping singleton axes.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `radius` — Half width in samples. A singleton axis always contributes only its center.
- `work` — Selection buffer of at least `median_scratch_len_for(shape, radius)?` input elements. A larger preferred buffer may enable histogram selection.
- `dst` — Writable view of the target shape, with one result per output position.

### `median::median_output_into`

```rust
pub fn median_output_into<T: MedianSample, U: MedianOutput<T>>(
    src: View<'_, T, 3>,
    radius: usize,
    boundary: Boundary,
    work: &mut [T],
    dst: ViewMut<'_, U, 3>,
) -> Result<(), ImageError>
```

Select each median in the input type and convert it once to the output type. Size scratch in input elements.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `radius` — Half width in samples. A singleton axis always contributes only its center.
- `boundary` — Extension rule at a physical image edge. Interior chunk seams require real input samples.
- `work` — Selection buffer of at least `median_scratch_len_for(shape, radius)?` input elements. A larger preferred buffer may enable histogram selection.
- `dst` — Writable view of the target shape, with one result per output position.

### `median::median_preferred_scratch_len`

```rust
pub fn median_preferred_scratch_len<T: MedianSample>(
    shape: Shape<3>,
    radius: usize,
) -> Result<usize, ImageError>
```

Return the preferred scratch length in input elements per concurrent call.

For complete packed XY planes on three nonsingleton axes, `u8` and `u16` use a selection network at radius one. At radii two and three, passing at least this length enables rolling histograms. The kernel may overwrite the preferred prefix, even if the buffer is larger. Float32 sliding selection at radii 1–3 uses only the minimum. Pass only the `minimum` to keep memory low. The result is identical for either length. Reuse scratch without clearing.

**Arguments**

- `shape` — Logical image dimensions in array order, fastest axis last.
- `radius` — Half width in samples. A singleton axis always contributes only its center.

**Errors**

Returns `ImageError::Overflow` if the support size overflows `usize`.

**Examples**

```rust
use chunkprocessing::{Shape, median, View, ViewMut};

let src: Vec<u16> = (0..125).collect();
let shape = Shape::new([5, 5, 5])?;
let input = View::new(&src, shape)?;
let mut dst = [0u16; 125];
let n = median::median_preferred_scratch_len::<u16>(input.shape(), 2)?;
let mut work = vec![0u16; n];
let output = ViewMut::new(&mut dst, shape)?;
median::median_into(input, 2, &mut work, output)?;
assert_eq!((dst[62], dst[0]), (62, 0));
```

### `median::median_scratch_len`

```rust
pub fn median_scratch_len(radius: usize) -> Result<usize, ImageError>
```

Return a conservative median scratch length for a full cube when the image shape is unknown.

**Arguments**

- `radius` — Half width along each of three axes, assuming none are singleton.

### `median::median_scratch_len_for`

```rust
pub fn median_scratch_len_for(
    shape: Shape<3>,
    radius: usize,
) -> Result<usize, ImageError>
```

Return the minimum median scratch length in input elements, `(2 * radius + 1)^k`, where `k` counts logical axes longer than one. Use the full image shape even when writing a single plane. See `median_preferred_scratch_len`.

**Arguments**

- `shape` — Logical image dimensions in array order, fastest axis last.
- `radius` — Half width in samples. A singleton axis always contributes only its center.

### `median::median_with_boundary_into`

```rust
pub fn median_with_boundary_into<T: MedianSample>(
    src: View<'_, T, 3>,
    radius: usize,
    boundary: Boundary,
    work: &mut [T],
    dst: ViewMut<'_, T, 3>,
) -> Result<(), ImageError>
```

Filter the image by the exact neighborhood median using the chosen boundary rule and caller-provided scratch.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `radius` — Half width in samples. A singleton axis always contributes only its center.
- `boundary` — Extension rule at a physical image edge. Interior chunk seams require real input samples.
- `work` — Selection buffer of at least `median_scratch_len_for(shape, radius)?` input elements. A larger preferred buffer may enable histogram selection.
- `dst` — Writable view of the target shape, with one result per output position.

### `median::MedianOutput`

```rust
pub trait MedianOutput<T>: Sized {
    // Required methods
    fn store(v: T) -> Self;
    fn identity(src: &[T], dst: &mut [Self]);
}
```

Convert the selected vote only. Identity preserves mask canonicalization.

#### `MedianOutput::store`

```rust
fn store(v: T) -> Self
```

Convert the selected vote to destination precision.

#### `MedianOutput::identity`

```rust
fn identity(src: &[T], dst: &mut [Self])
```

Write the radius-zero result, converting each selected sample once.

### `median::MedianSample`

```rust
pub trait MedianSample: Copy + Default {
    // Required method
    fn select_middle(cube: &mut [Self]) -> Self;

    // Provided method
    fn copy_identity(src: &[Self], dst: &mut [Self]) { ... }
}
```

A zero default and an in-place order statistic for a nonempty odd cube. Floating-point samples use total order, including signed zeros and NaNs.

#### `MedianSample::select_middle`

```rust
fn select_middle(cube: &mut [Self]) -> Self
```

Partition the votes in place and return the middle order statistic.

#### `MedianSample::copy_identity`

```rust
fn copy_identity(src: &[Self], dst: &mut [Self])
```

Copy a radius-zero result into a same-type destination.

### Median for streaming

- [median_output_windowed_into](#medianmedian_output_windowed_into) · [median_plane_into](#medianmedian_plane_into) · [median_windowed_into](#medianmedian_windowed_into) · [median_with_boundary_windowed_into](#medianmedian_with_boundary_windowed_into)

#### `median::median_output_windowed_into`

```rust
pub fn median_output_windowed_into<T: MedianSample, U: MedianOutput<T>>(
    src: Window<'_, T, 3>,
    radius: usize,
    boundary: Boundary,
    scratch: &mut [T],
    dst: ViewMut<'_, U, 3>,
) -> Result<(), ImageError>
```

Select each median in the input type and convert once. Use `median_scratch_len_for` or `median_preferred_scratch_len`.

**Arguments**

- `src` — Logical source with all interior neighbors required for the destination region.
- `radius` — Half width in samples. A singleton axis always contributes only its center.
- `boundary` — Extension rule at a physical image edge. Interior chunk seams require real input samples.
- `scratch` — Selection buffer of at least `median_scratch_len_for(shape, radius)?` input elements. A larger preferred buffer may enable histogram selection.
- `dst` — Output view defining the requested global region.

#### `median::median_plane_into`

```rust
pub fn median_plane_into<T: MedianSample>(
    src: PlaneWindow<'_, T, impl AsRef<[T]>>,
    z: usize,
    radius: usize,
    scratch: &mut [T],
    dst: ViewMut<'_, T, 2>,
) -> Result<(), ImageError>
```

Filter one XY plane by the median of its spatial neighborhoods, using zero beyond the volume. Cover at least the clipped Z interval in ascending order, with `height * width` samples per plane. Use the global shape and Z coordinate even with independently allocated inputs. No state persists across output planes. The source can be a checked descriptor table of arbitrary feasible depth. Pass only the active scratch prefix. A buffer at least as large as `median_preferred_scratch_len` permits using that entire prefix. Pass a complete, contiguous zero-origin YX destination for the chosen Z.

**Arguments**

- `src` — Borrowed planes covering the clipped support at z.
- `z` — Global zero-based index of the output plane.
- `radius` — Half width in samples. A singleton axis always contributes only its center.
- `scratch` — Selection buffer of at least `median_scratch_len_for(shape, radius)?` input elements. A larger preferred buffer may enable histogram selection.
- `dst` — Writable view of the target shape, with one result per output position.

#### `median::median_windowed_into`

```rust
pub fn median_windowed_into<T: MedianSample>(
    src: Window<'_, T, 3>,
    radius: usize,
    scratch: &mut [T],
    dst: ViewMut<'_, T, 3>,
) -> Result<(), ImageError>
```

Select the middle sample of each joint neighborhood with zero exterior.

A singleton domain axis contributes one position. Exterior zeros count as votes. Floating samples use total order. For half-sample reflection use `median_with_boundary_windowed_into`. Supply the clipped halo and at least `median_scratch_len_for` elements. See `median_preferred_scratch_len` for optional histogram workspace.

**Arguments**

- `src` — Logical source with all interior neighbors required for the destination region.
- `radius` — Half width in samples. A singleton axis always contributes only its center.
- `scratch` — Selection buffer of at least `median_scratch_len_for(shape, radius)?` input elements. A larger preferred buffer may enable histogram selection.
- `dst` — Output view defining the requested global region.

#### `median::median_with_boundary_windowed_into`

```rust
pub fn median_with_boundary_windowed_into<T: MedianSample>(
    src: Window<'_, T, 3>,
    radius: usize,
    boundary: Boundary,
    scratch: &mut [T],
    dst: ViewMut<'_, T, 3>,
) -> Result<(), ImageError>
```

Compute neighborhood medians in the requested region, applying the selected boundary rule only at physical edges. A global window must span any axis that wraps. For streaming, the caller can supply wrapped neighbors in local order and request only the center. Preserve singleton axes.

**Arguments**

- `src` — Logical source with all interior neighbors required for the destination region.
- `radius` — Half width in samples. A singleton axis always contributes only its center.
- `boundary` — Extension rule at a physical image edge. Interior chunk seams require real input samples.
- `scratch` — Selection buffer of at least `median_scratch_len_for(shape, radius)?` input elements. A larger preferred buffer may enable histogram selection.
- `dst` — Output view defining the requested global region.

## morphology

**Whole images and shared types** · [Streaming](#morphology-for-streaming)

- [Ball](#morphologyball) · [BinaryContrast](#morphologybinarycontrast) · [BinaryFilter](#morphologybinaryfilter) · [BinaryOp](#morphologybinaryop)
- [boxes_into](#morphologyboxes_into) · [boxes_rank_into](#morphologyboxes_rank_into) · [connected_components_into](#morphologyconnected_components_into) · [distance_scratch_for](#morphologydistance_scratch_for)
- [DistanceWorkspace](#morphologydistanceworkspace) · [Edit](#morphologyedit) · [edit_into](#morphologyedit_into) · [edt_into](#morphologyedt_into)
- [extrema_output_into](#morphologyextrema_output_into) · [GreySample](#morphologygreysample) · [Label](#morphologylabel) · [label_into](#morphologylabel_into)
- [label_workspace_len](#morphologylabel_workspace_len) · [maximum_into](#morphologymaximum_into) · [minimum_into](#morphologyminimum_into) · [Neighborhood](#morphologyneighborhood)
- [Operation](#morphologyoperation) · [Propagate](#morphologypropagate) · [Rectangle](#morphologyrectangle) · [signed_distance_into](#morphologysigned_distance_into)

### `morphology::Ball`

```rust
pub struct Ball { /* private fields */ }
```

A filled 3D structuring element with zero exterior. Use `Self::xy` to process each XY slice independently. Reuse across pixel types.

```rust
use chunkprocessing::{Shape, Ball, View, ViewMut};
let ball = Ball::new(1)?.xy();
let shape = Shape::new([1, 2, 3])?;
let src = View::new(&[0u8, 1, 0, 0, 0, 0], shape)?;
let mut out = [0; 6];
ball.dilate(src, &mut [], ViewMut::new(&mut out, shape)?)?;
assert_eq!(out, [1, 1, 1, 0, 1, 0]);
```

**Streaming methods** · [`Ball::decompose`](#balldecompose) · [`Ball::passes`](#ballpasses) · [`Ball::branches`](#ballbranches)

#### `Ball::new`

```rust
pub fn new(radius: u32) -> Result<Self, ImageError>
```

Create a filled Euclidean ball for morphological filtering with an integer radius from 0 through 32.

**Arguments**

- `radius` — Ball radius in pixels, from zero through 32.

#### `Ball::approximate`

```rust
pub fn approximate(self) -> Self
```

Select the directional approximation for this radius and axes. Even lines have a half-sample anchor. Erosion and dilation use opposite offsets. Query workspace on the returned value.

#### `Ball::xy`

```rust
pub fn xy(self) -> Self
```

Restrict operations to XY, projecting the directional approximation.

#### `Ball::packed_workspace_len`

```rust
pub fn packed_workspace_len(
    self,
    filter: BinaryFilter,
    shape: Shape<3>,
) -> Result<usize, ImageError>
```

Return the number of `u64` scratch elements needed to filter a packed mask with `Self::apply_packed`.

**Arguments**

- `filter` — Binary operation, including the order of its erosion and dilation passes.
- `shape` — Logical image dimensions in array order, fastest axis last.

#### `Ball::apply_packed`

```rust
pub fn apply_packed(
    self,
    src: BinaryView<'_, 3>,
    filter: BinaryFilter,
    scratch: &mut [u64],
    dst: BinaryViewMut<'_, 3>,
) -> Result<(), ImageError>
```

Filter a packed binary volume with this ball without expanding it to a byte mask. Both views must use packed `u64` storage and agree on every pixel extent. Mismatched layouts return `ImageError::Layout` and insufficient scratch returns `ImageError::Workspace` before any writes. For streaming use `Self::passes` and `BallPass::apply`.

**Arguments**

- `src` — Packed UInt64 rows with low X in the low bits and zero high padding.
- `filter` — Binary operation, including the order of its erosion and dilation passes.
- `scratch` — Separate `u64` buffer sized by `Self::packed_workspace_len`. Identity needs no scratch.
- `dst` — Packed volume with the same logical shape as `src`.

#### `Ball::minimum`

```rust
pub fn minimum<T: GreySample>(
    &self,
    src: View<'_, T, 3>,
    work: &mut [T],
    dst: ViewMut<'_, T, 3>,
) -> Result<(), ImageError>
```

Replace each sample with the lowest value in its neighborhood.

Use `Operation::Minimum` when calculating workspace for the complete image.

**Arguments**

- `src` — Complete image in ZYX order.
- `work` — Scratch elements from `required_workspace` for this operation and shape.
- `dst` — Writable image with the same shape as `src`.

#### `Ball::maximum`

```rust
pub fn maximum<T: GreySample>(
    &self,
    src: View<'_, T, 3>,
    work: &mut [T],
    dst: ViewMut<'_, T, 3>,
) -> Result<(), ImageError>
```

Replace each sample with the highest value in its neighborhood.

Use `Operation::Maximum` when calculating workspace for the complete image.

**Arguments**

- `src` — Complete image in ZYX order.
- `work` — Scratch elements from `required_workspace` for this operation and shape.
- `dst` — Writable image with the same shape as `src`.

#### `Ball::erode`

```rust
pub fn erode<T: GreySample>(
    &self,
    src: View<'_, T, 3>,
    work: &mut [T],
    dst: ViewMut<'_, T, 3>,
) -> Result<(), ImageError>
```

Shrink bright regions by taking the minimum over the structuring element.

Use `Operation::Minimum` when calculating workspace for the complete image.

**Arguments**

- `src` — Complete image in ZYX order.
- `work` — Scratch elements from `required_workspace` for this operation and shape.
- `dst` — Writable image with the same shape as `src`.

#### `Ball::dilate`

```rust
pub fn dilate<T: GreySample>(
    &self,
    src: View<'_, T, 3>,
    work: &mut [T],
    dst: ViewMut<'_, T, 3>,
) -> Result<(), ImageError>
```

Expand bright regions by taking the maximum over the reflected structuring element.

Use `Operation::Dilation` when calculating workspace for the complete image.

**Arguments**

- `src` — Complete image in ZYX order.
- `work` — Scratch elements from `required_workspace` for this operation and shape.
- `dst` — Writable image with the same shape as `src`.

#### `Ball::open`

```rust
pub fn open<T: GreySample>(
    &self,
    src: View<'_, T, 3>,
    work: &mut [T],
    dst: ViewMut<'_, T, 3>,
) -> Result<(), ImageError>
```

Remove small bright features by eroding the image and then dilating it.

Use `Operation::Opening` when calculating workspace for the complete image.

**Arguments**

- `src` — Complete image in ZYX order.
- `work` — Scratch elements from `required_workspace` for this operation and shape.
- `dst` — Writable image with the same shape as `src`.

#### `Ball::close`

```rust
pub fn close<T: GreySample>(
    &self,
    src: View<'_, T, 3>,
    work: &mut [T],
    dst: ViewMut<'_, T, 3>,
) -> Result<(), ImageError>
```

Fill small dark gaps by dilating the image and then eroding it.

Use `Operation::Closing` when calculating workspace for the complete image.

**Arguments**

- `src` — Complete image in ZYX order.
- `work` — Scratch elements from `required_workspace` for this operation and shape.
- `dst` — Writable image with the same shape as `src`.

#### `Ball::white_tophat`

```rust
pub fn white_tophat<T: GreySample>(
    &self,
    src: View<'_, T, 3>,
    work: &mut [T],
    dst: ViewMut<'_, T, 3>,
) -> Result<(), ImageError>
```

Isolate small bright features by subtracting the opening from the input.

Use `Operation::WhiteTophat` when calculating workspace for the complete image.

**Arguments**

- `src` — Complete image in ZYX order.
- `work` — Scratch elements from `required_workspace` for this operation and shape.
- `dst` — Writable image with the same shape as `src`.

#### `Ball::black_tophat`

```rust
pub fn black_tophat<T: GreySample>(
    &self,
    src: View<'_, T, 3>,
    work: &mut [T],
    dst: ViewMut<'_, T, 3>,
) -> Result<(), ImageError>
```

Isolate small dark features by subtracting the input from the closing.

Use `Operation::BlackTophat` when calculating workspace for the complete image.

**Arguments**

- `src` — Complete image in ZYX order.
- `work` — Scratch elements from `required_workspace` for this operation and shape.
- `dst` — Writable image with the same shape as `src`.

#### `Ball::required_workspace`

```rust
pub fn required_workspace(
    &self,
    op: Operation,
    shape: Shape<3>,
) -> Result<usize, ImageError>
```

Return the number of scratch elements needed to filter an image with this ball. Multiple passes alternate between the destination and one borrowed work volume.

**Arguments**

- `op` — Requested rank or morphology operation.
- `shape` — Logical image dimensions in array order, fastest axis last.

#### `Ball::apply`

```rust
pub fn apply<T: GreySample>(
    &self,
    src: View<'_, T, 3>,
    op: Operation,
    work: &mut [T],
    dst: ViewMut<'_, T, 3>,
) -> Result<(), ImageError>
```

Apply the selected morphological filter to a dense volume using this ball and zero exterior at every pass. Maximum uses the erosion offsets. Dilation reflects them.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `op` — Requested rank or morphology operation.
- `work` — Exclusive element storage sized by required_workspace for this operation and shape. Reuse after the call returns.
- `dst` — Writable view of the target shape, with one result per output position.

### `morphology::BinaryContrast`

```rust
pub enum BinaryContrast {
    WhiteTopHat,
    BlackTopHat,
    Gradient,
    Contour,
}
```

Pair of binary branches combined by mask difference.

- `WhiteTopHat` — Original foreground minus its opening.
- `BlackTopHat` — Closing minus the original foreground.
- `Gradient` — Dilation minus erosion.
- `Contour` — Foreground remaining after subtracting the erosion.

### `morphology::BinaryFilter`

```rust
pub enum BinaryFilter {
    Dilate,
    Erode,
    Open,
    Close,
}
```

Binary operations on a ball.

- `Dilate` — Expand the foreground along the line.
- `Erode` — Shrink the foreground along the line.
- `Open` — Erode then dilate.
- `Close` — Dilate then erode.

### `morphology::BinaryOp`

```rust
pub enum BinaryOp {
    Dilate,
    Erode,
}
```

Operation performed by each directional line.

- `Dilate` — Expand the foreground along the line.
- `Erode` — Shrink the foreground along the line.

### `morphology::boxes_into`

```rust
pub fn boxes_into<L: Copy + TryInto<usize>>(
    labels: View<'_, L, 3>,
    starts: &mut [[usize; 3]],
    stops: &mut [[usize; 3]],
    present: &mut [u8],
) -> Result<(), ImageError>
```

Find the half-open ZYX bounding box of each positive label in a contiguous, zero-origin label view. One row per ID, with zeroed gaps.

**Arguments**

- `labels` — Label image. Zero is background. Missing positive IDs leave zeroed rows.
- `starts` — Inclusive lower coordinates for label i + 1 in row i.
- `stops` — Exclusive upper coordinates for label i + 1 in row i.
- `present` — One byte per requested label, zero for an absent object.

### `morphology::boxes_rank_into`

```rust
pub fn boxes_rank_into<L: Copy + TryInto<usize>, const D: usize>(
    labels: View<'_, L, 3>,
    starts: &mut [[usize; D]],
    stops: &mut [[usize; D]],
    present: &mut [u8],
) -> Result<(), ImageError>
```

Find the bounding box of each positive label in YX or ZYX coordinates. For YX, supply a label view of shape `[height, width, 1]`.

**Arguments**

- `labels` — Label image. Zero is background. Missing positive IDs leave zeroed rows.
- `starts` — Inclusive lower coordinates for label i + 1 in row i.
- `stops` — Exclusive upper coordinates for label i + 1 in row i.
- `present` — One byte per requested label, zero for an absent object.

### `morphology::connected_components_into`

```rust
pub fn connected_components_into(
    src: View<'_, u8, 3>,
    parents: &mut [u32],
    dst: ViewMut<'_, u32, 3>,
) -> Result<u32, ImageError>
```

Label six-connected nonzero voxels and return the number of components.

**Arguments**

- `src` — Complete mask. Zero is background and nonzero is foreground.
- `parents` — Mutable table with `label_workspace_len(shape)?` entries including background.
- `dst` — Writable view of the target shape, with one result per output position.

```rust
use chunkprocessing::{Shape, morphology, View, ViewMut};
let shape = Shape::new([1, 2, 2])?;
let src = View::new(&[1, 0, 0, 1], shape)?;
let mut labels = [0; 4];
let mut parents = [0; 3];
let n = morphology::connected_components_into(src, &mut parents, ViewMut::new(&mut labels,shape)?)?;
assert_eq!((n,labels),(2,[1,0,0,2]));
```

### `morphology::distance_scratch_for`

```rust
pub fn distance_scratch_for(
    domain: Shape<3>,
    max_output_depth: usize,
    radius: usize,
) -> Result<(usize, usize), ImageError>
```

Return the maximum lengths of the field and envelope buffers needed for signed distance calculations, both in f64 elements.

**Arguments**

- `domain` — Full physical image shape, including parts outside the borrowed region.
- `max_output_depth` — Largest number of consecutive output planes per call.
- `radius` — Positive band radius. Distances at or beyond this cutoff become NaN.

### `morphology::DistanceWorkspace`

```rust
pub struct DistanceWorkspace { /* private fields */ }
```

Owned, reusable scratch for banded signed distances on output slabs.

**Streaming methods** · [`DistanceWorkspace::signed_windowed_into`](#distanceworkspacesigned_windowed_into)

#### `DistanceWorkspace::new`

```rust
pub fn new(
    domain: Shape<3>,
    max_output_depth: usize,
    radius: usize,
) -> Result<Self, ImageError>
```

Reserve reusable banded-distance storage for the maximum output slab depth.

**Arguments**

- `domain` — Full physical image shape, including parts outside the borrowed region.
- `max_output_depth` — Largest number of consecutive output planes per call.
- `radius` — Positive band radius. Distances at or beyond this cutoff become NaN.

#### `DistanceWorkspace::signed_into`

```rust
pub fn signed_into(
    &mut self,
    src: View<'_, u8, 3>,
    dst: ViewMut<'_, f32, 3>,
) -> Result<(), ImageError>
```

Compute a whole signed distance field within the reserved output depth.

**Arguments**

- `src` — Complete mask. Zero is background and nonzero is foreground.
- `dst` — Writable view of the target shape, with one result per output position.

### `morphology::Edit`

```rust
pub enum Edit {
    RemoveSmall(u32),
    FillHoles(u32, u8),
}
```

Size-limited change to a labeled 3D mask.

- `RemoveSmall` — Clear components with at most this many samples.
- `FillHoles` — Fill enclosed background components up to the size limit with the supplied nonzero byte.

### `morphology::edit_into`

```rust
pub fn edit_into(
    src: View<'_, u8, 3>,
    edit: Edit,
    labels: &mut [u32],
    parents: &mut [u32],
    sizes: &mut [u64],
    dst: ViewMut<'_, u8, 3>,
) -> Result<(), ImageError>
```

Remove small foreground objects or fill small enclosed holes using caller-provided label, parent and size buffers.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `edit` — Remove small components or fill enclosed holes up to the inclusive size cutoff.
- `labels` — Writable label storage with one entry per pixel.
- `parents` — Mutable table with `label_workspace_len(shape)?` entries including background.
- `sizes` — Count scratch with at least `label_workspace_len(shape)?` entries.
- `dst` — Writable view of the target shape, with one result per output position.

### `morphology::edt_into`

```rust
pub fn edt_into<T: OrderedSample>(
    src: View<'_, T, 3>,
    line: &mut [[f64; 3]],
    dst: ViewMut<'_, f64, 3>,
) -> Result<(), ImageError>
```

Write the Euclidean distance to the nearest zero on a unit grid.

Both views must be contiguous, start at the origin and have equal ZYX extents. Supply one scratch triple per sample of the longest axis. The three passes reuse the destination. If every sample is foreground, distances are measured from a virtual site at `(-1, 0, 0)`.

**Arguments**

- `src` — Complete mask. Zero is background and nonzero is foreground.
- `line` — One writable Float64 triple per position along the longest axis.
- `dst` — Distance to the nearest zero sample, in pixels, for each input position.

```rust
use chunkprocessing::{Shape, morphology::edt_into, View, ViewMut};
let dims = Shape::new([1, 2, 3])?;
let mask = View::new(&[0u8, 1, 1, 1, 1, 1], dims)?;
let mut distances = [0.; 6];
edt_into(mask, &mut [[0.; 3]; 3], ViewMut::new(&mut distances, dims)?)?;
assert_eq!(distances, [0., 1., 2., 1., 2f64.sqrt(), 5f64.sqrt()]);
```

### `morphology::extrema_output_into`

```rust
pub fn extrema_output_into<const D: usize, const MIN: bool, T: OrderedSample, U: RankOutput<T>>(
    src: View<'_, T, D>,
    axes: [bool; D],
    dst: ViewMut<'_, U, D>,
) -> Result<(), ImageError>
```

Find the local minimum or maximum within one sample along each selected axis. Set `MIN` to select the minimum.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `axes` — Enable the radius-one neighborhood separately on each axis. False uses only the center coordinate.
- `dst` — Writable view of the target shape, with one result per output position.

### `morphology::GreySample`

```rust
pub trait GreySample: Scalar + MedianSample {
    const TOPHAT: bool = true;

    // Required method
    fn difference(self, other: Self) -> Self;

    // Provided methods
    fn valid_height(value: f64) -> bool { ... }
    fn structured_store(value: f64) -> Self { ... }
    fn constant(value: f64) -> Option<Self> { ... }
}
```

Scalar ordering, differences and height conversion for grayscale morphology.

#### `GreySample::TOPHAT`

```rust
const TOPHAT: bool = true
```

Whether the type supports top-hat differences.

#### `GreySample::difference`

```rust
fn difference(self, other: Self) -> Self
```

Subtract under this type’s morphology arithmetic.

#### `GreySample::valid_height`

```rust
fn valid_height(value: f64) -> bool
```

Check whether a structural height is supported.

#### `GreySample::structured_store`

```rust
fn structured_store(value: f64) -> Self
```

Convert the result of a non-flat pass to the sample type.

#### `GreySample::constant`

```rust
fn constant(value: f64) -> Option<Self>
```

Convert a constant boundary value to the sample type. Integer and mask constants must be exact.

### `morphology::Label`

```rust
pub trait Label: Copy {
    // Required methods
    fn index(self) -> usize;
    fn checked(id: usize) -> Option<Self>;
}
```

Unsigned storage for provisional and compact IDs.

#### `Label::index`

```rust
fn index(self) -> usize
```

Convert a stored label to a table index.

#### `Label::checked`

```rust
fn checked(id: usize) -> Option<Self>
```

Represent the given index if it fits in this label type.

### `morphology::label_into`

```rust
pub fn label_into<T: OrderedSample, L: Label>(
    src: View<'_, T, 3>,
    connectivity: u8,
    parents: &mut [L],
    dst: ViewMut<'_, L, 3>,
) -> Result<usize, ImageError>
```

Label nonzero voxels with connectivity 1, 2 or 3. Reserve ceil(N/2)+1 parents.

**Arguments**

- `src` — Complete mask. Zero is background and nonzero is foreground.
- `connectivity` — 1 includes faces, 2 adds edges and 3 includes all 26 neighbors.
- `parents` — Mutable table with `label_workspace_len(shape)?` entries including background.
- `dst` — Writable view of the target shape, with one result per output position.

### `morphology::label_workspace_len`

```rust
pub fn label_workspace_len(shape: Shape<3>) -> Result<usize, ImageError>
```

Return the parent entry count for a whole volume, including background.

**Arguments**

- `shape` — Logical image dimensions in array order, fastest axis last.

### `morphology::maximum_into`

```rust
pub fn maximum_into<const D: usize, T: OrderedSample>(
    src: View<'_, T, D>,
    axes: [bool; D],
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Replace each sample with the highest value within one step along the selected axes, reflecting at the edges.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `axes` — Enable the radius-one neighborhood separately on each axis. False uses only the center coordinate.
- `dst` — Writable view of the target shape, with one result per output position.

### `morphology::minimum_into`

```rust
pub fn minimum_into<const D: usize, T: OrderedSample>(
    src: View<'_, T, D>,
    axes: [bool; D],
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Replace each sample with the lowest value within one step along the selected axes, reflecting at the edges.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `axes` — Enable the radius-one neighborhood separately on each axis. False uses only the center coordinate.
- `dst` — Writable view of the target shape, with one result per output position.

### `morphology::Neighborhood`

```rust
pub struct Neighborhood<'a, T> {
    pub offsets: &'a [[i32; 3]],
    pub boundary: Boundary,
    pub cval: T,
}
```

A borrowed list of active footprint offsets and a border policy.

- `offsets` — Active displacements from the anchor in ZYX order.
- `boundary` — Border rule at the physical domain.
- `cval` — Exterior sample used by constant extension.

#### `Neighborhood::minimum`

```rust
pub fn minimum(
    &self,
    src: View<'_, T, 3>,
    work: &mut [T],
    dst: ViewMut<'_, T, 3>,
) -> Result<(), ImageError>
```

Replace each sample with the lowest value in its neighborhood.

Use `Operation::Minimum` when calculating workspace for the complete image.

**Arguments**

- `src` — Complete image in ZYX order.
- `work` — Scratch elements from `required_workspace` for this operation and shape.
- `dst` — Writable image with the same shape as `src`.

#### `Neighborhood::maximum`

```rust
pub fn maximum(
    &self,
    src: View<'_, T, 3>,
    work: &mut [T],
    dst: ViewMut<'_, T, 3>,
) -> Result<(), ImageError>
```

Replace each sample with the highest value in its neighborhood.

Use `Operation::Maximum` when calculating workspace for the complete image.

**Arguments**

- `src` — Complete image in ZYX order.
- `work` — Scratch elements from `required_workspace` for this operation and shape.
- `dst` — Writable image with the same shape as `src`.

#### `Neighborhood::erode`

```rust
pub fn erode(
    &self,
    src: View<'_, T, 3>,
    work: &mut [T],
    dst: ViewMut<'_, T, 3>,
) -> Result<(), ImageError>
```

Shrink bright regions by taking the minimum over the structuring element.

Use `Operation::Minimum` when calculating workspace for the complete image.

**Arguments**

- `src` — Complete image in ZYX order.
- `work` — Scratch elements from `required_workspace` for this operation and shape.
- `dst` — Writable image with the same shape as `src`.

#### `Neighborhood::dilate`

```rust
pub fn dilate(
    &self,
    src: View<'_, T, 3>,
    work: &mut [T],
    dst: ViewMut<'_, T, 3>,
) -> Result<(), ImageError>
```

Expand bright regions by taking the maximum over the reflected structuring element.

Use `Operation::Dilation` when calculating workspace for the complete image.

**Arguments**

- `src` — Complete image in ZYX order.
- `work` — Scratch elements from `required_workspace` for this operation and shape.
- `dst` — Writable image with the same shape as `src`.

#### `Neighborhood::open`

```rust
pub fn open(
    &self,
    src: View<'_, T, 3>,
    work: &mut [T],
    dst: ViewMut<'_, T, 3>,
) -> Result<(), ImageError>
```

Remove small bright features by eroding the image and then dilating it.

Use `Operation::Opening` when calculating workspace for the complete image.

**Arguments**

- `src` — Complete image in ZYX order.
- `work` — Scratch elements from `required_workspace` for this operation and shape.
- `dst` — Writable image with the same shape as `src`.

#### `Neighborhood::close`

```rust
pub fn close(
    &self,
    src: View<'_, T, 3>,
    work: &mut [T],
    dst: ViewMut<'_, T, 3>,
) -> Result<(), ImageError>
```

Fill small dark gaps by dilating the image and then eroding it.

Use `Operation::Closing` when calculating workspace for the complete image.

**Arguments**

- `src` — Complete image in ZYX order.
- `work` — Scratch elements from `required_workspace` for this operation and shape.
- `dst` — Writable image with the same shape as `src`.

#### `Neighborhood::white_tophat`

```rust
pub fn white_tophat(
    &self,
    src: View<'_, T, 3>,
    work: &mut [T],
    dst: ViewMut<'_, T, 3>,
) -> Result<(), ImageError>
```

Isolate small bright features by subtracting the opening from the input.

Use `Operation::WhiteTophat` when calculating workspace for the complete image.

**Arguments**

- `src` — Complete image in ZYX order.
- `work` — Scratch elements from `required_workspace` for this operation and shape.
- `dst` — Writable image with the same shape as `src`.

#### `Neighborhood::black_tophat`

```rust
pub fn black_tophat(
    &self,
    src: View<'_, T, 3>,
    work: &mut [T],
    dst: ViewMut<'_, T, 3>,
) -> Result<(), ImageError>
```

Isolate small dark features by subtracting the input from the closing.

Use `Operation::BlackTophat` when calculating workspace for the complete image.

**Arguments**

- `src` — Complete image in ZYX order.
- `work` — Scratch elements from `required_workspace` for this operation and shape.
- `dst` — Writable image with the same shape as `src`.

#### `Neighborhood::median`

```rust
pub fn median(
    &self,
    src: View<'_, T, 3>,
    work: &mut [T],
    dst: ViewMut<'_, T, 3>,
) -> Result<(), ImageError>
```

Select the median within the footprint, using the upper middle value for an even sample count.

Use `Operation::Median` when calculating workspace for the complete image.

**Arguments**

- `src` — Complete image in ZYX order.
- `work` — Scratch elements from `required_workspace` for this operation and shape.
- `dst` — Writable image with the same shape as `src`.

#### `Neighborhood::required_workspace`

```rust
pub fn required_workspace(
    &self,
    op: Operation,
    shape: Shape<3>,
) -> Result<usize, ImageError>
```

Return the number of scratch elements needed to filter an image of this shape with the selected operation.

**Arguments**

- `op` — Requested rank or morphology operation.
- `shape` — Logical image dimensions in array order, fastest axis last.

#### `Neighborhood::apply`

```rust
pub fn apply(
    &self,
    src: View<'_, T, 3>,
    op: Operation,
    work: &mut [T],
    dst: ViewMut<'_, T, 3>,
) -> Result<(), ImageError>
```

Filter the complete image with the selected neighborhood operation, writing to a separate destination and reusing caller scratch.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `op` — Requested rank or morphology operation.
- `work` — Exclusive element storage sized by required_workspace for this operation and shape. Reuse after the call returns.
- `dst` — Writable view of the target shape, with one result per output position.

#### `Neighborhood::rank`

```rust
pub fn rank<U: RankOutput<T>>(
    &self,
    src: View<'_, T, 3>,
    op: Operation,
    work: &mut [T],
    dst: ViewMut<'_, U, 3>,
) -> Result<(), ImageError>
```

Select a minimum, maximum or median within each footprint before converting the result to the output type.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `op` — Requested rank or morphology operation.
- `work` — Exclusive element storage sized by required_workspace for this operation and shape. Reuse after the call returns.
- `dst` — Writable view of the target shape, with one result per output position.

#### `Neighborhood::structured_workspace_len`

```rust
pub fn structured_workspace_len(
    &self,
    op: Operation,
    shape: Shape<3>,
) -> Result<usize, ImageError>
```

Return the number of scratch elements needed for a structuring element with a height at each offset.

**Arguments**

- `op` — Requested rank or morphology operation.
- `shape` — Logical image dimensions in array order, fastest axis last.

#### `Neighborhood::structured`

```rust
pub fn structured(
    &self,
    src: View<'_, T, 3>,
    op: Operation,
    heights: &[f64],
    work: &mut [T],
    dst: ViewMut<'_, T, 3>,
) -> Result<(), ImageError>
```

Apply a non-flat morphological filter by adjusting each neighboring value by its structural height before selecting the extremum. Convert once per pass.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `op` — Requested rank or morphology operation.
- `heights` — One structural height per active offset, subtracted for erosion and added for dilation.
- `work` — Elements from structured_workspace_len, using the declared intermediate type.
- `dst` — Writable view of the target shape, with one result per output position.

#### `Neighborhood::structured_wide`

```rust
pub fn structured_wide(
    &self,
    src: View<'_, T, 3>,
    op: Operation,
    heights: &[i64],
    work: &mut [i64],
    dst: ViewMut<'_, T, 3>,
) -> Result<(), ImageError>
where
    T: Into<i64> + TryFrom<i64>,
```

Apply non-flat morphology to integer images with exact signed intermediates through both passes and any top-hat difference.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `op` — Requested rank or morphology operation.
- `heights` — One structural height per active offset, subtracted for erosion and added for dilation.
- `work` — Elements from structured_workspace_len, using the declared intermediate type.
- `dst` — Writable view of the target shape, with one result per output position.

### `morphology::Operation`

```rust
pub enum Operation {
    Median,
    Minimum,
    Maximum,
    Dilation,
    Opening,
    Closing,
    WhiteTophat,
    BlackTophat,
}
```

Rank or morphological operation on a dense array.

- `Median` — Select the middle vote, using the upper middle for even counts.
- `Minimum` — Select the least sample in the footprint.
- `Maximum` — Select the greatest sample in the footprint.
- `Dilation` — Take the maximum using reflected footprint offsets.
- `Opening` — Erode then dilate.
- `Closing` — Dilate then erode.
- `WhiteTophat` — Subtract the opening from the input.
- `BlackTophat` — Subtract the input from the closing.

### `morphology::Propagate`

```rust
#[repr(transparent)]
pub struct Propagate<T>(pub T);
```

Float storage with NaN-propagating rank operations and signed-zero order.

### `morphology::Rectangle`

```rust
pub struct Rectangle<T> {
    pub size: [usize; 3],
    pub anchor: [usize; 3],
    pub boundary: Boundary,
    pub cval: T,
}
```

A full rectangular footprint. The views supply the image dimensions. The anchor is the position of the current pixel inside the footprint. Dilation reverses the offsets, while maximum uses them directly.

```rust
use chunkprocessing::{Shape, morphology::{Operation, Rectangle}, Boundary, View, ViewMut};
let rect = Rectangle {
    size: [1, 1, 2], anchor: [0; 3], boundary: Boundary::Nearest, cval: 0u16,
};
let shape = Shape::new([1, 1, 4])?;
let src = View::new(&[2, 7, 1, 5], shape)?;
let mut out = [0; 4];
let mut work = vec![0; rect.required_workspace(Operation::Dilation, src.shape())?];
rect.dilate(src, &mut work, ViewMut::new(&mut out, shape)?)?;
assert_eq!(out, [2, 7, 7, 5]);
```

- `size` — Positive widths of the rectangle in ZYX order.
- `anchor` — Zero-based position of the center vote along each axis.
- `boundary` — Border rule at the physical domain.
- `cval` — Exterior sample used by constant extension.

#### `Rectangle::minimum`

```rust
pub fn minimum(
    &self,
    src: View<'_, T, 3>,
    work: &mut [T],
    dst: ViewMut<'_, T, 3>,
) -> Result<(), ImageError>
```

Replace each sample with the lowest value in its neighborhood.

Use `Operation::Minimum` when calculating workspace for the complete image.

**Arguments**

- `src` — Complete image in ZYX order.
- `work` — Scratch elements from `required_workspace` for this operation and shape.
- `dst` — Writable image with the same shape as `src`.

#### `Rectangle::maximum`

```rust
pub fn maximum(
    &self,
    src: View<'_, T, 3>,
    work: &mut [T],
    dst: ViewMut<'_, T, 3>,
) -> Result<(), ImageError>
```

Replace each sample with the highest value in its neighborhood.

Use `Operation::Maximum` when calculating workspace for the complete image.

**Arguments**

- `src` — Complete image in ZYX order.
- `work` — Scratch elements from `required_workspace` for this operation and shape.
- `dst` — Writable image with the same shape as `src`.

#### `Rectangle::erode`

```rust
pub fn erode(
    &self,
    src: View<'_, T, 3>,
    work: &mut [T],
    dst: ViewMut<'_, T, 3>,
) -> Result<(), ImageError>
```

Shrink bright regions by taking the minimum over the structuring element.

Use `Operation::Minimum` when calculating workspace for the complete image.

**Arguments**

- `src` — Complete image in ZYX order.
- `work` — Scratch elements from `required_workspace` for this operation and shape.
- `dst` — Writable image with the same shape as `src`.

#### `Rectangle::dilate`

```rust
pub fn dilate(
    &self,
    src: View<'_, T, 3>,
    work: &mut [T],
    dst: ViewMut<'_, T, 3>,
) -> Result<(), ImageError>
```

Expand bright regions by taking the maximum over the reflected structuring element.

Use `Operation::Dilation` when calculating workspace for the complete image.

**Arguments**

- `src` — Complete image in ZYX order.
- `work` — Scratch elements from `required_workspace` for this operation and shape.
- `dst` — Writable image with the same shape as `src`.

#### `Rectangle::open`

```rust
pub fn open(
    &self,
    src: View<'_, T, 3>,
    work: &mut [T],
    dst: ViewMut<'_, T, 3>,
) -> Result<(), ImageError>
```

Remove small bright features by eroding the image and then dilating it.

Use `Operation::Opening` when calculating workspace for the complete image.

**Arguments**

- `src` — Complete image in ZYX order.
- `work` — Scratch elements from `required_workspace` for this operation and shape.
- `dst` — Writable image with the same shape as `src`.

#### `Rectangle::close`

```rust
pub fn close(
    &self,
    src: View<'_, T, 3>,
    work: &mut [T],
    dst: ViewMut<'_, T, 3>,
) -> Result<(), ImageError>
```

Fill small dark gaps by dilating the image and then eroding it.

Use `Operation::Closing` when calculating workspace for the complete image.

**Arguments**

- `src` — Complete image in ZYX order.
- `work` — Scratch elements from `required_workspace` for this operation and shape.
- `dst` — Writable image with the same shape as `src`.

#### `Rectangle::white_tophat`

```rust
pub fn white_tophat(
    &self,
    src: View<'_, T, 3>,
    work: &mut [T],
    dst: ViewMut<'_, T, 3>,
) -> Result<(), ImageError>
```

Isolate small bright features by subtracting the opening from the input.

Use `Operation::WhiteTophat` when calculating workspace for the complete image.

**Arguments**

- `src` — Complete image in ZYX order.
- `work` — Scratch elements from `required_workspace` for this operation and shape.
- `dst` — Writable image with the same shape as `src`.

#### `Rectangle::black_tophat`

```rust
pub fn black_tophat(
    &self,
    src: View<'_, T, 3>,
    work: &mut [T],
    dst: ViewMut<'_, T, 3>,
) -> Result<(), ImageError>
```

Isolate small dark features by subtracting the input from the closing.

Use `Operation::BlackTophat` when calculating workspace for the complete image.

**Arguments**

- `src` — Complete image in ZYX order.
- `work` — Scratch elements from `required_workspace` for this operation and shape.
- `dst` — Writable image with the same shape as `src`.

#### `Rectangle::required_workspace`

```rust
pub fn required_workspace(
    &self,
    op: Operation,
    shape: Shape<3>,
) -> Result<usize, ImageError>
```

Return the number of scratch elements needed to filter an image of this shape with the selected operation.

**Arguments**

- `op` — Requested rank or morphology operation.
- `shape` — Logical image dimensions in array order, fastest axis last.

#### `Rectangle::apply`

```rust
pub fn apply(
    &self,
    src: View<'_, T, 3>,
    op: Operation,
    work: &mut [T],
    dst: ViewMut<'_, T, 3>,
) -> Result<(), ImageError>
```

Filter the complete image with the selected neighborhood operation, writing to a separate destination and reusing caller scratch.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `op` — Requested rank or morphology operation.
- `work` — Exclusive element storage sized by required_workspace for this operation and shape. Reuse after the call returns.
- `dst` — Writable view of the target shape, with one result per output position.

#### `Rectangle::rank`

```rust
pub fn rank<U: RankOutput<T>>(
    &self,
    src: View<'_, T, 3>,
    op: Operation,
    work: &mut [T],
    dst: ViewMut<'_, U, 3>,
) -> Result<(), ImageError>
```

Select rectangular extrema in the source type and convert at the final store.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `op` — Requested rank or morphology operation.
- `work` — Exclusive element storage sized by required_workspace for this operation and shape. Reuse after the call returns.
- `dst` — Writable view of the target shape, with one result per output position.

#### `Rectangle::apply_ordered`

```rust
pub fn apply_ordered<U: RankOutput<T>>(
    &self,
    src: View<'_, T, 3>,
    op: Operation,
    passes: [(usize, Boundary); 3],
    work: &mut [T],
    dst: ViewMut<'_, U, 3>,
) -> Result<(), ImageError>
```

Apply rectangular extrema in the given axis permutation, with an independent border rule per pass.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `op` — Requested rank or morphology operation.
- `passes` — Axis and boundary pairs in execution order.
- `work` — Exclusive element storage sized by required_workspace for this operation and shape. Reuse after the call returns.
- `dst` — Writable view of the target shape, with one result per output position.

### `morphology::signed_distance_into`

```rust
pub fn signed_distance_into(
    src: View<'_, u8, 3>,
    radius: usize,
    field: &mut [f64],
    line: &mut [f64],
    dst: ViewMut<'_, f32, 3>,
) -> Result<(), ImageError>
```

Measure the distance to the opposite mask class within a band around the boundary. Size the two buffers with `distance_scratch_for`.

**Arguments**

- `src` — Complete mask. Zero is background and nonzero is foreground.
- `radius` — Positive band radius. Distances at or beyond this cutoff become NaN.
- `field` — Float64 distance field sized by distance_scratch_for.
- `line` — Float64 envelope scratch sized by distance_scratch_for.
- `dst` — Signed distances in pixels. Foreground is negative and background is positive.

### Morphology for streaming

- [Ball::branches](#ballbranches) · [Ball::decompose](#balldecompose) · [Ball::passes](#ballpasses) · [BallPass](#morphologyballpass)
- [compact_labels](#morphologycompact_labels) · [connected_components_windowed_into](#morphologyconnected_components_windowed_into) · [distance_input_range](#morphologydistance_input_range) · [DistancePlanes](#morphologydistanceplanes)
- [DistanceWorkspace::signed_windowed_into](#distanceworkspacesigned_windowed_into) · [edit_windowed_into](#morphologyedit_windowed_into) · [extrema_output_windowed_into](#morphologyextrema_output_windowed_into) · [label_plane_into](#morphologylabel_plane_into)
- [label_windowed_into](#morphologylabel_windowed_into) · [LabelScan](#morphologylabelscan) · [maximum_windowed_into](#morphologymaximum_windowed_into) · [merge_label_faces](#morphologymerge_label_faces)
- [minimum_windowed_into](#morphologyminimum_windowed_into) · [remap_labels](#morphologyremap_labels) · [signed_distance_planes_into](#morphologysigned_distance_planes_into) · [signed_distance_slab_into](#morphologysigned_distance_slab_into)
- [signed_distance_windowed_into](#morphologysigned_distance_windowed_into) · [slab_parent_len](#morphologyslab_parent_len)

#### `Ball::branches`

```rust
pub fn branches(
    self,
    op: BinaryContrast,
) -> (Option<BinaryFilter>, Option<BinaryFilter>, Self)
```

Return the two mask filters and the ball needed for a binary contrast operation. Subtract the second result from the first. A branch of `None` uses the original mask. Contour uses radius one of the selected family.

**Arguments**

- `op` — Choose a white or black top hat, a morphological gradient or a contour.

#### `Ball::decompose`

```rust
pub fn decompose(self) -> impl DoubleEndedIterator<Item = BallPass>
```

Iterate over the elements that compose this ball in dilation order. Use `Self::passes` for a filter.

#### `Ball::passes`

```rust
pub fn passes(
    self,
    filter: BinaryFilter,
) -> impl Iterator<Item = (BinaryOp, BallPass)>
```

Return the passes needed to apply this binary filter in execution order. An empty sequence leaves the mask unchanged.

**Arguments**

- `filter` — Binary operation, including the order of its erosion and dilation passes.

#### `morphology::BallPass`

```rust
pub struct BallPass(/* private fields */);
```

One element of a `Ball` decomposition. Query support for the same operation used to apply this pass. Erosion reflects the sampling offsets.

##### `BallPass::input_range`

```rust
pub fn input_range(
    &self,
    op: BinaryOp,
    depth: usize,
    z: usize,
) -> Result<Range<usize>, ImageError>
```

Return the range of input planes needed to filter one output plane, clipped to the volume.

**Arguments**

- `op` — Directional erosion or dilation. Query support for this same operation.
- `depth` — Total plane count in the logical volume.
- `z` — Global zero-based index of the output plane.

##### `BallPass::erode`

```rust
pub fn erode(
    &self,
    src: BinaryPlaneWindow<'_, impl AsRef<[u8]>, impl AsRef<[u64]>>,
    z: usize,
    dst: BinaryViewMut<'_, 2>,
) -> Result<(), ImageError>
```

Erode one binary plane with this element. See `Self::apply`.

**Arguments**

- `src` — Borrowed planes covering the clipped support at z.
- `z` — Global zero-based index of the output plane.
- `dst` — One YX plane matching the input shape and storage format.

##### `BallPass::dilate`

```rust
pub fn dilate(
    &self,
    src: BinaryPlaneWindow<'_, impl AsRef<[u8]>, impl AsRef<[u64]>>,
    z: usize,
    dst: BinaryViewMut<'_, 2>,
) -> Result<(), ImageError>
```

Dilate one binary plane with this element. See `Self::apply`.

**Arguments**

- `src` — Borrowed planes covering the clipped support at z.
- `z` — Global zero-based index of the output plane.
- `dst` — One YX plane matching the input shape and storage format.

##### `BallPass::apply`

```rust
pub fn apply(
    &self,
    src: BinaryPlaneWindow<'_, impl AsRef<[u8]>, impl AsRef<[u64]>>,
    op: BinaryOp,
    z: usize,
    dst: BinaryViewMut<'_, 2>,
) -> Result<(), ImageError>
```

Apply one binary morphology pass to an XY plane. Cover the required input_range() with independent canonical 0/1 byte masks or packed masks. Exterior samples are zero. Packed padding is checked only in the required planes.

**Arguments**

- `src` — Borrowed planes covering the clipped support at z.
- `op` — Directional erosion or dilation. Query support for this same operation.
- `z` — Global zero-based index of the output plane.
- `dst` — One YX plane matching the input shape and storage format.

#### `morphology::compact_labels`

```rust
pub fn compact_labels<L: Label>(parents: &mut [L]) -> Result<usize, ImageError>
```

Assign consecutive identifiers to connected components by compacting the active parent table in place, including the background entry. Return the object count. The resulting map numbers roots by first occurrence. Never use a compacted table for further scans or joins.

**Arguments**

- `parents` — Mutable union-find table with entry zero reserved for background.

#### `morphology::connected_components_windowed_into`

```rust
pub fn connected_components_windowed_into(
    src: Window<'_, u8, 3>,
    parents: &mut [u32],
    dst: ViewMut<'_, u32, 3>,
) -> Result<u32, ImageError>
```

Label nonzero components in a fully covered domain using caller-provided parent storage.

**Arguments**

- `src` — Complete logical domain. All owners must be present.
- `parents` — Mutable table with `label_workspace_len(shape)?` entries including background.
- `dst` — Contiguous, zero-origin labels covering the complete domain. Zero is background.

#### `morphology::distance_input_range`

```rust
pub fn distance_input_range(
    domain: Shape<3>,
    first: u64,
    count: usize,
    radius: usize,
) -> Result<Range<u64>, ImageError>
```

Return the range of mask planes needed to compute banded signed distances for an output slab.

**Arguments**

- `domain` — Full physical image shape, including parts outside the borrowed region.
- `first` — Global index of the first output plane.
- `count` — Number of consecutive output planes.
- `radius` — Positive band radius. Distances at or beyond this cutoff become NaN.

#### `morphology::DistancePlanes`

```rust
pub trait DistancePlanes {
    // Required methods
    fn counts(&self) -> (usize, usize);
    fn mask(&self, index: usize) -> &[u8];
    fn output(&mut self, index: usize) -> &mut [f32];
}
```

A checked descriptor table can lend one plane at a time without first building a second array of Rust slice references. Plane lengths and counts must remain stable for the duration of a call.

##### `DistancePlanes::counts`

```rust
fn counts(&self) -> (usize, usize)
```

Return the number of available mask planes and the number of distance planes to write.

##### `DistancePlanes::mask`

```rust
fn mask(&self, index: usize) -> &[u8]
```

Borrow the indicated contiguous input mask.

##### `DistancePlanes::output`

```rust
fn output(&mut self, index: usize) -> &mut [f32]
```

Borrow the indicated exclusive distance destination.

#### `DistanceWorkspace::signed_windowed_into`

```rust
pub fn signed_windowed_into(
    &mut self,
    src: Window<'_, u8, 3>,
    dst: ViewMut<'_, f32, 3>,
) -> Result<(), ImageError>
```

Compute signed distances to the opposite class in a full-XY slab using the reserved scratch.

**Arguments**

- `src` — Logical source with all interior neighbors required for the destination region.
- `dst` — Output view defining the requested global region.

#### `morphology::edit_windowed_into`

```rust
pub fn edit_windowed_into(
    src: Window<'_, u8, 3>,
    edit: Edit,
    labels: &mut [u32],
    parents: &mut [u32],
    sizes: &mut [u64],
    dst: &mut [u8],
) -> Result<(), ImageError>
```

Remove small objects or fill small enclosed holes across the complete mask using caller-owned labels, parents and counts.

**Arguments**

- `src` — Complete logical domain. All owners must be present.
- `edit` — Remove small components or fill enclosed holes up to the inclusive size cutoff.
- `labels` — Writable label storage with one entry per pixel.
- `parents` — Mutable table with `label_workspace_len(shape)?` entries including background.
- `sizes` — Count scratch with at least `label_workspace_len(shape)?` entries.
- `dst` — Writable result storage with one element per active input position.

#### `morphology::extrema_output_windowed_into`

```rust
pub fn extrema_output_windowed_into<const D: usize, const MIN: bool, T: OrderedSample, U: RankOutput<T>>(
    src: Window<'_, T, D>,
    axes: [bool; D],
    dst: ViewMut<'_, U, D>,
) -> Result<(), ImageError>
```

Find local extrema in the requested region, using lossless storage in the destination until the last reduction.

**Arguments**

- `src` — Logical source with all interior neighbors required for the destination region.
- `axes` — Enable the radius-one neighborhood separately on each axis. False uses only the center coordinate.
- `dst` — Output view defining the requested global region.

#### `morphology::label_plane_into`

```rust
pub fn label_plane_into<L: Label>(
    mask: &[u8],
    previous: &[L],
    shape: Shape<2>,
    used: usize,
    parents: &mut [L],
    labels: &mut [L],
) -> Result<LabelScan, ImageError>
```

Label one XY mask plane and link its foreground to the previous plane using six-connectivity.

Start with empty previous labels and used = 0. Keep the unmodified preceding output, returned count and parent prefix for each next plane. On completion of the piece, call `compact_labels` then `remap_labels`. Discard mutable state on malformed input. `LabelScan::Insufficient` leaves both buffers intact for retry.

**Arguments**

- `mask` — One mask value per sample. Nonzero selects foreground.
- `previous` — Provisional labels of the preceding plane. Pass an empty slice to start a piece.
- `shape` — Logical image dimensions in array order, fastest axis last.
- `used` — Highest provisional label already issued in this piece. Start at zero.
- `parents` — Mutable union-find table with entry zero reserved for background.
- `labels` — Writable label storage with one entry per pixel.

#### `morphology::label_windowed_into`

```rust
pub fn label_windowed_into<T: OrderedSample, L: Label>(
    src: Window<'_, T, 3>,
    connectivity: u8,
    parents: &mut [L],
    dst: ViewMut<'_, L, 3>,
) -> Result<usize, ImageError>
```

Label connected foreground in a borrowed image using faces (1), faces and edges (2), or all neighbors (3). Supply the entire domain, a parent table and a contiguous, zero-origin output view. The window may span multiple independent owners.

**Arguments**

- `src` — Complete logical domain. All owners must be present.
- `connectivity` — 1 includes faces, 2 adds edges and 3 includes all 26 neighbors.
- `parents` — Mutable table with `label_workspace_len(shape)?` entries including background.
- `dst` — Contiguous, zero-origin labels covering the complete domain. Zero is background.

#### `morphology::LabelScan`

```rust
pub enum LabelScan {
    Complete(usize),
    Insufficient(usize),
}
```

Outcome of a plane scan. Both counts exclude the reserved zero slot.

- `Complete` — Pass this count and the output plane to the next scan.
- `Insufficient` — Preserve the prefix, grow to at least count + 1 and retry. No writes.

#### `morphology::maximum_windowed_into`

```rust
pub fn maximum_windowed_into<const D: usize, T: OrderedSample>(
    src: Window<'_, T, D>,
    axes: [bool; D],
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Find the local maximum within one sample along the selected axes in the requested region. At this radius the reflected sample is the edge itself, so ignoring its duplicate preserves the exact maximum.

**Arguments**

- `src` — Logical source with all interior neighbors required for the destination region.
- `axes` — Enable the radius-one neighborhood separately on each axis. False uses only the center coordinate.
- `dst` — Output view defining the requested global region.

**Errors**

Returns `crate::ImageError::Coverage` if the window omits required interior neighbors. Physical edges are determined by `Window::shape`.

**Examples**

```rust
use chunkprocessing::{Shape, maximum_windowed_into, ImageError, ViewMut, Window};
let shape = Shape::new([2, 3])?;
let input = Window::whole(&[1u16, 2, 8, 3, 5, 1], shape)?;
let mut dst = [0; 6];
maximum_windowed_into(input, [false, true], ViewMut::new(&mut dst, shape)?)?;
assert_eq!(dst, [2, 8, 8, 5, 5, 5]);
```

#### `morphology::merge_label_faces`

```rust
pub fn merge_label_faces<L: Label>(
    left: &[L],
    left_offset: usize,
    right: &[L],
    right_offset: usize,
    parents: &mut [L],
) -> Result<(), ImageError>
```

Merge components that meet at the same XY position on adjacent slab faces.

Each offset counts all prior pieces’ objects. Supply exactly the parent prefix through the right piece, including zero. Zero newly appended slots only. Keep earlier unions. Discard state on malformed contents.

**Arguments**

- `left` — Compact labels on one boundary face.
- `left_offset` — Base added to nonzero labels on the left.
- `right` — Corresponding labels on the adjacent face.
- `right_offset` — Base added to nonzero labels on the right.
- `parents` — Mutable union-find table with entry zero reserved for background.

#### `morphology::minimum_windowed_into`

```rust
pub fn minimum_windowed_into<const D: usize, T: OrderedSample>(
    src: Window<'_, T, D>,
    axes: [bool; D],
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Find the local minimum within one sample along the selected axes, reflecting only at physical image boundaries.

**Arguments**

- `src` — Logical source with all interior neighbors required for the destination region.
- `axes` — Enable the radius-one neighborhood separately on each axis. False uses only the center coordinate.
- `dst` — Output view defining the requested global region.

#### `morphology::remap_labels`

```rust
pub fn remap_labels<L: Label>(
    labels: &mut [L],
    map: &[L],
    offset: usize,
) -> Result<(), ImageError>
```

Replace each foreground label with its mapped identifier in place, using the same offset for all supplied planes. Background stays zero. Discard output on an invalid label index.

**Arguments**

- `labels` — Labels to modify in place. Zero stays background.
- `map` — Lookup table of final labels including background.
- `offset` — Base added to each nonzero label before lookup.

#### `morphology::signed_distance_planes_into`

```rust
pub fn signed_distance_planes_into(
    planes: &mut impl DistancePlanes,
    domain: Shape<3>,
    radius: usize,
    first: u64,
    field: &mut [f64],
    line: &mut [f64],
) -> Result<(), ImageError>
```

Compute banded signed distances from a borrowed table of mask planes, including windows spanning many planes.

**Arguments**

- `planes` — Borrowed mask and output planes. The inputs cover the clipped distance_input_range.
- `domain` — Full physical image shape, including parts outside the borrowed region.
- `radius` — Positive band radius. Distances at or beyond this cutoff become NaN.
- `first` — Global index of the first output plane.
- `field` — Float64 distance field sized by distance_scratch_for.
- `line` — Float64 envelope scratch sized by distance_scratch_for.

#### `morphology::signed_distance_slab_into`

```rust
pub fn signed_distance_slab_into(
    masks: &[&[u8]],
    domain: Shape<3>,
    radius: usize,
    first: u64,
    field: &mut [f64],
    line: &mut [f64],
    outputs: &mut [&mut [f32]],
) -> Result<(), ImageError>
```

Compute signed distances for an output slab using independently allocated planes. Input planes cover exactly `distance_input_range`. Independent outputs are consecutive in global Z, with no synthetic padding or scatter copy.

**Arguments**

- `masks` — Byte planes covering the clipped range from distance_input_range.
- `domain` — Full physical image shape, including parts outside the borrowed region.
- `radius` — Positive band radius. Distances at or beyond this cutoff become NaN.
- `first` — Global index of the first output plane.
- `field` — Float64 distance field sized by distance_scratch_for.
- `line` — Float64 envelope scratch sized by distance_scratch_for.
- `outputs` — Independent full XY output planes in increasing Z order.

#### `morphology::signed_distance_windowed_into`

```rust
pub fn signed_distance_windowed_into(
    src: Window<'_, u8, 3>,
    radius: usize,
    field: &mut [f64],
    line: &mut [f64],
    dst: ViewMut<'_, f32, 3>,
) -> Result<(), ImageError>
```

Compute a signed distance slab with caller scratch from `distance_scratch_for`.

**Arguments**

- `src` — Logical source with all interior neighbors required for the destination region.
- `radius` — Positive band radius. Distances at or beyond this cutoff become NaN.
- `field` — Float64 distance field sized by distance_scratch_for.
- `line` — Float64 envelope scratch sized by distance_scratch_for.
- `dst` — Output view defining the requested global region.

#### `morphology::slab_parent_len`

```rust
pub fn slab_parent_len<L: Label>(shape: Shape<3>) -> Result<usize, ImageError>
```

Return the maximum number of parent entries needed to label a six-connected slab, including background. A checkerboard attains this bound because starts cannot share a face.

**Arguments**

- `shape` — Logical image dimensions in array order, fastest axis last.

## noise

- [add_normal_into](#noiseadd_normal_into) · [add_poisson_into](#noiseadd_poisson_into) · [RandomGenerator](#noiserandomgenerator) · [salt_and_pepper_into](#noisesalt_and_pepper_into)

### `noise::add_normal_into`

```rust
pub fn add_normal_into<T: Scalar>(
    src: &[T],
    mean: f64,
    stddev: f64,
    rng: &mut RandomGenerator,
    dst: &mut [T],
) -> Result<(), ImageError>
```

Add Gaussian noise and advance the generator by one draw per sample for positive deviation.

**Arguments**

- `src` — Active input samples in logical order, excluding unused capacity.
- `mean` — Mean of the added noise in intensity units.
- `stddev` — Standard deviation. Nonpositive values copy the input, ignoring the mean.
- `rng` — Mutable random stream. Reuse in sample order, including across chunk boundaries.
- `dst` — Writable result storage with one element per active input position.

### `noise::add_poisson_into`

```rust
pub fn add_poisson_into<T: Scalar>(
    src: &[T],
    lambda: f64,
    rng: &mut RandomGenerator,
    dst: &mut [T],
) -> Result<(), ImageError>
```

Add Poisson noise and advance the generator for a positive rate.

**Arguments**

- `src` — Active input samples in logical order, excluding unused capacity.
- `lambda` — Finite mean count, at most 2^40. A nonpositive rate copies the input without consuming draws.
- `rng` — Mutable random stream. Reuse in sample order, including across chunk boundaries.
- `dst` — Writable result storage with one element per active input position.

### `noise::RandomGenerator`

```rust
pub struct RandomGenerator { /* private fields */ }
```

A simulation stream shared by successive noise calls. Use one generator per worker. No synchronization or heap storage is needed.

```rust
use chunkprocessing::noise::{add_poisson_into, RandomGenerator};
let mut rng = RandomGenerator::seeded(42);
let mut dst = [0u16; 4];
add_poisson_into(&[1, 2], 3., &mut rng, &mut dst[..2])?;
add_poisson_into(&[3, 4], 3., &mut rng, &mut dst[2..])?;
```

#### `RandomGenerator::new`

```rust
pub fn new() -> Self
```

Initialize once with a randomized simulation seed.

#### `RandomGenerator::seeded`

```rust
pub fn seeded(seed: u64) -> Self
```

Reproduce the same draws for the same ordered calls on a given build.

**Arguments**

- `seed` — Seed shared by all pieces of a reproducible sequence.

#### `RandomGenerator::seeded_at`

```rust
pub fn seeded_at(seed: u64, first_sample: u64) -> Self
```

Start at a known position for explicitly indexed, out-of-order work.

**Arguments**

- `seed` — Seed shared by all pieces of a reproducible sequence.
- `first_sample` — Global zero-based position of the next random sample.

### `noise::salt_and_pepper_into`

```rust
pub fn salt_and_pepper_into<T: Scalar>(
    src: &[T],
    probability: f64,
    pepper: f64,
    salt: f64,
    rng: &mut RandomGenerator,
    dst: &mut [T],
) -> Result<(), ImageError>
```

Replace selected samples by salt or pepper. A positive probability consumes one position per sample.

**Arguments**

- `src` — Active input samples in logical order, excluding unused capacity.
- `probability` — Replacement probability. Nonpositive values preserve the input and values at least one replace every sample.
- `pepper` — Dark replacement value, chosen with probability one half after selection.
- `salt` — Light replacement value, chosen with probability one half after selection.
- `rng` — Mutable random stream. Reuse in sample order, including across chunk boundaries.
- `dst` — Writable result storage with one element per active input position.

## reductions

**Whole images and shared types** · [Streaming](#reductions-for-streaming)

- [binned_into](#reductionsbinned_into) · [Bins](#reductionsbins) · [DenseSample](#reductionsdensesample) · [Equalizer](#reductionsequalizer)
- [histogram_into](#reductionshistogram_into) · [HistogramView](#reductionshistogramview) · [kurt](#reductionskurt) · [mean](#reductionsmean)
- [skew](#reductionsskew) · [Statistics](#reductionsstatistics) · [StatisticsSample](#reductionsstatisticssample) · [std](#reductionsstd)
- [var](#reductionsvar)

### `reductions::binned_into`

```rust
pub fn binned_into<T: Copy + Into<f64>>(
    samples: &[T],
    edges: &[f64],
    bins: &mut [u64],
) -> Result<(), ImageError>
```

Count the samples falling into each histogram bin, replacing any previous counts.

**Arguments**

- `samples` — Active samples in this region. Exclude overlapping halos to avoid double counting.
- `edges` — Increasing left edges in input intensity units.
- `bins` — One counter per bin in increasing sample order.

### `reductions::Bins`

```rust
pub enum Bins<'a> {
    Integer {
        first: i64,
    },
    Uniform {
        first: f64,
        step: f64,
    },
    Explicit(&'a [f64]),
}
```

Coordinates of ordered histogram bins, including those with zero count.

- `Integer` — Consecutive exact integer coordinates.

**Fields**
- `Integer.field.first` — Coordinate of bin zero.
- `Uniform` — Equally spaced representatives, with no half-bin adjustment.

**Fields**
- `Uniform.field.first` — Coordinate of bin zero.
- `Uniform.field.step` — Positive spacing between bins.
- `Explicit` — One strictly increasing finite coordinate per count.

### `reductions::DenseSample`

```rust
pub trait DenseSample: Sample + Scalar { }
```

Signed or unsigned 8- or 16-bit samples with one bin per representable value.

### `reductions::Equalizer`

```rust
pub struct Equalizer<'a> { /* private fields */ }
```

One ordered replay. Each bin cycles through its occurrence ranks.

#### `Equalizer::new`

```rust
pub fn new(counts: &'a [u64], [low, high]: [f64; 2]) -> Result<Self, ImageError>
```

Prepare to equalize a sequence of image slices using a dense histogram of 256 or 65,536 bins.

**Arguments**

- `counts` — Bin populations in increasing coordinate order, including empty bins.
- `[low, high]` — Output endpoints for the smallest and largest mapped intensity.

#### `Equalizer::reset`

```rust
pub fn reset(&mut self)
```

Restart equalization with the same histogram by clearing each bin’s occurrence rank.

#### `Equalizer::apply`

```rust
pub fn apply<T: DenseSample>(
    &mut self,
    src: &[T],
    dst: &mut [T],
) -> Result<(), ImageError>
```

Equalize the next span of samples without allocating, continuing from the previous occurrence ranks. Bin zero is the minimum of T. Use the same sample type throughout each ordered sweep.

**Arguments**

- `src` — Active input samples in logical order, excluding unused capacity.
- `dst` — Writable result storage with one element per active input position.

### `reductions::histogram_into`

```rust
pub fn histogram_into<T: DenseSample>(
    samples: &[T],
    bins: &mut [u64],
) -> Result<(), ImageError>
```

Replace all dense histogram bins with counts from this slice.

**Arguments**

- `samples` — Active samples in this region. Exclude overlapping halos to avoid double counting.
- `bins` — One counter per bin in increasing sample order.

### `reductions::HistogramView`

```rust
pub struct HistogramView<'a> { /* private fields */ }
```

Immutable histogram with a checked positive total. Queries allocate no storage.

```rust
use chunkprocessing::reductions::HistogramView;
let h = HistogramView::integer(-1, &[3, 0, 3])?;
assert_eq!(h.otsu_threshold()?, 0.);
assert_eq!(h.quantile(0.5)?, -1.);
```

#### `HistogramView::new`

```rust
pub fn new(bins: Bins<'a>, counts: &'a [u64]) -> Result<Self, ImageError>
```

Borrow a histogram and validate its bin coordinates, lengths and total count once for subsequent queries.

**Arguments**

- `bins` — Ordered coordinates or a rule that generates one representative per count.
- `counts` — Bin populations in increasing coordinate order, including empty bins.

#### `HistogramView::integer`

```rust
pub fn integer(first: i64, counts: &'a [u64]) -> Result<Self, ImageError>
```

Borrow consecutive bins within the exact Float64 integer range ±2⁵³.

**Arguments**

- `first` — Coordinate represented by the first count.
- `counts` — Bin populations in increasing coordinate order, including empty bins.

#### `HistogramView::uniform`

```rust
pub fn uniform(
    first: f64,
    step: f64,
    counts: &'a [u64],
) -> Result<Self, ImageError>
```

Borrow bins with coordinates `first + i * step` in Float64.

**Arguments**

- `first` — Coordinate represented by the first count.
- `step` — Finite positive spacing between representative coordinates.
- `counts` — Bin populations in increasing coordinate order, including empty bins.

#### `HistogramView::explicit`

```rust
pub fn explicit(keys: &'a [f64], counts: &'a [u64]) -> Result<Self, ImageError>
```

Borrow ordered representatives and matching counts without sorting.

**Arguments**

- `keys` — Strictly increasing coordinates, one per count.
- `counts` — Bin populations in increasing coordinate order, including empty bins.

#### `HistogramView::total`

```rust
pub fn total(self) -> u64
```

Return the total number of observations, counting repeated values separately.

#### `HistogramView::quantile`

```rust
pub fn quantile(self, q: f64) -> Result<f64, ImageError>
```

Find the histogram quantile by returning the first occupied coordinate whose cumulative count reaches `max(1, ceil(q × total))`.

**Arguments**

- `q` — Fraction from zero to one. One half selects the lower median.

#### `HistogramView::moment`

```rust
pub fn moment(self, order: u32, center: f64) -> Result<f64, ImageError>
```

Compute the count-weighted moment of the histogram about a chosen finite center. Use zero for raw moments and `Self::central_moment` to center at the histogram mean. No sample expansion or allocation.

**Arguments**

- `order` — Nonnegative integer exponent of the centered sample.
- `center` — Finite reference value subtracted before exponentiation. Zero gives raw moments.

```rust
use chunkprocessing::reductions::{HistogramView, mean, var, std, skew, kurt};
let h = HistogramView::integer(0, &[1, 0, 1])?;
assert_eq!(h.moment(2, 0.)?, 2.);
assert_eq!(mean!(h)?, 1.);
assert_eq!(var!(h)?, 1.);
assert_eq!(std!(h)?, 1.);
assert_eq!(skew!(h)?, 0.);
assert_eq!(kurt!(h)?, 1.);
```

#### `HistogramView::central_moment`

```rust
pub fn central_moment(self, order: u32) -> Result<f64, ImageError>
```

Compute the population moment about the histogram mean. Order two gives the population variance.

**Arguments**

- `order` — Nonnegative integer exponent of the centered sample.

#### `HistogramView::standardized_moment`

```rust
pub fn standardized_moment(self, order: u32) -> Result<f64, ImageError>
```

Compute a moment after centering the bin coordinates and dividing by the population standard deviation. A point mass has no standardized moments and returns `ImageError::Kernel`.

**Arguments**

- `order` — Nonnegative integer exponent of the centered sample.

#### `HistogramView::otsu_threshold`

```rust
pub fn otsu_threshold(self) -> Result<f64, ImageError>
```

Find Otsu’s intensity threshold by taking the midpoint at the first split that maximizes between-class variance.

The midpoint uses the adjacent occupied coordinates on either side of the split. Empty bins do not affect it. A single occupied bin returns its coordinate. A nonfinite score returns `ImageError::Overflow`.

#### `HistogramView::moments_threshold`

```rust
pub fn moments_threshold(self) -> Result<f64, ImageError>
```

Find an intensity threshold that preserves the first three raw moments of the distribution.

A single occupied bin returns its coordinate. To compute a numerical moment about an arbitrary center, use `Self::moment`.

#### `HistogramView::prepare_equalization`

```rust
pub fn prepare_equalization(
    self,
    prefix: &mut [u64],
    rank: &mut [u64],
) -> Result<(), ImageError>
```

Prepare the histogram for equalization by writing cumulative counts and resetting occurrence ranks without rechecking the total.

**Arguments**

- `prefix` — Writable storage with one more entry than bins. The first is set to zero.
- `rank` — Mutable occurrence counter per bin, reset for a new sweep.

### `reductions::kurt!`

```rust
macro_rules! kurt {
    ($hist:expr $(,)?) => { ... };
}
```

Compute Pearson kurtosis from the fourth standardized moment. A Gaussian distribution has kurtosis 3.

### `reductions::mean!`

```rust
macro_rules! mean {
    ($hist:expr $(,)?) => { ... };
}
```

Return the count-weighted mean of the histogram as a Float64 value.

### `reductions::skew!`

```rust
macro_rules! skew {
    ($hist:expr $(,)?) => { ... };
}
```

Measure the asymmetry of the histogram using its standardized third moment.

### `reductions::Statistics`

```rust
pub struct Statistics {
    pub count: u64,
    pub min: f64,
    pub max: f64,
    pub sum: f64,
    pub mean: f64,
    /* private fields */
}
```

Mergeable scalar statistics with a centered sum of squares.

- `count` — Number of samples accumulated.
- `min` — Smallest observed sample.
- `max` — Largest observed sample.
- `sum` — Running sum.
- `mean` — Arithmetic mean.

**Streaming methods** · [`Statistics::merge`](#statisticsmerge)

#### `Statistics::of`

```rust
pub fn of<T: StatisticsSample>(samples: &[T]) -> Self
```

Summarize the supplied samples, excluding any padding or halos omitted by the caller.

**Arguments**

- `samples` — Active samples in this region. Exclude overlapping halos to avoid double counting.

#### `Statistics::variance`

```rust
pub fn variance(&self) -> f64
```

Return the sample variance using the count minus one as the denominator, or zero for fewer than two samples.

#### `Statistics::std_dev`

```rust
pub fn std_dev(&self) -> f64
```

Return the sample standard deviation, the square root of the sample variance.

### `reductions::StatisticsSample`

```rust
pub trait StatisticsSample: Copy {
    // Required method
    fn summarize(samples: &[Self]) -> Statistics;
}
```

Compile-time selection of a typed statistics loop.

#### `StatisticsSample::summarize`

```rust
fn summarize(samples: &[Self]) -> Statistics
```

Reduce a typed slice to a partial summary.

### `reductions::std!`

```rust
macro_rules! std {
    ($hist:expr $(,)?) => { ... };
}
```

Compute the population standard deviation of the histogram.

### `reductions::var!`

```rust
macro_rules! var {
    ($hist:expr $(,)?) => { ... };
}
```

Compute the population variance of the histogram using the total count as the denominator.

### Reductions for streaming

- [accumulate_binned_into](#reductionsaccumulate_binned_into) · [accumulate_histogram_into](#reductionsaccumulate_histogram_into) · [accumulate_projection](#reductionsaccumulate_projection) · [merge_counts_into](#reductionsmerge_counts_into)
- [Moments3](#reductionsmoments3) · [Projection](#reductionsprojection) · [Statistics::merge](#statisticsmerge)

#### `reductions::accumulate_binned_into`

```rust
pub fn accumulate_binned_into<T: Copy + Into<f64>>(
    samples: &[T],
    edges: &[f64],
    bins: &mut [u64],
) -> Result<(), ImageError>
```

Add the current samples to the existing counts of a binned histogram. Discard the partial if an increment overflows.

**Arguments**

- `samples` — Active samples in this region. Exclude overlapping halos to avoid double counting.
- `edges` — Increasing left edges in input intensity units.
- `bins` — One counter per bin in increasing sample order.

#### `reductions::accumulate_histogram_into`

```rust
pub fn accumulate_histogram_into<T: DenseSample>(
    samples: &[T],
    bins: &mut [u64],
) -> Result<(), ImageError>
```

Update the dense histogram with each sample in input order. On overflow the accumulator contains a partial update and must be discarded. Validation failures leave it untouched.

**Arguments**

- `samples` — Active samples in this region. Exclude overlapping halos to avoid double counting.
- `bins` — One counter per bin in increasing sample order.

#### `reductions::accumulate_projection`

```rust
pub fn accumulate_projection<T: Copy + Into<f64>>(
    plane: &[T],
    op: Projection,
    sum: &mut [f32],
) -> Result<(), ImageError>
```

Add one plane to a running sum projection. Transform samples in Float64, then round each term to Float32 and add it to the Float32 sum.

**Arguments**

- `plane` — Samples from the next plane along the projection axis.
- `op` — Transformation to apply before adding each sample to its running sum.
- `sum` — One running total per output pixel. Initialize to zero before the first plane.

#### `reductions::merge_counts_into`

```rust
pub fn merge_counts_into(
    counts: &[u64],
    dst: &mut [u64],
) -> Result<(), ImageError>
```

Add corresponding histogram counts into `dst`. Overflow leaves it unchanged.

**Arguments**

- `counts` — Bin populations in increasing coordinate order, including empty bins.
- `dst` — Running counts in the same bin order. All entries remain unchanged on overflow.

#### `reductions::Moments3`

```rust
#[repr(C)]
pub struct Moments3 {
    pub count: u64,
    pub sums: Vector3<f64>,
    pub products: [f64; 6],
}
```

Three ordered component sums and the symmetric upper triangle of their cross products (XX, XY, XZ, YY, YZ, ZZ). All-zero is the initial state.

- `count` — Number of samples accumulated.
- `sums` — Accumulated X, Y and Z component sums.
- `products` — Accumulated symmetric products in XX, XY, XZ, YY, YZ, ZZ order.

##### `Moments3::update`

```rust
pub fn update(&mut self, [x, y, z]: Vector3<&[f32]>) -> Result<(), ImageError>
```

Update the running covariance statistics with the next set of aligned component slices.

**Arguments**

- `[x, y, z]` — Aligned X, Y and Z components in Cartesian order.

##### `Moments3::covariance_into`

```rust
pub fn covariance_into(&self, out: &mut [f64]) -> Result<(), ImageError>
```

Compute the covariance matrix from the accumulated samples and write it in row-major order.

**Arguments**

- `out` — Nine population covariances in row-major XYZ order. Empty input is an error.

#### `reductions::Projection`

```rust
pub enum Projection {
    Identity,
    Abs,
    Square,
    SqrtAbs,
    LogAbs,
}
```

Transform applied before adding each input plane into an accumulator.

- `Identity` — Accumulate the original sample.
- `Abs` — Absolute value.
- `Square` — Multiply the sample by itself.
- `SqrtAbs` — Square root of the absolute value.
- `LogAbs` — Natural logarithm of one plus the absolute value.

#### `Statistics::merge`

```rust
pub fn merge(&mut self, other: Self) -> Result<(), ImageError>
```

Merge the next partial summary in logical order, checking count overflow.

**Arguments**

- `other` — Partial statistics for the following logical region.

## registration

- [Affine](#registrationaffine) · [distances_into](#registrationdistances_into) · [Fit](#registrationfit) · [Fit2](#registrationfit2)
- [inverse](#registrationinverse) · [Match2](#registrationmatch2) · [matching_distance](#registrationmatching_distance) · [Options](#registrationoptions)
- [Point](#registrationpoint) · [ransac_2d](#registrationransac_2d) · [register](#registrationregister) · [slice_shift](#registrationslice_shift)
- [transform](#registrationtransform)

### `registration::Affine`

```rust
pub type Affine = [[f64; 4]; 3];
```

Three rows of linear coefficients followed by a translation column.

### `registration::distances_into`

```rust
pub fn distances_into(
    points: &[Point],
    units: Point,
    dst: &mut [f64],
) -> Result<(), ImageError>
```

Write the square matrix of pairwise distances with per-axis unit scales.

**Arguments**

- `points` — XYZ positions in matrix row order.
- `units` — Distance scale for each of X, Y and Z.
- `dst` — Square row-major distance matrix, one row and column per point.

### `registration::Fit`

```rust
pub struct Fit {
    pub forward: Affine,
    pub inverse: Affine,
    pub distance: f64,
    pub iterations: usize,
    pub converged: bool,
}
```

Result of fitting fixed points to moving points.

- `forward` — Affine mapping from fixed to moving coordinates.
- `inverse` — Inverse affine map back to fixed coordinates.
- `distance` — Final matching score.
- `iterations` — Iteration count for the search.
- `converged` — Whether the stopping criterion was reached.

### `registration::Fit2`

```rust
pub struct Fit2 {
    pub rows: [[f64; 3]; 2],
    pub count: usize,
    pub error: f64,
}
```

Affine fit to a set of planar correspondences.

- `rows` — Two affine rows with translation in the last column.
- `count` — Number of inlier correspondences.
- `error` — Residual error for the accepted correspondences.

### `registration::inverse`

```rust
pub fn inverse(rows: Affine) -> Result<Affine, ImageError>
```

Invert the linear part and translation, rejecting singular maps.

**Arguments**

- `rows` — Three affine rows acting on XYZ, with a final translation column.

### `registration::Match2`

```rust
pub type Match2 = ([f64; 2], [f64; 2]);
```

Input and target XY coordinates of one correspondence.

### `registration::matching_distance`

```rust
pub fn matching_distance(a: &[Point], b: &[Point]) -> Result<f64, ImageError>
```

Compute a matching score for two point sets, returning infinity if only one is empty.

**Arguments**

- `a` — First XYZ point set.
- `b` — Second XYZ point set.

### `registration::Options`

```rust
pub struct Options {
    pub iterations: usize,
    pub linear_step: f64,
    pub translation_step: f64,
    pub minimum: f64,
    pub shrink: f64,
}
```

Parameters of the affine registration search.

- `iterations` — Iteration count for the search.
- `linear_step` — Initial step for linear coefficients.
- `translation_step` — Initial step for translation coefficients.
- `minimum` — Stopping scale of the search.
- `shrink` — Step reduction factor.

### `registration::Point`

```rust
pub type Point = [f64; 3];
```

Cartesian point ordered X, Y, Z.

### `registration::ransac_2d`

```rust
pub fn ransac_2d(
    matches: &[Match2],
    draws: &[[usize; 3]],
    max_error: f64,
    min_ratio: f64,
) -> Result<Option<Fit2>, ImageError>
```

Fit a planar affine model using caller-selected triples. Return None if no model qualifies.

**Arguments**

- `matches` — Source and target XY pairs in correspondence order.
- `draws` — Triples of correspondence indices defining candidate affine fits.
- `max_error` — Maximum fit error for an inlier in coordinate units.
- `min_ratio` — Minimum fraction of inliers required to accept a fit.

### `registration::register`

```rust
pub fn register(
    fixed: &[Point],
    moving: &[Point],
    options: Options,
) -> Result<Fit, ImageError>
```

Fit an affine mapping between the supplied point sets.

**Arguments**

- `fixed` — Reference point set in XYZ coordinates.
- `moving` — Target point set in the corresponding coordinate system.
- `options` — Search settings controlling the affine fit and stopping criteria.

### `registration::slice_shift`

```rust
pub fn slice_shift(
    fixed: View<'_, f32, 2>,
    moving: View<'_, f32, 2>,
    radius: i32,
    fraction: f64,
) -> Result<[i32; 2], ImageError>
```

Estimate an integer XY translation from a bounded search over two sections.

**Arguments**

- `fixed` — Contiguous reference plane at the origin, in YX order.
- `moving` — Contiguous plane at the origin with the same shape as `fixed`.
- `radius` — Maximum absolute displacement in pixels on each axis.
- `fraction` — Sampling fraction in (0, 1]. One tests every overlapping pixel.

### `registration::transform`

```rust
pub fn transform(rows: Affine, [x, y, z]: Point) -> Point
```

Transform an XYZ point using the supplied affine mapping.

**Arguments**

- `rows` — Three affine rows acting on XYZ, with a final translation column.
- `[x, y, z]` — Coordinates of one point, in XYZ order.

## resampling

**Whole images and shared types** · [Streaming](#resampling-for-streaming)

- [affine_into](#resamplingaffine_into) · [crop_into](#resamplingcrop_into) · [Euler2D](#resamplingeuler2d) · [euler_2d_into](#resamplingeuler_2d_into)
- [Exterior](#resamplingexterior) · [float_bounds](#resamplingfloat_bounds) · [FloatSample](#resamplingfloatsample) · [Interpolation](#resamplinginterpolation)
- [Mapping](#resamplingmapping) · [Options](#resamplingoptions) · [resample_2d_into](#resamplingresample_2d_into) · [resample_into](#resamplingresample_into)
- [resample_strided_into](#resamplingresample_strided_into) · [resize_into](#resamplingresize_into) · [SamplingPixel](#resamplingsamplingpixel) · [Spline](#resamplingspline)

### `resampling::affine_into`

```rust
pub fn affine_into(
    src: View<'_, f32, 3>,
    rows: [[f64; 4]; 3],
    background: f32,
    dst: ViewMut<'_, f32, 3>,
) -> Result<(), ImageError>
```

Resample a volume by mapping output coordinates back to the source with an affine transform. Use a constant value outside the image.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `rows` — Three affine rows acting on XYZ, with a final translation column.
- `background` — Intensity used when the interpolation support falls outside the source.
- `dst` — Writable view of the target shape, with one result per output position.

### `resampling::crop_into`

```rust
pub fn crop_into<T: Copy>(
    src: View<'_, T, 3>,
    offset: [u64; 3],
    dst: ViewMut<'_, T, 3>,
) -> Result<(), ImageError>
```

Copy the box starting at the ZYX offset into the entire destination.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `offset` — Nonnegative ZYX input coordinates corresponding to the global output origin.
- `dst` — Writable view of the target shape, with one result per output position.

### `resampling::Euler2D`

```rust
pub struct Euler2D {
    pub center: [f64; 2],
    pub radians: f64,
    pub translation: [f64; 2],
    pub inverse: bool,
}
```

Rotation and translation of a single XY plane.

- `center` — Rotation center in X, Y coordinates.
- `radians` — Signed rotation angle in radians.
- `translation` — Horizontal and vertical displacement.
- `inverse` — Apply the inverse transform when set.

### `resampling::euler_2d_into`

```rust
pub fn euler_2d_into<T: Scalar>(
    src: View<'_, T, 2>,
    transform: Euler2D,
    mode: Interpolation,
    dst: ViewMut<'_, T, 2>,
) -> Result<(), ImageError>
```

Apply a planar Euler transform about a specified center with zero exterior. Both planes are contiguous, zero-origin YX views.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `transform` — Rotation center, angle and translation in XY coordinates.
- `mode` — Nearest or linear interpolation between grid samples.
- `dst` — Writable view of the target shape, with one result per output position.

### `resampling::Exterior`

```rust
pub enum Exterior {
    Constant,
    Nearest,
    GridConstant,
}
```

Rule for sampling beyond the original array.

- `Constant` — Return the fill value when a coordinate is outside the closed center domain.
- `Nearest` — Clamp each coordinate to the nearest valid index.
- `GridConstant` — Use the fill value for each exterior tap separately.

### `resampling::float_bounds`

```rust
pub fn float_bounds<T: FloatSample>(
    values: &[T],
) -> Result<(f64, f64, bool, bool), ImageError>
```

Return finite minimum and maximum, nonfinite flag and negative-zero flag. Reject empty input. Both extrema are NaN if all samples are nonfinite.

**Arguments**

- `values` — Nonempty slice of floating samples to scan.

### `resampling::FloatSample`

```rust
pub trait FloatSample: Scalar { }
```

Floating samples with a native-width bounds scan.

### `resampling::Interpolation`

```rust
pub enum Interpolation {
    Nearest,
    Linear,
}
```

Rule for evaluating fractional sample positions.

- `Nearest` — Select the closest grid sample.
- `Linear` — Interpolate linearly along each spatial axis (bilinear in 2D, trilinear in 3D).

### `resampling::Mapping`

```rust
pub enum Mapping<'a> {
    Zoom {
        grid: bool,
    },
    Affine([[f64; 4]; 3]),
    Shear([[f64; 3]; 3]),
    Points(Option<&'a [f64]>, &'a [f64], &'a [f64]),
}
```

Output-to-input coordinate rule in array order.

- `Zoom` — Scale the axes independently between shapes.

**Fields**
- `Zoom.field.grid` — Align pixel extents when true or endpoint centers when false.
- `Affine` — Rows [Z, Y, X, offset].
- `Shear` — Linspace amplitudes indexed by displaced axis, then driving axis.
- `Points` — An absent leading axis denotes a YX image.

### `resampling::Options`

```rust
pub struct Options {
    pub interpolation: Interpolation,
    pub exterior: Exterior,
    pub fill: f64,
}
```

Spatial interpolation and constant-fill settings.

- `interpolation` — Nearest or linear interpolation of source samples.
- `exterior` — Physical boundary rule.
- `fill` — Finite exterior sample for constant modes.

### `resampling::resample_2d_into`

```rust
pub fn resample_2d_into<T: Scalar>(
    src: View<'_, T, 2>,
    spacing: [f64; 2],
    mode: Interpolation,
    dst: ViewMut<'_, T, 2>,
) -> Result<(), ImageError>
```

Resample a contiguous, zero-origin YX plane at the requested XY spacing. Use nearest or bilinear interpolation with zero exterior.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `spacing` — Positive horizontal and vertical sampling steps in input pixels, in that order.
- `mode` — Nearest or linear interpolation between grid samples.
- `dst` — Writable view of the target shape, with one result per output position.

### `resampling::resample_into`

```rust
pub fn resample_into<T: SamplingPixel>(
    src: View<'_, T, 3>,
    mapping: Mapping<'_>,
    options: Options,
    dst: ViewMut<'_, T, 3>,
) -> Result<(), ImageError>
```

Interpolate the source image at the positions specified by the mapping. Write directly to the destination without allocating a coordinate grid.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `mapping` — Output-to-input coordinate rule in array order.
- `options` — Interpolation method, exterior rule and constant fill value.
- `dst` — Writable view of the target shape, with one result per output position.

### `resampling::resample_strided_into`

```rust
pub fn resample_strided_into<T: SamplingPixel>(
    src: &[T],
    shape: Shape<3>,
    strides: [usize; 3],
    mapping: Mapping<'_>,
    options: Options,
    dst: ViewMut<'_, T, 3>,
) -> Result<(), ImageError>
```

Sample borrowed positive-stride source storage. Strides count ZYX elements.

**Arguments**

- `src` — Borrowed storage beginning at the first logical sample, including gaps between rows.
- `shape` — Logical image dimensions in array order, fastest axis last.
- `strides` — Distance in elements between adjacent samples along each logical axis.
- `mapping` — Output-to-input coordinate rule in array order.
- `options` — Interpolation method, exterior rule and constant fill value.
- `dst` — Writable view of the target shape, with one result per output position.

### `resampling::resize_into`

```rust
pub fn resize_into<T: Scalar>(
    src: View<'_, T, 3>,
    mode: Interpolation,
    dst: ViewMut<'_, T, 3>,
) -> Result<(), ImageError>
```

Resize to the destination extents using endpoint-aligned coordinates. `Interpolation::Linear` is trilinear for a volume.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `mode` — Nearest or linear interpolation between grid samples.
- `dst` — Writable view of the target shape, with one result per output position.

```rust
use chunkprocessing::{Shape, resampling::{self, Interpolation}, View, ViewMut};
let src = View::new(&[0u8, 10], Shape::new([1,1,2])?)?;
let mut out = [99; 3];
resampling::resize_into(src, Interpolation::Linear, ViewMut::new(&mut out, Shape::new([1,1,3])?)?)?;
assert_eq!(out, [0,5,10]);
```

### `resampling::SamplingPixel`

```rust
pub trait SamplingPixel: Resample { }
```

Sample types supported by `resample_into` and `resample_strided_into`. Int64 and UInt64 support only `Mapping::Points`, zero fill and constant or nearest exterior. Linear ties round away from zero.

### `resampling::Spline`

```rust
pub struct Spline {
    pub rank: usize,
    pub order: u8,
    pub exterior: Exterior,
    pub fill: f64,
}
```

Prefilter and evaluate a centered cardinal spline with a single coefficient field.

- `rank` — Number of real spatial axes, two or three.
- `order` — Polynomial degree from two through five.
- `exterior` — Physical boundary rule.
- `fill` — Finite exterior sample for constant modes.

#### `Spline::required_workspace`

```rust
pub fn required_workspace(&self, shape: Shape<3>) -> Result<usize, ImageError>
```

Return the scratch length in Float64 coefficients needed for spline interpolation, including the border extension on real axes.

**Arguments**

- `shape` — Logical image dimensions in array order, fastest axis last.

#### `Spline::resample_into`

```rust
pub fn resample_into<T: Scalar>(
    &self,
    src: View<'_, T, 3>,
    mapping: Mapping<'_>,
    work: &mut [f64],
    dst: ViewMut<'_, T, 3>,
) -> Result<(), ImageError>
```

Populate the coefficient field from source samples and interpolate directly into the output.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `mapping` — Output-to-input coordinate rule in array order.
- `work` — Float64 coefficient storage sized by required_workspace for the input shape.
- `dst` — Writable view of the target shape, with one result per output position.

#### `Spline::resample_strided_into`

```rust
pub fn resample_strided_into<T: Scalar>(
    &self,
    src: &[T],
    shape: Shape<3>,
    strides: [usize; 3],
    mapping: Mapping<'_>,
    work: &mut [f64],
    dst: ViewMut<'_, T, 3>,
) -> Result<(), ImageError>
```

Sample borrowed positive-stride source storage. Strides count ZYX elements.

**Arguments**

- `src` — Borrowed storage beginning at the first logical sample, including gaps between rows.
- `shape` — Logical image dimensions in array order, fastest axis last.
- `strides` — Distance in elements between adjacent samples along each logical axis.
- `mapping` — Output-to-input coordinate rule in array order.
- `work` — Float64 coefficient storage sized by required_workspace for the input shape.
- `dst` — Writable view of the target shape, with one result per output position.

### Resampling for streaming

- [affine_windowed_into](#resamplingaffine_windowed_into) · [crop_windowed_into](#resamplingcrop_windowed_into) · [resize_pair_into](#resamplingresize_pair_into) · [resize_windowed_into](#resamplingresize_windowed_into)

#### `resampling::affine_windowed_into`

```rust
pub fn affine_windowed_into(
    src: Window<'_, f32, 3>,
    rows: [[f64; 4]; 3],
    background: f32,
    dst: ViewMut<'_, f32, 3>,
) -> Result<(), ImageError>
```

Resample an output region by mapping global coordinates into a borrowed input window.

**Arguments**

- `src` — Logical source with all interior neighbors required for the destination region.
- `rows` — Three affine rows acting on XYZ, with a final translation column.
- `background` — Intensity used when the interpolation support falls outside the source.
- `dst` — Output view defining the requested global region.

#### `resampling::crop_windowed_into`

```rust
pub fn crop_windowed_into<T: Copy>(
    src: Window<'_, T, 3>,
    offset: [u64; 3],
    dst: ViewMut<'_, T, 3>,
) -> Result<(), ImageError>
```

Copy the input region at the output origin plus a ZYX offset into the destination.

**Arguments**

- `src` — Logical source with all interior neighbors required for the destination region.
- `offset` — Nonnegative ZYX input coordinates corresponding to the global output origin.
- `dst` — Output view defining the requested global region.

#### `resampling::resize_pair_into`

```rust
pub fn resize_pair_into<T: Scalar>(
    [lower, upper]: [View<'_, T, 2>; 2],
    [sx, sy]: [f64; 2],
    fraction: f64,
    mode: Interpolation,
    dst: ViewMut<'_, T, 2>,
) -> Result<(), ImageError>
```

Resample two independent XY planes and interpolate between them at the requested Z fraction. Both inputs and the destination are contiguous, zero-origin YX planes. XY coordinates use explicit `[sx, sy]` spacing and zero exterior.

**Arguments**

- `[lower, upper]` — Two source planes of identical shape, in increasing Z order.
- `[sx, sy]` — Positive X and Y steps in source pixels.
- `fraction` — Weight of the upper plane from zero to one. Nearest selects the upper plane at one half.
- `mode` — Nearest or linear interpolation between grid samples.
- `dst` — Writable view of the target shape, with one result per output position.

#### `resampling::resize_windowed_into`

```rust
pub fn resize_windowed_into<T: Scalar>(
    src: Window<'_, T, 3>,
    shape: Shape<3>,
    mode: Interpolation,
    dst: ViewMut<'_, T, 3>,
) -> Result<(), ImageError>
```

Resize using global endpoint coordinates and the selected interpolation rule.

**Arguments**

- `src` — Logical source with all interior neighbors required for the destination region.
- `shape` — Global target dimensions used for endpoint alignment, including unrequested planes.
- `mode` — Nearest or linear interpolation between grid samples.
- `dst` — Output view defining the requested global region.

## types

**Whole images and shared types** · [Streaming](#types-for-streaming)

- [BinaryView](#typesbinaryview) · [BinaryViewMut](#typesbinaryviewmut) · [Boundary](#typesboundary) · [Comparison](#typescomparison)
- [ComparisonOperand](#typescomparisonoperand) · [Complex](#typescomplex) · [Complex32](#typescomplex32) · [Complex64](#typescomplex64)
- [complex_from_cartesian_into](#typescomplex_from_cartesian_into) · [complex_from_polar_into](#typescomplex_from_polar_into) · [ImageError](#typesimageerror) · [OrderedSample](#typesorderedsample)
- [RankOutput](#typesrankoutput) · [Region](#typesregion) · [Scalar](#typesscalar) · [Shape](#typesshape)
- [SymmetricMatrix3](#typessymmetricmatrix3) · [Vector3](#typesvector3) · [View](#typesview) · [ViewMut](#typesviewmut)

### `types::BinaryView`

```rust
pub struct BinaryView<'a, const D: usize> { /* private fields */ }
```

Borrow a byte or packed mask for the lifetime `'a`.

Rust infers the number of axes `D` from the `Shape` passed to `Self::bytes` or `Self::packed`. For example, `[depth, height, width]` gives a three-dimensional mask even when depth is one. The last axis counts pixels in each row for both representations.

Any nonzero byte is foreground. Use `Self::canonical` to require only zero and one. Each `u64` holds up to 64 pixels, low bit first. Here the first and third pixels are foreground, so bits 0 and 2 are set.

```rust
use chunkprocessing::{BinaryView, BinaryViewMut, Shape};
let shape = Shape::new([1, 1, 3])?;
let mask = BinaryView::bytes(&[2, 0, 255], shape)?;
let mut packed_mask = [0u64];
let dst = BinaryViewMut::packed(&mut packed_mask, shape)?;
mask.copy_into(dst)?;
assert_eq!(packed_mask, [0b101]);
```

#### `BinaryView::shape`

```rust
pub fn shape(&self) -> Shape<D>
```

Return the mask dimensions in pixels, excluding packed row padding.

#### `BinaryView::bytes`

```rust
pub fn bytes(data: &'a [u8], shape: Shape<D>) -> Result<Self, ImageError>
```

Interpret any nonzero byte as true, including NumPy Boolean storage.

**Arguments**

- `data` — One byte per pixel in complete rows. Any nonzero value is foreground.
- `shape` — Logical pixel dimensions, with X last. The buffer must match exactly.

#### `BinaryView::canonical`

```rust
pub fn canonical(data: &'a [u8], shape: Shape<D>) -> Result<Self, ImageError>
```

Borrow a byte mask after verifying that every pixel is zero or one.

**Arguments**

- `data` — One byte per pixel in complete rows, with values restricted to 0 and 1.
- `shape` — Logical pixel dimensions, with X last. The buffer must match exactly.

#### `BinaryView::packed`

```rust
pub fn packed(data: &'a [u64], shape: Shape<D>) -> Result<Self, ImageError>
```

Borrow packed pixels and check that each row ends with zero padding.

**Arguments**

- `data` — Each row contains `ceil(width / 64)` values of type `u64`, low bit first.
- `shape` — Logical pixel dimensions, with X last. The buffer must match exactly.

#### `BinaryView::count`

```rust
pub fn count(self) -> u64
```

Count the foreground pixels in the mask without applying physical voxel scaling.

#### `BinaryView::copy_into`

```rust
pub fn copy_into(self, dst: BinaryViewMut<'_, D>) -> Result<(), ImageError>
```

Convert or copy a mask into a destination of the same shape. Byte output is canonical.

**Arguments**

- `dst` — Writable view of the target shape, with one result per output position.

#### `BinaryView::not_into`

```rust
pub fn not_into(self, dst: BinaryViewMut<'_, D>) -> Result<(), ImageError>
```

Write the logical complement in the same representation.

**Arguments**

- `dst` — Writable view of the target shape, with one result per output position.

#### `BinaryView::logic_into`

```rust
pub fn logic_into(
    self,
    rhs: Self,
    op: Logic,
    dst: BinaryViewMut<'_, D>,
) -> Result<(), ImageError>
```

Combine the two masks pixel by pixel using the chosen Boolean operation. All three views must use the same representation.

**Arguments**

- `rhs` — Right operand with matching logical shape and representation.
- `op` — Boolean operation. Difference selects foreground in `self` only where `rhs` is false.
- `dst` — Writable view of the target shape, with one result per output position.

### `types::BinaryViewMut`

```rust
pub struct BinaryViewMut<'a, const D: usize> { /* private fields */ }
```

Borrow a writable byte or packed mask for the lifetime `'a`.

Rust infers `D` from the destination `Shape`. Use the same logical pixel dimensions as the input, including singleton axes. Operations overwrite all active bits and clear packed row padding.

#### `BinaryViewMut::shape`

```rust
pub fn shape(&self) -> Shape<D>
```

Return the mask dimensions in pixels, excluding packed row padding.

#### `BinaryViewMut::bytes`

```rust
pub fn bytes(data: &'a mut [u8], shape: Shape<D>) -> Result<Self, ImageError>
```

Borrow an exact active span of writable bytes.

**Arguments**

- `data` — One writable byte per pixel in complete rows. Outputs are always 0 or 1.
- `shape` — Logical pixel dimensions, with X last. The buffer must match exactly.

#### `BinaryViewMut::packed`

```rust
pub fn packed(data: &'a mut [u64], shape: Shape<D>) -> Result<Self, ImageError>
```

Borrow writable `u64` storage for packed pixels. Initial padding is ignored.

**Arguments**

- `data` — Each row contains `ceil(width / 64)` values of type `u64`, low bit first.
- `shape` — Logical pixel dimensions, with X last. The buffer must match exactly.

### `types::Boundary`

```rust
pub enum Boundary {
    Zero,
    Reflect,
    Mirror,
    Nearest,
    Periodic,
    Constant,
}
```

Map samples outside the physical image. Interior chunk seams use real neighbors. A rectangular window in global coordinates must span any axis that wraps. For streamed local filters, the caller can instead supply wrapped neighbors in order, number the borrowed views locally and request only the center.

- `Zero` — Treat exterior samples as zero, regardless of the configured fill value.
- `Reflect` — Reflect and repeat the edge sample.
- `Mirror` — Reflect about the edge sample without repeating it.
- `Nearest` — Clamp each coordinate to the nearest valid index.
- `Periodic` — Repeat the axis periodically. On an axis of length four, position −1 reads index 3 and position 4 reads index 0.
- `Constant` — Supply the configured exterior value, or zero when no value is specified.

#### `Boundary::map`

```rust
pub fn map(self, index: i128, length: u64) -> Option<u64>
```

Map a signed sample position to an index on the physical image axis.

Positions inside the axis keep their index. Outside it, `Zero` and `Constant` return `None` so the caller can supply the fill value, and `Reflect` folds the position back into the image, repeating each edge sample. An empty axis always returns `None`.

**Arguments**

- `index` — Signed sample position before applying the exterior rule.
- `length` — Physical length of this axis. Zero has no valid sample.

```rust
use chunkprocessing::Boundary;
assert_eq!(Boundary::Periodic.map(-1, 4), Some(3));
assert_eq!(Boundary::Zero.map(-1, 4), None);
assert_eq!(Boundary::Reflect.map(-1, 4), Some(0));
assert_eq!(Boundary::Reflect.map(4, 4), Some(3));
assert_eq!(Boundary::Reflect.map(5, 4), Some(2));
```

### `types::Comparison`

```rust
pub enum Comparison {
    Equal,
    NotEqual,
    Less,
    LessOrEqual,
    Greater,
    GreaterOrEqual,
}
```

Compare each source sample with a threshold or the corresponding sample of another image.

The source is always the left operand. Comparisons use the source type’s partial ordering. Signed zeros compare equal. With a NaN on either side, only `Self::NotEqual` is true.

- `Equal` — Equal to the right operand (`==`).
- `NotEqual` — Unequal to the right operand (`!=`).
- `Less` — Strictly less than the right operand (`<`).
- `LessOrEqual` — Less than or equal to the right operand (`<=`).
- `Greater` — Strictly greater than the right operand (`>`).
- `GreaterOrEqual` — Greater than or equal to the right operand (`>=`).

### `types::ComparisonOperand`

```rust
pub trait ComparisonOperand<T, const D: usize, Dest>: Compare<T, D, Dest> { }
```

A scalar threshold or a second image for `View::compare_into`.

Pass either operand directly. This sealed trait is only needed as a bound when writing a generic function. `Dest` is the output view type.

### `types::Complex`

```rust
#[repr(C)]
pub struct Complex<T> {
    pub re: T,
    pub im: T,
}
```

The real and imaginary components are `re` and `im`. Use `Complex::new(re, im)` or the precision aliases `Complex32` and `Complex64`. See [num-complex](https://docs.rs/num-complex/0.4.6/num_complex/struct.Complex.html) for methods.

### `types::Complex32`

```rust
pub type Complex32 = Complex<f32>;
```

One single-precision complex sample. All spectral helpers and FFT plans borrow this type directly. Its two Float32 fields `re` and `im` occupy eight consecutive bytes, matching NumPy `complex64`.

- `re` — Real portion of the complex number
- `im` — Imaginary portion of the complex number

### `types::Complex64`

```rust
pub type Complex64 = Complex<f64>;
```

A double-precision complex sample with Float64 fields `re` and `im`. Use for storage and arithmetic. Current FFT kernels accept `Complex32`.

- `re` — Real portion of the complex number
- `im` — Imaginary portion of the complex number

### `types::complex_from_cartesian_into`

```rust
pub fn complex_from_cartesian_into(
    real: &[f64],
    imaginary: &[f64],
    dst: &mut [Complex32],
) -> Result<(), ImageError>
```

Combine real and imaginary channels into a caller-owned array of complex samples.

For a single sample use `Complex32::new`. This function pairs corresponding entries in one pass without allocating. All three slices must have equal lengths. A length mismatch returns `ImageError::Buffer` before any writes.

**Arguments**

- `real` — Real components in sample order.
- `imaginary` — Imaginary components in the same order.
- `dst` — One `Complex32` per pair. Each component rounds once to Float32.

```rust
use chunkprocessing::types::{complex_from_cartesian_into, Complex32};
let mut samples = [Complex32::default(); 2];
complex_from_cartesian_into(&[3., 1.], &[4., -2.], &mut samples)?;
assert_eq!(samples[0], Complex32::new(3., 4.));
```

### `types::complex_from_polar_into`

```rust
pub fn complex_from_polar_into(
    magnitude: &[f64],
    phase: &[f64],
    dst: &mut [Complex32],
) -> Result<(), ImageError>
```

Convert magnitudes and phase angles into a caller-owned array of complex samples.

For a single sample use `Complex32::from_polar`. This function computes `(r cos θ, r sin θ)` in Float64 without allocating. All three slices must have equal lengths. A mismatch returns `ImageError::Buffer` before any writes.

**Arguments**

- `magnitude` — Radial factors `r` in sample order.
- `phase` — Angles `θ` in radians in the same order.
- `dst` — One `Complex32` per pair. Each component rounds once to Float32.

### `types::ImageError`

```rust
pub enum ImageError {
    Rank,
    Extent,
    Overflow,
    Bounds,
    Layout,
    Buffer,
    Axis,
    Window,
    Coverage,
    Kernel,
    Radius,
    Workspace,
}
```

A validation or storage failure in a numerical operation.

Use `Result<T, ImageError>` to propagate failures with `?` across image views, morphology, convolution and other numerical operations. Match on the variant to decide how to recover.

- `Rank` — Unsupported number of dimensions.
- `Extent` — An extent or count is outside its allowed range.
- `Overflow` — A coordinate, count or allocation size is unrepresentable.
- `Bounds` — A requested coordinate or region is outside the domain.
- `Layout` — Strides, ordering or shape violate the layout contract.
- `Buffer` — A supplied slice has the wrong length.
- `Axis` — An axis index is out of range.
- `Window` — The input pieces do not form a valid window.
- `Coverage` — Input data needed for an output location is missing.
- `Kernel` — The kernel or numerical parameters are invalid.
- `Radius` — The structuring element does not support the requested radius.
- `Workspace` — Temporary storage is insufficient or could not be reserved.

### `types::OrderedSample`

```rust
pub trait OrderedSample: RankOutput<Self> {
    const LEAST: Self;
    const GREATEST: Self;

    // Required methods
    fn lower(self, other: Self) -> Self;
    fn higher(self, other: Self) -> Self;
    fn nonzero(self) -> bool;
}
```

Operations that need only ordering or a zero test, without real arithmetic.

#### `OrderedSample::LEAST`

```rust
const LEAST: Self
```

Minimum representable sample under this ordering.

#### `OrderedSample::GREATEST`

```rust
const GREATEST: Self
```

Maximum representable sample under this ordering.

#### `OrderedSample::lower`

```rust
fn lower(self, other: Self) -> Self
```

Select the lower sample (total order for floats).

#### `OrderedSample::higher`

```rust
fn higher(self, other: Self) -> Self
```

Select the higher sample (total order for floats).

#### `OrderedSample::nonzero`

```rust
fn nonzero(self) -> bool
```

Classify foreground directly in storage precision.

### `types::RankOutput`

```rust
pub trait RankOutput<T>: Copy + Sealed<T> { }
```

A supported destination type for rank filters on samples of type `T`.

The destination view determines the output type. You only need this bound when writing a generic filter. All `OrderedSample` types support same-type output. Signed and unsigned 8-, 16- and 32-bit integers also support `f32` and `f64` output. Selection uses source precision throughout and converts the winning sample once at the end.

This trait is sealed. ChunkProcessing supplies the supported combinations.

### `types::Region`

```rust
pub struct Region<const D: usize> { /* private fields */ }
```

A box in the global sample grid, closed at the origin and open at the end.

On every axis, a sample belongs to the region when `origin[i] <= coordinate[i] < end[i]`. For example, a region starting at X = 5 with width 3 contains X = 5, 6 and 7. A region starting at X = 8 can touch it without sharing a sample.

#### `Region::new`

```rust
pub fn new(origin: [u64; D], shape: Shape<D>) -> Result<Self, ImageError>
```

Create a region from its inclusive origin and shape. The exclusive end is the origin plus the shape’s extents. Return an error on overflow.

**Arguments**

- `origin` — Inclusive lower coordinates in the global image.
- `shape` — Logical dimensions of this region, X last.

#### `Region::origin`

```rust
pub fn origin(self) -> [u64; D]
```

Return the inclusive lower coordinate of the region on each axis.

#### `Region::end`

```rust
pub fn end(self) -> [u64; D]
```

Return the exclusive upper coordinate of the region on each axis.

#### `Region::shape`

```rust
pub fn shape(self) -> Shape<D>
```

Return the shape of the region, measured in samples along each axis.

#### `Region::intersection`

```rust
pub fn intersection(self, other: Self) -> Option<Self>
```

Return the region of shared samples, or `None` if there are none. If one region ends where the other begins on any axis, they share no samples, even if they overlap on every other axis.

**Arguments**

- `other` — Second region in the same global coordinate system.

#### `Region::expand`

```rust
pub fn expand(self, halo: Halo<D>, domain: Shape<D>) -> Result<Self, ImageError>
```

Extend both sides by the requested halo and clip to the physical domain.

**Arguments**

- `halo` — Required lower and upper support along each axis.
- `domain` — Full physical image shape, including parts outside the borrowed region.

### `types::Scalar`

```rust
pub trait Scalar:
    Copy
    + Default
    + Into<f64>
    + Store {
    const LOW: Self;
    const HIGH: Self;
    const EXACT_IN_F32: bool = false;
    const IS_INTEGER: bool = false;

    // Required methods
    fn min_sample(self, other: Self) -> Self;
    fn max_sample(self, other: Self) -> Self;
}
```

A scalar image sample with a defined ordering and a lossless conversion to Float64.

Use this bound for generic arithmetic on 8-, 16- or 32-bit integers and on `f32` or `f64`. For ordering and foreground tests alone, `OrderedSample` also supports 64-bit integers. Each operation defines its working precision and rounding. To convert an image explicitly, use `crate::intensity::saturating_cast_into`.

The private `Store` bound seals this trait. Generic callers need only `T: Scalar` to use the supported sample types.

#### `Scalar::LOW`

```rust
const LOW: Self
```

Least sample under this type’s ordering.

#### `Scalar::HIGH`

```rust
const HIGH: Self
```

Greatest sample under this type’s ordering.

#### `Scalar::EXACT_IN_F32`

```rust
const EXACT_IN_F32: bool = false
```

Whether every sample can be represented in Float32 without rounding.

#### `Scalar::IS_INTEGER`

```rust
const IS_INTEGER: bool = false
```

Integer storage has neither signed zeros nor nonfinite samples.

#### `Scalar::min_sample`

```rust
fn min_sample(self, other: Self) -> Self
```

Select the lower sample under the storage ordering.

#### `Scalar::max_sample`

```rust
fn max_sample(self, other: Self) -> Self
```

Select the higher sample under the storage ordering.

### `types::Shape`

```rust
pub struct Shape<const D: usize>(/* private fields */);
```

The lengths of one to four logical axes, X last.

Rust infers `D` from the length of the array passed to `Self::new`. A plane of shape `[height, width]` has type `Shape<2>`. A volume of shape `[1, height, width]` has type `Shape<3>` and retains its Z axis. The full pixel count only needs to fit in `usize` for resident storage.

#### `Shape::new`

```rust
pub fn new(extents: [u64; D]) -> Result<Self, ImageError>
```

Validate one to four positive extents in logical axis order.

**Arguments**

- `extents` — Positive axis lengths in logical array order, last axis fastest.

#### `Shape::extents`

```rust
pub fn extents(self) -> [u64; D]
```

Return the length of each image axis in logical order.

#### `Shape::elements`

```rust
pub fn elements(self) -> Result<usize, ImageError>
```

Return the total number of elements in the shape by multiplying all axis lengths. For example, a volume of shape `[2, 3, 4]` contains 24 voxels. Return `ImageError::Overflow` if the count exceeds `usize::MAX`.

### `types::SymmetricMatrix3`

```rust
pub struct SymmetricMatrix3<C> {
    pub xx: C,
    pub xy: C,
    pub xz: C,
    pub yy: C,
    pub yz: C,
    pub zz: C,
}
```

A symmetric 3 × 3 matrix uses Cartesian XYZ order for rows and columns. It stores just the upper triangle, so `xy` also gives the value at `yx`.

`C` is the type of each component, such as `xx` or `xy`. For one matrix, `C` can be a single number such as `f64`.

```rust
use chunkprocessing::SymmetricMatrix3;

// One real matrix with rows [4, 1, 2], [1, 5, 3] and [2, 3, 6].
let matrix = SymmetricMatrix3::<f64> {
    xx: 4., xy: 1., xz: 2.,
            yy: 5., yz: 3.,
                    zz: 6.,
};
assert_eq!(matrix.into_array(), [4., 1., 2., 5., 3., 6.]);
```

For a field of matrices, `C` can be a buffer such as `Vec<f32>`. Each buffer holds one component across all voxels. For example, `xy[i]` is the XY entry of the matrix at voxel `i`. Component volumes share the same `[z, y, x]` spatial indexing. Use `Self::as_slices` or `Self::as_mut_slices` to lend the six buffers to a kernel without copying them.

- `xx` — X diagonal.
- `xy` — XY and YX.
- `xz` — XZ and ZX.
- `yy` — Y diagonal.
- `yz` — YZ and ZY.
- `zz` — Z diagonal.

#### `SymmetricMatrix3::from_array`

```rust
pub fn from_array(entries: [C; 6]) -> Self
```

Build a symmetric matrix from its upper triangle, read row by row.

**Arguments**

- `entries` — Six components in the order `[xx, xy, xz, yy, yz, zz]`. Symmetry supplies the remaining three entries.

```rust
use chunkprocessing::SymmetricMatrix3;

let matrix = SymmetricMatrix3::from_array([4., 1., 2., 5., 3., 6.]);
assert_eq!(matrix.yz, 3.);
```

#### `SymmetricMatrix3::into_array`

```rust
pub fn into_array(self) -> [C; 6]
```

Return the upper triangle in the order `[xx, xy, xz, yy, yz, zz]`. This reverses `Self::from_array` without copying borrowed samples.

#### `SymmetricMatrix3::as_slices`

```rust
pub fn as_slices<T>(&self) -> SymmetricMatrix3<&[T]>
where
    C: AsRef<[T]>,
```

Return a matrix field that borrows all six component buffers for reading.

A Rust slice `&[T]` gives access to a contiguous sequence of samples and its length. Here `C` is the buffer type and `T` is the type of one sample. The bound `C: AsRef<[T]>` means the buffer can provide such a slice. This lets one kernel read arrays, vectors and existing slices without allocating or copying samples.

```rust
use chunkprocessing::SymmetricMatrix3;

const VOXELS: usize = 2;
let mut field = SymmetricMatrix3::from_array([[0.0f32; VOXELS]; 6]);
field.xy = [1., 3.];
let input = field.as_slices(); // C is [f32; VOXELS], T is f32.
let xy: &[f32] = input.xy;
assert_eq!(xy, &[1., 3.]);
assert_eq!(xy.as_ptr(), field.xy.as_ptr());
```

#### `SymmetricMatrix3::as_mut_slices`

```rust
pub fn as_mut_slices<T>(&mut self) -> SymmetricMatrix3<&mut [T]>
where
    C: AsMut<[T]>,
```

Return a matrix field that borrows all six component buffers for writing.

`C: AsMut<[T]>` means each buffer of type `C` can provide an exclusive slice `&mut [T]` of samples of type `T`. A kernel writes directly into the original buffers. Once the writable borrow ends, you can read the results through `Self::as_slices` without allocating or copying samples.

```rust
use chunkprocessing::{linear_algebra::outer_product3_into, SymmetricMatrix3};
use chunkprocessing::keypoints::{tensor_response3_into, TensorResponse};

// Two voxels, each with its own XYZ vector and resulting matrix.
const VOXELS: usize = 2;
let mut t = SymmetricMatrix3 {
    xx: [0.; VOXELS], xy: [0.; VOXELS], xz: [0.; VOXELS],
    yy: [0.; VOXELS], yz: [0.; VOXELS], zz: [0.; VOXELS],
};
let output: SymmetricMatrix3<&mut [f32]> = t.as_mut_slices();
outer_product3_into([&[2., 1.], &[-3., 0.], &[5., 1.]], output)?;
assert_eq!(t.yz, [-15., 0.]);
let mut score = [0.; VOXELS];
tensor_response3_into(t.as_slices(), TensorResponse::Forstner, &mut score)?;
assert_eq!(score, [0., 0.]); // Rank-one matrices have zero determinant.
```

### `types::Vector3`

```rust
pub type Vector3<C> = [C; 3];
```

Components in Cartesian order `[x, y, z]`, independent of spatial indexing.

For a gradient field, pass `[dx, dy, dz]`. Use the same `[z, y, x]` index in each component volume to read the vector at one voxel.

Use `Vector3<f32>` for one vector, `Vector3<&[f32]>` for three borrowed component buffers or `Vector3<ViewMut<f32, 3>>` for a gradient destination. This is an array. The kernel checks the lengths or positions of the components, which can come from independent allocations.

```rust
use chunkprocessing::{linear_algebra::magnitude_into, Vector3};
let field: Vector3<&[f32]> = [&[3., 0.], &[4., 0.], &[0., 2.]];
let mut lengths = [0.; 2];
magnitude_into(field, &mut lengths)?;
assert_eq!(lengths, [5., 2.]);
```

### `types::View`

```rust
pub struct View<'a, T, const D: usize> { /* private fields */ }
```

Borrow a 1D–4D image for reading, with optional gaps between rows, planes or volumes.

#### `View::compare_into`

```rust
pub fn compare_into<Dest>(
    self,
    rhs: impl ComparisonOperand<T, D, Dest>,
    comparison: Comparison,
    dst: Dest,
) -> Result<(), ImageError>
```

Compare each sample with a scalar threshold or the corresponding sample of another image.

For a scalar threshold, a `crate::ViewMut` of bytes allows strided input and output. A `BinaryViewMut` supports scalar or image comparisons with contiguous inputs and byte or packed output. Packed output uses at most 1 KiB of local mask storage.

All views must start at the origin and have the same shape. Unused trailing samples are ignored. Use `crate::Window::compare_into` to write part of an image or read across independently allocated views.

**Arguments**

- `rhs` — One value of type `T` (requires `Copy`) or another view with the same sample type and shape. A scalar is reused without allocating an image.
- `comparison` — Test the source sample against the right operand. With a NaN on either side only `NotEqual` passes.
- `dst` — A `ViewMut<u8, D>` for scalar thresholding, or a `BinaryViewMut<D>` for either form. Each passing sample writes 1 and every other sample writes 0.

```rust
use chunkprocessing::{Comparison, BinaryViewMut, Shape, View};
let shape = Shape::new([3])?;
let a = View::new(&[2u8, 0, 255], shape)?;
let b = View::new(&[255u8, 0, 255], shape)?;
let mut mask = [0; 3];
a.compare_into(2, Comparison::Greater, BinaryViewMut::bytes(&mut mask, shape)?)?;
assert_eq!(mask, [0, 0, 1]);
a.compare_into(b, Comparison::Equal, BinaryViewMut::bytes(&mut mask, shape)?)?;
assert_eq!(mask, [0, 1, 1]);
```

#### `View::new`

```rust
pub fn new(data: &'a [T], shape: Shape<D>) -> Result<Self, ImageError>
```

Borrow a dense array at the origin. Extra capacity beyond the logical extents is ignored.

**Arguments**

- `data` — Contiguous samples in row-major order. Supply at least the product of the extents. Unused trailing capacity is allowed.
- `shape` — Logical dimensions in pixels, X last. Exclude padding and unused capacity.

#### `View::strided`

```rust
pub fn strided(
    data: &'a [T],
    shape: Shape<D>,
    strides: [usize; D],
) -> Result<Self, ImageError>
```

Borrow an image with an explicit stride for each axis.

A stride counts how many elements to advance in the buffer when one coordinate increases by one. For a ZYX volume with strides `[12, 5, 1]`, the sample at `[z, y, x]` is at `12*z + 5*y + x`. The same rule applies in 1D–4D. Use `Self::new` for dense storage.

**Arguments**

- `data` — One slice from the first sample through at least the last sample, including any gaps. Use a subslice to change the starting offset.
- `shape` — Logical dimensions in pixels, X last. Exclude padding and unused capacity.
- `strides` — Steps in elements, in the same axis order as `shape`. X must have stride 1. Each outer stride must span all the inner axes, including gaps between their samples.

```rust
use chunkprocessing::{Comparison, Shape, View, ViewMut};
let shape = Shape::new([2, 2, 3])?;
let mut data = [0u16; 20];
data[12] = 7; // First sample of the second plane.
let src = View::strided(&data, shape, [12, 5, 1])?;
let mut mask = [99; 20];
let dst = ViewMut::strided(&mut mask, shape, [12, 5, 1])?;
src.compare_into(5, Comparison::Greater, dst)?;
assert_eq!(&mask[12..17], &[1, 0, 0, 99, 99]); // Row and its padding.
assert_eq!(&mask[8..12], &[99; 4]); // Gap between planes.
```

#### `View::at`

```rust
pub fn at(self, origin: [u64; D]) -> Result<Self, ImageError>
```

Relocate in the logical domain without moving the data pointer.

**Arguments**

- `origin` — Inclusive lower coordinates in the global image.

#### `View::shape`

```rust
pub fn shape(&self) -> Shape<D>
```

Return the image dimensions covered by this view, excluding padding and unused capacity.

#### `View::region`

```rust
pub fn region(&self) -> Region<D>
```

Return the global region covered by this view.

### `types::ViewMut`

```rust
pub struct ViewMut<'a, T, const D: usize> { /* private fields */ }
```

Borrow a 1D–4D image for writing. Writes skip padding and unused capacity.

#### `ViewMut::new`

```rust
pub fn new(data: &'a mut [T], shape: Shape<D>) -> Result<Self, ImageError>
```

Borrow a dense array at the origin. Extra capacity beyond the logical extents is ignored.

**Arguments**

- `data` — Contiguous samples in row-major order. Supply at least the product of the extents. Unused trailing capacity is allowed.
- `shape` — Logical dimensions in pixels, X last. Exclude padding and unused capacity.

#### `ViewMut::strided`

```rust
pub fn strided(
    data: &'a mut [T],
    shape: Shape<D>,
    strides: [usize; D],
) -> Result<Self, ImageError>
```

Borrow an image with an explicit stride for each axis.

A stride counts how many elements to advance in the buffer when one coordinate increases by one. For a ZYX volume with strides `[12, 5, 1]`, the sample at `[z, y, x]` is at `12*z + 5*y + x`. The same rule applies in 1D–4D. Use `Self::new` for dense storage.

**Arguments**

- `data` — One slice from the first sample through at least the last sample, including any gaps. Use a subslice to change the starting offset.
- `shape` — Logical dimensions in pixels, X last. Exclude padding and unused capacity.
- `strides` — Steps in elements, in the same axis order as `shape`. X must have stride 1. Each outer stride must span all the inner axes, including gaps between their samples.

```rust
use chunkprocessing::{Comparison, Shape, View, ViewMut};
let shape = Shape::new([2, 2, 3])?;
let mut data = [0u16; 20];
data[12] = 7; // First sample of the second plane.
let src = View::strided(&data, shape, [12, 5, 1])?;
let mut mask = [99; 20];
let dst = ViewMut::strided(&mut mask, shape, [12, 5, 1])?;
src.compare_into(5, Comparison::Greater, dst)?;
assert_eq!(&mask[12..17], &[1, 0, 0, 99, 99]); // Row and its padding.
assert_eq!(&mask[8..12], &[99; 4]); // Gap between planes.
```

#### `ViewMut::at`

```rust
pub fn at(self, origin: [u64; D]) -> Result<Self, ImageError>
```

Relocate in the logical domain without moving the data pointer.

**Arguments**

- `origin` — Inclusive lower coordinates in the global image.

#### `ViewMut::shape`

```rust
pub fn shape(&self) -> Shape<D>
```

Return the image dimensions covered by this view, excluding padding and unused capacity.

#### `ViewMut::region`

```rust
pub fn region(&self) -> Region<D>
```

Return the global region covered by this view.

### Types for streaming

- [BinaryPlaneWindow](#typesbinaryplanewindow) · [Halo](#typeshalo) · [PlaneWindow](#typesplanewindow) · [Window](#typeswindow)

#### `types::BinaryPlaneWindow`

```rust
pub struct BinaryPlaneWindow<'a, B = &'a [u8], P = &'a [u64]> { /* private fields */ }
```

Borrow consecutive binary XY planes without copying or changing their storage.

Use `Self::bytes` for canonical 0/1 bytes or `Self::packed` for one bit per pixel. The logical shape is always in pixels. Both support the same `ball passes` with a matching `destination`. Reuse the window for every output whose required planes are available.

```rust
use chunkprocessing::{Ball, BinaryPlaneWindow, BinaryViewMut, Shape};
let shape = Shape::new([100, 1, 65])?;
let planes: [&[u64]; 2] = [&[1, 0], &[0, 1]];
let src = BinaryPlaneWindow::packed(shape, 40, &planes)?;
let mut mask = [0u64; 2];
let dst = BinaryViewMut::packed(&mut mask, Shape::new([1, 65])?)?;
let z_pass = Ball::new(1)?.approximate().decompose().nth(2).ok_or(chunkprocessing::ImageError::Kernel)?;
z_pass.dilate(src, 40, dst)?;
assert_eq!(mask, [1, 1]);
```

##### `BinaryPlaneWindow::bytes`

```rust
pub fn bytes(
    shape: Shape<3>,
    first_z: usize,
    planes: &'a [&'a [u8]],
) -> Result<Self, ImageError>
```

Borrow full XY planes of canonical 0/1 bytes. Values are not rescanned.

**Arguments**

- `shape` — Full ZYX volume dimensions in pixels.
- `first_z` — Global Z of the first borrowed plane.
- `planes` — One byte per pixel in increasing plane order.

##### `BinaryPlaneWindow::packed`

```rust
pub fn packed(
    shape: Shape<3>,
    first_z: usize,
    planes: &'a [&'a [u64]],
) -> Result<Self, ImageError>
```

Borrow packed XY planes. A pass checks unused high bits only in its support.

**Arguments**

- `shape` — Full ZYX volume dimensions in pixels.
- `first_z` — Global Z of the first borrowed plane.
- `planes` — Complete planes in increasing Z order. Each row uses `ceil(width / 64)` values of type `u64`, low bit first.

##### `BinaryPlaneWindow::from_byte_owners`

```rust
pub fn from_byte_owners<B: AsRef<[u8]>>(
    shape: Shape<3>,
    first_z: usize,
    planes: &'a [B],
) -> Result<BinaryPlaneWindow<'a, B>, ImageError>
```

Borrow canonical byte masks directly from an existing owner table.

**Arguments**

- `shape` — Full ZYX volume dimensions in pixels.
- `first_z` — Global Z of the first borrowed plane.
- `planes` — Ordered owners exposing stable slices of 0/1 bytes.

##### `BinaryPlaneWindow::from_packed_owners`

```rust
pub fn from_packed_owners<P: AsRef<[u64]>>(
    shape: Shape<3>,
    first_z: usize,
    planes: &'a [P],
) -> Result<BinaryPlaneWindow<'a, &'a [u8], P>, ImageError>
```

Borrow packed masks directly from an existing owner table.

**Arguments**

- `shape` — Full ZYX volume dimensions in pixels.
- `first_z` — Global Z of the first borrowed plane.
- `planes` — Ordered owners exposing stable packed slices as in `Self::packed`.

##### `BinaryPlaneWindow::shape`

```rust
pub fn shape(&self) -> Shape<3>
```

Return the full mask dimensions in pixels, including planes outside this window.

##### `BinaryPlaneWindow::range`

```rust
pub fn range(&self) -> Range<usize>
```

Return the half-open range of global Z indices covered by the borrowed planes.

#### `types::Halo`

```rust
pub struct Halo<const D: usize> { /* private fields */ }
```

Independent lower and upper support along each axis.

##### `Halo::new`

```rust
pub fn new(before: [u64; D], after: [u64; D]) -> Self
```

Specify lower and upper support independently for each axis.

**Arguments**

- `before` — Number of preceding samples along each axis.
- `after` — Number of following samples along each axis.

#### `types::PlaneWindow`

```rust
pub struct PlaneWindow<'a, T, P = &'a [T]> { /* private fields */ }
```

A borrowed interval of full XY planes in a logical ZYX volume.

Entry zero is at `first_z`. A kernel selects its own support for each global output Z. Reuse this window while all its inputs remain live.

```rust
use chunkprocessing::{PlaneWindow, Shape};
let planes: [&[u16]; 2] = [&[7, 9], &[3, 5]];
let src = PlaneWindow::new(Shape::new([100, 1, 2])?, 40, &planes)?;
assert_eq!(src.range(), 40..42);
assert_eq!(src.plane(41), Some(planes[1]));
```

##### `PlaneWindow::new`

```rust
pub fn new(
    shape: Shape<3>,
    first_z: usize,
    planes: &'a [&'a [T]],
) -> Result<Self, ImageError>
```

Borrow consecutive slices starting at global `first_z`.

**Arguments**

- `shape` — Logical depth, height and width in pixels.
- `first_z` — Global Z of the first borrowed plane.
- `planes` — Borrowed full XY planes in increasing global Z order.

##### `PlaneWindow::from_owners`

```rust
pub fn from_owners(
    shape: Shape<3>,
    first_z: usize,
    planes: &'a [P],
) -> Result<Self, ImageError>
```

Borrow an existing table of owners or descriptors without repacking. Each owner must expose the same immutable slice throughout the borrow. Validation reads the lengths once and never scans sample values.

**Arguments**

- `shape` — Logical depth, height and width in pixels.
- `first_z` — Global Z of the first borrowed plane.
- `planes` — Borrowed full XY planes in increasing global Z order.

##### `PlaneWindow::shape`

```rust
pub fn shape(&self) -> Shape<3>
```

Return the depth, height and width of the full volume, including planes outside this window.

##### `PlaneWindow::range`

```rust
pub fn range(&self) -> Range<usize>
```

Return the half-open range of global Z indices covered by the borrowed planes.

##### `PlaneWindow::plane`

```rust
pub fn plane(&self, z: usize) -> Option<&'a [T]>
```

Borrow the original samples at global Z, if available.

**Arguments**

- `z` — Global plane coordinate, relative to the full stack.

#### `types::Window`

```rust
pub struct Window<'a, T, const D: usize> { /* private fields */ }
```

Borrowed rectangular coverage within a logical domain. A kernel may read across adjacent owners.

##### `Window::shape`

```rust
pub fn shape(&self) -> Shape<D>
```

Return the shape of the full image, including locations outside this window.

##### `Window::region`

```rust
pub fn region(&self) -> Region<D>
```

Return the global region covered by the borrowed input buffers.

##### `Window::whole`

```rust
pub fn whole(data: &'a [T], shape: Shape<D>) -> Result<Self, ImageError>
```

Borrow an entire contiguous image or volume as a single window, without copying its samples. The window covers the full logical domain and starts at the origin.

**Arguments**

- `data` — Backing storage in logical order.
- `shape` — Full image dimensions in pixels, X last.

##### `Window::singleton`

```rust
pub fn singleton(
    domain: Shape<D>,
    view: View<'a, T, D>,
) -> Result<Self, ImageError>
```

Borrow exactly one view as a window, without copying its samples.

The view can be contiguous or strided. It may cover the entire image or a subregion at a global offset. Use `Self::whole` when a contiguous buffer covers the full domain at the origin.

**Arguments**

- `domain` — Full physical image shape, including parts outside the borrowed region.
- `view` — One borrowed view whose global region lies inside the domain.

##### `Window::slabs`

```rust
pub fn slabs(
    domain: Shape<D>,
    axis: usize,
    views: &'a [View<'a, T, D>],
) -> Result<Self, ImageError>
```

Borrow consecutive views along one axis. Their other extents and origins must agree. A one-view list uses the same representation as `Self::singleton`.

**Arguments**

- `domain` — Full physical image shape, including parts outside the borrowed region.
- `axis` — Zero-based partition axis in array order.
- `views` — Views in increasing coordinate order. Gaps and overlaps are rejected.

##### `Window::grid`

```rust
pub fn grid(
    domain: Shape<D>,
    cell: Shape<D>,
    views: &'a [View<'a, T, D>],
) -> Result<Self, ImageError>
```

Borrow a regular grid in row-major order with X cells varying fastest. The first and last cells determine the local table’s bounding rectangle. A valid one-cell grid uses the same representation as `Self::singleton`.

**Arguments**

- `domain` — Full physical image shape, including parts outside the borrowed region.
- `cell` — Nominal grid cell dimensions. Edge cells may be clipped.
- `views` — One view per local cell, ordered with X varying fastest.

##### `Window::row_from`

```rust
pub fn row_from(&self, p: [u64; D]) -> Option<&'a [T]>
```

Borrow consecutive samples along X, starting at the given global coordinate.

The first sample is the value at `p`. The slice ends at the right edge of the view containing `p`, even when the logical row continues in another view. To continue, advance X by the returned length and call again. Returns `None` outside the window’s `coverage`.

**Arguments**

- `p` — Global coordinates in array order, such as `[z, y, x]` for a volume.

```rust
use chunkprocessing::{Shape, View, Window};
let parts = [
    View::new(&[10, 20, 30], Shape::new([1, 3])?)?,
    View::new(&[40, 50], Shape::new([1, 2])?)?.at([0, 3])?,
];
let window = Window::slabs(Shape::new([1, 5])?, 1, &parts)?;
assert_eq!(window.row_from([0, 1]), Some(&[20, 30][..]));
assert_eq!(window.row_from([0, 3]), Some(&[40, 50][..]));
assert_eq!(window.row_from([0, 5]), None);
```

##### `Window::compare_into`

```rust
pub fn compare_into(
    self,
    level: T,
    comparison: Comparison,
    dst: ViewMut<'_, u8, D>,
) -> Result<(), ImageError>
where
    T: PartialOrd,
```

Compare samples in the destination region with a scalar threshold.

Read directly from the borrowed views. The destination may be strided and may span several input views. Missing coverage fails before writing.

**Arguments**

- `level` — Threshold in the source sample type.
- `comparison` — Compare each source sample with `level`.
- `dst` — Byte view whose global region selects the output. Passing samples write 1 and all others write 0.

```rust
use chunkprocessing::{Comparison, Shape, ViewMut, Window};
let input = Window::whole(&[4u16, 5, 6, 7], Shape::new([4])?)?;
let mut mask = [0; 2];
let dst = ViewMut::new(&mut mask, Shape::new([2])?)?.at([1])?;
input.compare_into(5, Comparison::Greater, dst)?;
assert_eq!(mask, [0, 1]);
```
