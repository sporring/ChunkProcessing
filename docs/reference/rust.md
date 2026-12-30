# Rust API reference

ChunkProcessing operates on borrowed image data. Use `View` for a complete
input image and `ViewMut` for its destination. When a neighborhood spans
independent allocations, use `Window`, `PlaneWindow` or `BinaryPlaneWindow`
and provide the required neighboring samples. The destination identifies
the region to write.
The caller controls buffer lifetimes and schedules each synchronous call.

This reference describes the v0.2.0 development crate with the `fft` feature
enabled. Each module starts with whole-image operations and shared types.
Follow **Streaming and advanced use** for windows, plane batches, slabs, incremental
operations, reusable plans and workspace sizing. Whole-image calls manage scratch automatically.
For example, [`median_into(src, radius, dst)`](#medianmedian_into) uses the
preferred selection buffer. To reuse storage across calls, supply it to
[`median_with_workspace_into`](#medianmedian_with_workspace_into) immediately
before the destination. Streaming calls retain explicit buffer arguments.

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
- [convolution](#convolution) · [Streaming and advanced use](#convolution-for-streaming)
- [derivatives](#derivatives) · [Streaming and advanced use](#derivatives-for-streaming)
- [fft](#fft) · [Streaming and advanced use](#fft-for-streaming)
- [geometry](#geometry) · [Streaming and advanced use](#geometry-for-streaming)
- [linear_algebra](#linear_algebra) · [Streaming and advanced use](#linear-algebra-for-streaming)
- [median](#median) · [Streaming and advanced use](#median-for-streaming)
- [morphology](#morphology) · [Streaming and advanced use](#morphology-for-streaming)
- [noise](#noise) · [Streaming and advanced use](#noise-for-streaming)
- [registration](#registration)
- [resampling](#resampling) · [Streaming and advanced use](#resampling-for-streaming)
- [statistics](#statistics) · [Streaming and advanced use](#statistics-for-streaming)
- [types](#types) · [Streaming and advanced use](#types-for-streaming)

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
assert_eq!(dst, [245, 20, 30]); // true
map_rgb_into(&src, [&invert; 3], &mut dst)?;
assert_eq!(dst, [245, 235, 225]); // true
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

**Whole images and shared types** · [Streaming and advanced use](#convolution-for-streaming)

- [Axis](#convolutionaxis) · [Box](#convolutionbox) · [ConvolutionSample](#convolutionconvolutionsample) · [convolve_axis_into](#convolutionconvolve_axis_into)
- [convolve_into](#convolutionconvolve_into) · [correlate_into](#convolutioncorrelate_into) · [Gaussian](#convolutiongaussian) · [Kernel](#convolutionkernel)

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

### `convolution::Box`

```rust
pub struct Box(/* private fields */);
```

Average a rectangular neighborhood using one uniform convolution per axis.

Supply the radii in YX or ZYX order. The filter runs X, Y and, for volumes, Z with Float32 weights and sums. Integer samples round to nearest even after each pass. The divisor includes exterior samples, which default to zero.

```rust
use chunkprocessing::{convolution, Shape, View, ViewMut};
let shape = Shape::new([1, 1, 3])?;
let src = View::new(&[3f32, 6., 9.], shape)?;
let mut dst = [0.; 3];
convolution::Box::new([0, 0, 1])?.convolve(src, ViewMut::new(&mut dst, shape)?)?;
assert_eq!(dst, [3., 6., 5.]); // true
```

**Streaming and advanced methods** · [`Box::required_workspace`](#boxrequired_workspace) · [`Box::convolve_with_workspace`](#boxconvolve_with_workspace) · [`Box::convolve_windowed`](#boxconvolve_windowed)

#### `Box::new`

```rust
pub fn new<const D: usize>(radius: [usize; D]) -> Result<Self, ImageError>
```

Prepare one uniform kernel per axis for repeated use.

- `radius` — Half widths in YX or ZYX order. Each axis uses 2r + 1 taps.

#### `Box::boundary`

```rust
pub fn boundary(self, boundary: Boundary) -> Self
```

Choose how to extend the image on all axes.

- `boundary` — Sampling rule, with a finite value for constant extension.

#### `Box::boundaries`

```rust
pub fn boundaries<const D: usize>(self, boundaries: [Boundary; D]) -> Self
```

Set a separate extension for each one-dimensional pass.

- `boundaries` — Physical boundary rules in YX or ZYX order.

#### `Box::radii`

```rust
pub fn radii(&self) -> [usize; 3]
```

Return the required halo radii in ZYX order, with zero Z radius for a plane.

#### `Box::convolve`

```rust
pub fn convolve<T: Scalar, const D: usize>(
    &self,
    src: View<'_, T, D>,
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Average a complete image, allocating temporary storage for this call.

- `src` — Complete YX or ZYX image.
- `dst` — Writable image with the same shape and sample type.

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
pub fn convolve_axis_into<T: ConvolutionSample, const D: usize>(
    src: View<'_, T, D>,
    axis: Axis,
    taps: &[T::Weight],
    dst: ViewMut<'_, T, D>,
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
pub fn convolve_into<T: ConvolutionSample, const D: usize>(
    src: View<'_, T, D>,
    kernel: View<'_, T::Weight, D>,
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Convolve an image with a centered 2D or 3D kernel and zero exterior.

A coefficient at offset `d` multiplies the sample at `p - d`. Use `correlate_into` for `p + d` with the same `ConvolutionSample` precision.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `kernel` — Odd YX or ZYX kernel. Convolution reverses the weights on every axis.
- `dst` — Writable view of the target shape, with one result per output position.

### `convolution::correlate_into`

```rust
pub fn correlate_into<T: ConvolutionSample, const D: usize>(
    src: View<'_, T, D>,
    kernel: View<'_, T::Weight, D>,
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Cross-correlate a complete image with a centered 2D or 3D kernel and zero exterior.

Each weight at offset `d` multiplies the sample at `p + d`. The summation precision and output conversion match `convolve_into`.

**Arguments**

- `src` — Complete input image in YX or ZYX order.
- `kernel` — Odd finite YX or ZYX weights in sampling order.
- `dst` — Output image with the same shape and pixel type as `src`.

### `convolution::Gaussian`

```rust
pub struct Gaussian { /* private fields */ }
```

Separable smoothing with reusable normalized taps, indexed in YX or ZYX order.

Start with `Self::new` and `Self::convolve` for a complete image. `Self::convolve_windowed` uses the same taps across independently owned planes. Use `Self::boundary` for a common exterior rule or `Self::boundaries` for different rules on each axis. `Self::with_options` sets support, pass order, precision and integer conversion independently of the exterior.

**Streaming and advanced methods** · [`Gaussian::with_options`](#gaussianwith_options) · [`Gaussian::required_workspace`](#gaussianrequired_workspace) · [`Gaussian::convolve_with_workspace`](#gaussianconvolve_with_workspace) · [`Gaussian::convolve_windowed`](#gaussianconvolve_windowed)

#### `Gaussian::new`

```rust
pub fn new<const D: usize>(sigma: [f64; D]) -> Result<Self, ImageError>
```

Prepare separable YX or ZYX smoothing with zero exterior, four-sigma support, Float64 accumulation and truncating integer stores.

**Arguments**

- `sigma` — YX or ZYX standard deviations in samples. Zero skips the corresponding pass.

#### `Gaussian::boundary`

```rust
pub fn boundary(self, boundary: Boundary) -> Self
```

Choose how the Gaussian filter samples beyond the physical image boundary. The coefficients and workspace requirements stay the same.

**Arguments**

- `boundary` — Extension rule at a physical image edge. Interior chunk seams require real input samples.

#### `Gaussian::boundaries`

```rust
pub fn boundaries<const D: usize>(self, boundaries: [Boundary; D]) -> Self
```

Set a separate exterior rule for each spatial axis, replacing any previous rules. The order is YX or ZYX, independent of the order of the filter passes.

**Arguments**

- `boundaries` — Rules in YX or ZYX order. Only the Z rule affects the required plane halo.

#### `Gaussian::is_identity`

```rust
pub fn is_identity(&self) -> bool
```

Return whether the filter skips every axis. If so, the caller can reuse the input directly.

#### `Gaussian::radii`

```rust
pub fn radii(&self) -> [usize; 3]
```

Return the number of neighboring samples needed on each side along Z, Y and X. Planar filters report zero for Z. Active one-tap axes also have radius zero.

#### `Gaussian::convolve`

```rust
pub fn convolve<T: Scalar, const D: usize>(
    &self,
    src: View<'_, T, D>,
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Smooth a complete image, reusing the prepared coefficients.

This temporarily allocates `Self::required_workspace` sample elements. Identity and single-axis passes allocate nothing. Use `Self::convolve_with_workspace` to provide reusable storage.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `dst` — Writable view of the target shape, with one result per output position.

```rust
use chunkprocessing::{Shape, Gaussian, View, ViewMut};
let shape = Shape::new([2, 2, 2])?;
let src = View::new(&[1f32; 8], shape)?;
let g = Gaussian::new([1.; 3])?.boundary(chunkprocessing::Boundary::Reflect);
let mut out = [0.; 8];
g.convolve(src, ViewMut::new(&mut out, shape)?)?;
assert_eq!(out, [1.; 8]); // true
```

### `convolution::Kernel`

```rust
pub struct Kernel<'a, W> { /* private fields */ }
```

A convolution kernel that borrows either an array of weights or a one-dimensional kernel per axis. Use YX or ZYX for fixed arrays and XY or XYZ for separable passes.

Use `Kernel::convolve` for a complete image and `Kernel::convolve_windowed` for a borrowed window. The exterior defaults to constant zero. Use `Self::correlate` to keep the kernel in sampling order.

**Streaming and advanced methods** · [`Kernel::required_workspace`](#kernelrequired_workspace) · [`Kernel::convolve_with_workspace`](#kernelconvolve_with_workspace) · [`Kernel::convolve_windowed`](#kernelconvolve_windowed) · [`Kernel::correlate_with_workspace`](#kernelcorrelate_with_workspace) · [`Kernel::correlate_windowed`](#kernelcorrelate_windowed)

#### `Kernel::new`

```rust
pub fn new<const D: usize>(kernel: View<'a, W, D>) -> Result<Self, ImageError>
```

Prepare a convolution by borrowing a YX or ZYX kernel with odd side lengths and finite weights. Accumulate all taps before storing.

**Arguments**

- `kernel` — Borrowed finite coefficients with positive odd YX or ZYX extents. X varies fastest.

#### `Kernel::axis`

```rust
pub fn axis(axis: Axis, taps: &'a [W]) -> Result<Self, ImageError>
```

Borrow an odd one-dimensional kernel along a spatial axis.

- `axis` — Direction of the pass.
- `taps` — Finite coefficients in kernel order.

#### `Kernel::boundary`

```rust
pub fn boundary(self, boundary: Boundary) -> Self
```

Set the physical exterior on every axis. The default is constant zero.

- `boundary` — Sampling rule, with finite fill for a constant.

#### `Kernel::boundaries`

```rust
pub fn boundaries<const D: usize>(self, boundaries: [Boundary; D]) -> Self
```

Choose a rule for each axis without changing the tap or pass order. At corners a fixed stencil uses the first exterior constant in array order. Separable filters extend the current input independently at each pass.

- `boundaries` — Physical edge rules in YX or ZYX order.

#### `Kernel::separable`

```rust
pub fn separable<const D: usize>(
    kernels: [&'a [W]; D],
) -> Result<Self, ImageError>
```

Build a separable kernel by borrowing one 1D kernel per axis.

Each pass stores in the sample type with saturating nearest-even integer conversion. This can differ from applying the outer product in one pass.

**Arguments**

- `kernels` — Coefficient slices in execution order X, Y or X, Y, Z. Each slice must contain an odd number of finite weights. Their lengths may differ.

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
assert_eq!(dst, [0, 4, 4]); // true
```

#### `Kernel::convolve`

```rust
pub fn convolve<T: ConvolutionSample<Weight = W>, const D: usize>(
    &self,
    src: View<'_, T, D>,
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Convolve a complete image into the caller’s destination.

Fixed kernels allocate nothing. Separable kernels temporarily allocate `Self::required_workspace` sample elements. To reuse storage across calls, use `Self::convolve_with_workspace`.

**Arguments**

- `src` — Complete input image in YX or ZYX order.
- `dst` — Writable image with the same shape as `src`.

#### `Kernel::correlate`

```rust
pub fn correlate<T: ConvolutionSample<Weight = W>, const D: usize>(
    &self,
    src: View<'_, T, D>,
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Cross-correlate a complete image into the caller’s destination.

Fixed kernels allocate nothing. Separable kernels temporarily allocate `Self::required_workspace` sample elements. To reuse storage across calls, use `Self::correlate_with_workspace`.

**Arguments**

- `src` — Complete input image in YX or ZYX order.
- `dst` — Writable image with the same shape as `src`.

### Convolution for streaming

- [Box::convolve_windowed](#boxconvolve_windowed) · [Box::convolve_with_workspace](#boxconvolve_with_workspace) · [Box::required_workspace](#boxrequired_workspace) · [convolve_axis_plane_into](#convolutionconvolve_axis_plane_into)
- [convolve_axis_windowed_into](#convolutionconvolve_axis_windowed_into) · [convolve_plane_into](#convolutionconvolve_plane_into) · [convolve_windowed_into](#convolutionconvolve_windowed_into) · [convolve_xy_plane_into](#convolutionconvolve_xy_plane_into)
- [correlate_wide_into](#convolutioncorrelate_wide_into) · [correlate_wide_windowed_into](#convolutioncorrelate_wide_windowed_into) · [correlate_windowed_into](#convolutioncorrelate_windowed_into) · [Gaussian::convolve_windowed](#gaussianconvolve_windowed)
- [Gaussian::convolve_with_workspace](#gaussianconvolve_with_workspace) · [Gaussian::required_workspace](#gaussianrequired_workspace) · [Gaussian::with_options](#gaussianwith_options) · [gaussian_into](#convolutiongaussian_into)
- [gaussian_lines_into](#convolutiongaussian_lines_into) · [gaussian_lines_with_workspace_into](#convolutiongaussian_lines_with_workspace_into) · [gaussian_propagate_into](#convolutiongaussian_propagate_into) · [gaussian_propagate_with_workspace_into](#convolutiongaussian_propagate_with_workspace_into)
- [gaussian_windowed_into](#convolutiongaussian_windowed_into) · [GaussianNumerics](#convolutiongaussiannumerics) · [GaussianPass](#convolutiongaussianpass) · [GaussianSupport](#convolutiongaussiansupport)
- [Kernel::convolve_windowed](#kernelconvolve_windowed) · [Kernel::convolve_with_workspace](#kernelconvolve_with_workspace) · [Kernel::correlate_windowed](#kernelcorrelate_windowed) · [Kernel::correlate_with_workspace](#kernelcorrelate_with_workspace)
- [Kernel::required_workspace](#kernelrequired_workspace) · [PassOrder](#convolutionpassorder) · [Precision](#convolutionprecision) · [required_z_planes](#convolutionrequired_z_planes)
- [Rounding](#convolutionrounding)

#### `Box::convolve_windowed`

```rust
pub fn convolve_windowed<T: Scalar>(
    &self,
    src: Window<'_, T, 3>,
    work: &mut [T],
    dst: ViewMut<'_, T, 3>,
) -> Result<(), ImageError>
```

Average one or more complete XY planes using borrowed neighboring planes.

- `src` — Input covering the Z halo, including the opposite edge for periodic extension.
- `work` — At least `Self::required_workspace` sample elements.
- `dst` — Output view specifying the requested global planes.

#### `Box::convolve_with_workspace`

```rust
pub fn convolve_with_workspace<T: Scalar, const D: usize>(
    &self,
    src: View<'_, T, D>,
    work: &mut [T],
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Average a complete image using caller-owned storage.

- `src` — Complete YX or ZYX image.
- `work` — At least `Self::required_workspace` sample elements.
- `dst` — Writable image with the same shape and sample type.

#### `Box::required_workspace`

```rust
pub fn required_workspace<const D: usize>(
    &self,
    shape: Shape<D>,
) -> Result<usize, ImageError>
```

Return the number of sample elements needed for the XY plane and rolling Z buffer.

- `shape` — Full physical image extent, even for a partial output.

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
assert_eq!(dst, [40,100,120]); // true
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
- `boundary` — Exterior rule along the selected axis, including a finite constant.
- `dst` — Contiguous output at the origin with the same shape as `src`.

#### `convolution::correlate_wide_into`

```rust
pub fn correlate_wide_into<T: Scalar, K: Copy + Into<f64>, const D: usize>(
    src: View<'_, T, D>,
    kernel: View<'_, K, D>,
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Cross-correlate with Float64 accumulation for all scalar types.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `kernel` — Odd YX or ZYX coefficient view. The center aligns with the output voxel, without reversing taps.
- `dst` — Writable view of the target shape, with one result per output position.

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

#### `Gaussian::convolve_windowed`

```rust
pub fn convolve_windowed<T: Pixel>(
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

#### `Gaussian::convolve_with_workspace`

```rust
pub fn convolve_with_workspace<T: Scalar, const D: usize>(
    &self,
    src: View<'_, T, D>,
    work: &mut [T],
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Smooth a complete image without allocating temporary storage.

**Arguments**

- `src` — Complete input image in YX or ZYX order.
- `work` — At least `Self::required_workspace` elements of the sample type.
- `dst` — Writable image with the same shape as `src`.

#### `Gaussian::required_workspace`

```rust
pub fn required_workspace<const D: usize>(
    &self,
    domain: Shape<D>,
) -> Result<usize, ImageError>
```

Return the number of input-typed scratch elements needed to smooth the image. Pass the full logical shape, including for windowed output. Zero or one active axis requires no scratch. ZYX needs at most two XY planes. XYZ needs one if both X and Y are active, plus a ring of up to the Z tap count (capped by depth) when Z follows X or Y.

**Arguments**

- `domain` — Full physical image shape, including parts outside the borrowed region.

#### `Gaussian::with_options`

```rust
pub fn with_options<const D: usize>(
    sigma: [f64; D],
    radius: Option<[usize; D]>,
    numerics: GaussianNumerics,
) -> Result<Self, ImageError>
```

Prepare a Gaussian filter with explicit numerical settings and zero exterior. Integer conversion occurs after each active pass. Both input arrays use YX or ZYX order, even when the filter starts with X.

**Arguments**

- `sigma` — YX or ZYX standard deviations in samples. Zero skips the corresponding pass.
- `radius` — Optional YX or ZYX half widths, overriding the automatic support rule.
- `numerics` — Pass order, support and arithmetic settings.

This example changes only integer rounding for a three-tap filter with zero exterior.

```rust
use chunkprocessing::{Shape, Gaussian, GaussianNumerics, Rounding, View, ViewMut};
let shape = Shape::new([1, 1, 3])?;
let src = View::new(&[0u16, 2, 0], shape)?;
let numerics = GaussianNumerics { rounding: Rounding::NearestEven, ..Default::default() };
let g = Gaussian::with_options([0., 0., 1.], Some([0, 0, 1]), numerics)?;
let mut out = [0; 3];
g.convolve(src, ViewMut::new(&mut out, shape)?)?;
assert_eq!(out, [1, 1, 1]); // true
```

#### `convolution::gaussian_into`

```rust
pub fn gaussian_into<T: Scalar, const D: usize>(
    src: View<'_, T, D>,
    sigma: [f64; D],
    radius: Option<[usize; D]>,
    numerics: GaussianNumerics,
    boundary: Boundary,
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Smooth a complete image with a Gaussian filter, allocating coefficients and scratch for this call. See `Gaussian::convolve` for reuse.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `sigma` — YX or ZYX standard deviations in samples. Zero skips the corresponding pass.
- `radius` — Optional YX or ZYX half widths, overriding the automatic support rule.
- `numerics` — Pass order, support and arithmetic settings.
- `boundary` — Exterior rule on every axis. Use `Gaussian` for different rules per axis.
- `dst` — Writable view of the target shape, with one result per output position.

#### `convolution::gaussian_lines_into`

```rust
pub fn gaussian_lines_into<T: Scalar, U: Scalar, const D: usize>(
    src: View<'_, T, D>,
    plan: &Gaussian,
    axes: [usize; D],
    dst: ViewMut<'_, U, D>,
) -> Result<(), ImageError>
```

Smooth along the requested axes in order using one temporary output line.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `plan` — Prepared YX or ZYX Gaussian with Float64 accumulation and truncating stores.
- `axes` — A permutation of array axes (YX or ZYX) in execution order. Each axis uses its prepared boundary.
- `dst` — Writable view of the target shape, with one result per output position.

#### `convolution::gaussian_lines_with_workspace_into`

```rust
pub fn gaussian_lines_with_workspace_into<T: Scalar, U: Scalar, const D: usize>(
    src: View<'_, T, D>,
    plan: &Gaussian,
    axes: [usize; D],
    work: &mut [U],
    dst: ViewMut<'_, U, D>,
) -> Result<(), ImageError>
```

Smooth in the requested axis order with the prepared boundary rules. Borrow the original input on the first pass. Preserve one input line before replacing it on later passes.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `plan` — Prepared YX or ZYX Gaussian with Float64 accumulation and truncating stores.
- `axes` — A permutation of array axes (YX or ZYX) in execution order. Each axis uses its prepared boundary.
- `work` — Reusable line storage. Reserve at least the longest input axis in elements.
- `dst` — Writable view of the target shape, with one result per output position.

#### `convolution::gaussian_propagate_into`

```rust
pub fn gaussian_propagate_into<T: OperatorSample, const D: usize>(
    src: View<'_, T, D>,
    p: &GaussianPartial,
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Smooth with NaN propagation at positive weights. Reserve at most one output line for the passes after the first.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `p` — Use `derivatives::GaussianPartial` to specify scales, radii, pass order and boundaries. Set all derivative orders to zero for smoothing.
- `dst` — Writable view of the target shape, with one result per output position.

#### `convolution::gaussian_propagate_with_workspace_into`

```rust
pub fn gaussian_propagate_with_workspace_into<T: OperatorSample, const D: usize>(
    src: View<'_, T, D>,
    p: &GaussianPartial,
    work: &mut [T],
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Smooth with Gaussian weights and propagate NaNs only from samples with positive weight, without scanning the entire input first. Supply one typed line long enough for every pass after the first. For active axes in ZYX order, one YX plane per intermediate pass enables block processing with the same numerical rules.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `p` — Use `derivatives::GaussianPartial` to specify scales, radii, pass order and boundaries. Set all derivative orders to zero for smoothing.
- `work` — One typed line long enough for every pass after the first. Extra plane storage may enable blocking.
- `dst` — Writable view of the target shape, with one result per output position.

#### `convolution::gaussian_windowed_into`

```rust
pub fn gaussian_windowed_into<T: Pixel>(
    src: Window<'_, T, 3>,
    sigma: [f64; 3],
    radius: Option<[usize; 3]>,
    numerics: GaussianNumerics,
    boundary: Boundary,
    dst: ViewMut<'_, T, 3>,
) -> Result<(), ImageError>
```

Apply Gaussian smoothing to the requested XY planes, allocating coefficients and scratch for this call. For repeated calls use `Gaussian::new`, `Gaussian::required_workspace` and `Gaussian::convolve_windowed` to reuse both.

**Arguments**

- `src` — Logical source with all interior neighbors required for the destination region.
- `sigma` — ZYX standard deviations in samples. Zero skips the corresponding pass.
- `radius` — Optional ZYX half widths, overriding the automatic support rule.
- `numerics` — Pass order, support and arithmetic settings.
- `boundary` — Exterior rule on every axis. Use `Gaussian` for different rules per axis.
- `dst` — Output view defining the requested global region.

#### `convolution::GaussianNumerics`

```rust
pub struct GaussianNumerics {
    pub order: PassOrder,
    pub precision: Precision,
    pub rounding: Rounding,
    pub support: GaussianSupport,
}
```

Choose how `Gaussian::with_options` constructs the kernel and evaluates each pass. Both presets use zero at physical edges unless you change the filter with `Gaussian::boundary` or `Gaussian::boundaries`.

- `order` — Pass scheduling, independent of coefficient storage.
- `precision` — Precision for coefficients and sums.
- `rounding` — Integer conversion at the end of each pass.
- `support` — Support when explicit radii are absent.

##### `GaussianNumerics::COMPACT_F32`

```rust
pub const COMPACT_F32: Self
```

Filter X, Y, then Z with compact support, Float32 arithmetic and nearest-even integer stores.

##### `GaussianNumerics::FOUR_SIGMA_F64`

```rust
pub const FOUR_SIGMA_F64: Self
```

Filter Z, Y, then X with four-sigma support, Float64 arithmetic and truncating integer stores. This is the default.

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

#### `convolution::GaussianSupport`

```rust
pub enum GaussianSupport {
    Compact,
    FourSigma,
}
```

Automatic Gaussian support when the caller omits explicit radii.

- `Compact` — Round ceil(2σ + 1) up to an odd length.
- `FourSigma` — Radius floor(4σ + 0.5).

#### `Kernel::convolve_windowed`

```rust
pub fn convolve_windowed<T: ConvolutionSample<Weight = W>>(
    &self,
    src: Window<'_, T, 3>,
    work: &mut [T],
    dst: ViewMut<'_, T, 3>,
) -> Result<(), ImageError>
```

Convolve the destination region using a borrowed input window. Separable kernels require full XY output slabs and the clipped Z halo, or the full Z axis when periodic support wraps. Fixed kernels accept arbitrary covered regions.

**Arguments**

- `src` — Logical source with all interior neighbors required for the destination region.
- `work` — Exclusive element storage sized by required_workspace for this operation and shape. Reuse after the call returns.
- `dst` — Output view defining the requested global region.

#### `Kernel::convolve_with_workspace`

```rust
pub fn convolve_with_workspace<T: ConvolutionSample<Weight = W>, const D: usize>(
    &self,
    src: View<'_, T, D>,
    work: &mut [T],
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Convolve a complete image without allocating temporary storage.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `work` — Exclusive element storage sized by required_workspace for this operation and shape. Reuse after the call returns.
- `dst` — Writable view of the target shape, with one result per output position.

#### `Kernel::correlate_windowed`

```rust
pub fn correlate_windowed<T: ConvolutionSample<Weight = W>>(
    &self,
    src: Window<'_, T, 3>,
    work: &mut [T],
    dst: ViewMut<'_, T, 3>,
) -> Result<(), ImageError>
```

Cross-correlate the destination region using a borrowed input window. Separable kernels require full XY output slabs and the clipped Z halo, or the full Z axis when periodic support wraps. Fixed kernels accept arbitrary covered regions.

**Arguments**

- `src` — Logical source with all interior neighbors required for the destination region.
- `work` — Exclusive element storage sized by required_workspace for this operation and shape. Reuse after the call returns.
- `dst` — Output view defining the requested global region.

#### `Kernel::correlate_with_workspace`

```rust
pub fn correlate_with_workspace<T: ConvolutionSample<Weight = W>, const D: usize>(
    &self,
    src: View<'_, T, D>,
    work: &mut [T],
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Cross-correlate a complete image without allocating temporary storage.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `work` — Exclusive element storage sized by required_workspace for this operation and shape. Reuse after the call returns.
- `dst` — Writable view of the target shape, with one result per output position.

#### `Kernel::required_workspace`

```rust
pub fn required_workspace<const D: usize>(
    &self,
    shape: Shape<D>,
) -> Result<usize, ImageError>
```

Return the number of sample elements needed as scratch for this kernel. Fixed kernels need none. Separable kernels need one XY plane plus min(depth, Z tap count) rolling planes when a Z kernel is supplied.

**Arguments**

- `shape` — Logical image dimensions in array order, fastest axis last.

#### `convolution::PassOrder`

```rust
pub enum PassOrder {
    Xyz,
    Zyx,
}
```

Order of the active one-dimensional passes. Parameters remain ZYX.

- `Xyz` — Contiguous axis first. Retain filtered XY planes for Z.
- `Zyx` — Depth first. Retain at most two intermediate planes.

#### `convolution::Precision`

```rust
pub enum Precision {
    F32,
    F64,
}
```

Coefficient normalization and accumulation precision.

- `F32` — Float32 coefficients and one fused operation per tap.
- `F64` — Float64 coefficients and one fused operation per symmetric pair.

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

assert_eq!(required_z_planes(20, 10, Axis::X, 5)?, 10..11); // true
assert_eq!(required_z_planes(20, 10, Axis::Z, 5)?, 8..13); // true
assert_eq!(required_z_planes(20, 0, Axis::Z, 5)?, 0..3); // true
```

#### `convolution::Rounding`

```rust
pub enum Rounding {
    NearestEven,
    Truncate,
}
```

Conversion to the integer image type after each pass.

- `NearestEven` — Round to nearest, breaking ties toward even.
- `Truncate` — Discard the fractional part toward zero.

## derivatives

**Whole images and shared types** · [Streaming and advanced use](#derivatives-for-streaming)

- [forstner_response2_into](#derivativesforstner_response2_into) · [forstner_response3_into](#derivativesforstner_response3_into) · [GaussianPartial](#derivativesgaussianpartial) · [gradient_into](#derivativesgradient_into)
- [GradientField](#derivativesgradientfield) · [harris_response2_into](#derivativesharris_response2_into) · [harris_response3_into](#derivativesharris_response3_into) · [hessian_into](#derivativeshessian_into)
- [hessian_response3_into](#derivativeshessian_response3_into) · [HessianResponse](#derivativeshessianresponse) · [laplacian_into](#derivativeslaplacian_into) · [Partial](#derivativespartial)
- [partial_into](#derivativespartial_into) · [sobel_into](#derivativessobel_into) · [sobel_magnitude_into](#derivativessobel_magnitude_into) · [SobelSample](#derivativessobelsample)
- [structure_tensor_into](#derivativesstructure_tensor_into) · [SymmetricField](#derivativessymmetricfield)

### `derivatives::forstner_response2_into`

```rust
pub fn forstner_response2_into(
    src: SymmetricMatrix2<&[f32]>,
    dst: &mut [f32],
) -> Result<(), ImageError>
```

Score planar corners by determinant divided by trace, returning zero for traces at most 1e-12. The XX, XY and YY fields must match the output length.

### `derivatives::forstner_response3_into`

```rust
pub fn forstner_response3_into(
    src: SymmetricMatrix3<&[f32]>,
    dst: &mut [f32],
) -> Result<(), ImageError>
```

Measure corner strength with the 3D Förstner response, determinant divided by trace. Traces at or below 1e-12 give zero. A NaN trace propagates.

- `src` — Structure tensor components at matching positions in six independent Float32 slices.
- `dst` — One Float32 score per matrix. All seven slices must have equal length.

### `derivatives::GaussianPartial`

```rust
pub struct GaussianPartial { /* private fields */ }
```

Specify how much to smooth and which derivative to take along each image axis.

Use `Self::convolve` for floating results or `Self::convolve_integer` for matching integer output. A first derivative gives a positive response on a rising ramp.

**Streaming and advanced methods** · [`GaussianPartial::axis_order`](#gaussianpartialaxis_order) · [`GaussianPartial::required_workspace`](#gaussianpartialrequired_workspace) · [`GaussianPartial::convolve_with_workspace`](#gaussianpartialconvolve_with_workspace) · [`GaussianPartial::required_integer_workspace`](#gaussianpartialrequired_integer_workspace) · [`GaussianPartial::convolve_integer_with_workspace`](#gaussianpartialconvolve_integer_with_workspace)

#### `GaussianPartial::new`

```rust
pub fn new<const D: usize>(
    sigma: [f64; D],
    orders: [u8; D],
) -> Result<Self, ImageError>
```

Select Gaussian scales and derivative orders with zero exterior. The default radius is `floor(4σ + 0.5)` on each axis. Construction allocates no storage for coefficients or image data.

**Arguments**

- `sigma` — Finite, nonnegative YX or ZYX standard deviations in samples. Zero skips the axis.
- `orders` — YX or ZYX derivative orders from 0 to 6. Zero smooths an active axis. Use all zeros only with `crate::convolution::gaussian_propagate_into`.

```rust
use chunkprocessing::{derivatives::GaussianPartial, Boundary};
// Differentiate along X and smooth along Z and Y.
let dx = GaussianPartial::new([1.; 3], [0, 0, 1])?.boundary(Boundary::Reflect);
```

#### `GaussianPartial::with_radius`

```rust
pub fn with_radius<const D: usize>(self, radius: [usize; D]) -> Self
```

Override the automatic support of each Gaussian kernel.

- `radius` — Half widths in samples in YX or ZYX order. Each active kernel has `2 * radius + 1` taps. Skipped axes stay inactive.

#### `GaussianPartial::boundary`

```rust
pub fn boundary(self, boundary: Boundary) -> Self
```

Choose how to extend the image at every physical edge.

- `boundary` — Rule for all axes. Constant fills must be finite.

#### `GaussianPartial::boundaries`

```rust
pub fn boundaries<const D: usize>(self, boundaries: [Boundary; D]) -> Self
```

Choose a separate exterior rule for each spatial axis.

- `boundaries` — Rules in YX or ZYX order, independent of the order of computation.

#### `GaussianPartial::convolve`

```rust
pub fn convolve<T: Scalar, U: OperatorSample, const D: usize>(
    &self,
    src: View<'_, T, D>,
    dst: ViewMut<'_, U, D>,
) -> Result<(), ImageError>
```

Compute a floating-point Gaussian partial using the preferred workspace. The filter evaluates a single first derivative in YX or ZYX order plane by plane. Mixed derivatives, higher orders and other active axis orders use lines.

- `src` — Packed YX or ZYX image with integer or floating samples.
- `dst` — Matching Float32 or Float64 image. Each axis stores in this precision.

#### `GaussianPartial::convolve_integer`

```rust
pub fn convolve_integer<T: Scalar, const D: usize>(
    &self,
    src: View<'_, T, D>,
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Compute a Gaussian partial with one final rounded, saturating integer store. Each pass preserves signed, fractional results in Float64 until that store. Use `Self::required_integer_workspace` to check the cache size in advance.

- `src` — Packed YX or ZYX integer image.
- `dst` — Output image of the same type and shape.

### `derivatives::gradient_into`

```rust
pub fn gradient_into<const D: usize>(
    src: View<'_, f32, D>,
    boundary: Boundary,
    dst: GradientField<'_, D>,
) -> Result<(), ImageError>
where
    Shape<D>: Spatial<D>,
```

Estimate the intensity gradient along X and Y, and along Z in a volume.

Each component uses the centered difference `(next - previous) / 2` with unit voxel spacing. For example, if intensity increases by one per step along X, the interior X component is `+1`.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `boundary` — Physical XY extension rule. The Z exterior is zero.
- `dst` — A Vector2 of X, Y views or a Vector3 of X, Y, Z views with the same region.

### `derivatives::GradientField`

```rust
pub type GradientField<'a, const D: usize> = <Shape<D> as Spatial<D>>::Vector<ViewMut<'a, f32, D>>;
```

Independent destination views in X, Y or X, Y, Z order.

### `derivatives::harris_response2_into`

```rust
pub fn harris_response2_into(
    src: SymmetricMatrix2<&[f32]>,
    k: f32,
    dst: &mut [f32],
) -> Result<(), ImageError>
```

Score planar corners as determinant minus `k` times the squared trace. Pass equally long XX, XY and YY fields and one output per matrix.

### `derivatives::harris_response3_into`

```rust
pub fn harris_response3_into(
    src: SymmetricMatrix3<&[f32]>,
    k: f32,
    dst: &mut [f32],
) -> Result<(), ImageError>
```

Measure corner strength with the 3D Harris response, determinant minus `k` times trace cubed.

- `src` — Structure tensor components at matching positions in six independent Float32 slices.
- `k` — Penalty coefficient. For a positive semidefinite tensor, choose a value below 1/27 (for example 0.005) to allow positive scores.
- `dst` — One Float32 score per matrix. All seven slices must have equal length.

Pass the resulting field to `crate::View::extrema` to select corners.

### `derivatives::hessian_into`

```rust
pub fn hessian_into<const D: usize>(
    src: View<'_, f32, D>,
    boundary: Boundary,
    dst: SymmetricField<'_, D>,
) -> Result<(), ImageError>
where
    Shape<D>: Spatial<D>,
```

Compute the Hessian, the symmetric matrix of second derivatives of image intensity at each voxel.

The diagonal entries XX, YY and (in 3D) ZZ measure curvature along each axis. The mixed entries XY, XZ and YZ measure how the slope along one axis changes along another. For example, at an interior voxel the intensity function `x² + 3xy` gives XX = 2 and XY = 3.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `boundary` — Physical XY extension rule. The Z exterior is zero.
- `dst` — A SymmetricMatrix2 (XX, XY, YY) or SymmetricMatrix3 (XX, XY, XZ, YY, YZ, ZZ) of matching views.

### `derivatives::hessian_response3_into`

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

### `derivatives::HessianResponse`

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

### `derivatives::laplacian_into`

```rust
pub fn laplacian_into<const D: usize>(
    src: View<'_, f32, D>,
    boundary: Boundary,
    dst: ViewMut<'_, f32, D>,
) -> Result<(), ImageError>
where
    Shape<D>: Spatial<D>,
```

Compute the Laplacian as XX + YY in a plane or XX + YY + ZZ in a volume. A bright peak on a darker background gives a negative response at its center.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `boundary` — Physical XY extension rule. The Z exterior is zero.
- `dst` — Writable view of the target shape, with one result per output position.

### `derivatives::Partial`

```rust
pub struct Partial(/* private fields */);
```

Differentiate a Float32 image along one axis with a centered finite difference.

The kernel borrows fixed coefficients and needs no scratch storage. The first derivative of a rising unit ramp is +1 away from the boundary.

```rust
use chunkprocessing::{convolution::Axis, derivatives::Partial, Boundary, Shape, View, ViewMut};
let shape = Shape::new([1, 1, 3])?;
let dx = Partial::new(Axis::X, 1)?.boundary(Boundary::Nearest);
let mut dst = [0.; 3];
dx.convolve(View::new(&[1., 2., 3.], shape)?, ViewMut::new(&mut dst, shape)?)?;
assert_eq!(dst, [0.5, 1., 0.5]); // true
```

**Streaming and advanced methods** · [`Partial::convolve_windowed`](#partialconvolve_windowed)

#### `Partial::new`

```rust
pub fn new(axis: Axis, order: usize) -> Result<Self, ImageError>
```

Select a centered stencil at unit sample spacing with zero exterior.

- `axis` — Spatial coordinate along which to differentiate.
- `order` — Derivative order from 1 through 6.

#### `Partial::boundary`

```rust
pub fn boundary(self, boundary: Boundary) -> Self
```

Choose how to extend the image at both ends of the selected axis.

- `boundary` — Extension rule. A constant fill must be finite.

#### `Partial::boundaries`

```rust
pub fn boundaries<const D: usize>(self, boundaries: [Boundary; D]) -> Self
```

Set exterior rules from a shared image boundary configuration.

- `boundaries` — Rules in YX or ZYX order. Only the derivative axis needs neighbors.

#### `Partial::convolve`

```rust
pub fn convolve<const D: usize>(
    &self,
    src: View<'_, f32, D>,
    dst: ViewMut<'_, f32, D>,
) -> Result<(), ImageError>
```

Compute the partial derivative over a complete image.

- `src` — Full YX or ZYX input image. Use Axis::X or Axis::Y for YX.
- `dst` — Writable image with the same shape.

### `derivatives::partial_into`

```rust
pub fn partial_into<const D: usize>(
    src: View<'_, f32, D>,
    axis: usize,
    order: usize,
    dst: ViewMut<'_, f32, D>,
) -> Result<(), ImageError>
```

Compute a partial derivative along one axis of a complete image.

Samples outside the image count as zero. The first-order stencil computes `(next - previous) / 2`, so a rising ramp gives a positive interior result. Use `Partial` to choose a different exterior and `partial_windowed_into` for a subregion.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `axis` — Zero-based array axis in YX or ZYX order.
- `order` — Finite difference order from 1 through 6.
- `dst` — Writable view of the target shape, with one result per output position.

**Example**

```rust
use chunkprocessing::{derivatives::partial_into, Shape, View, ViewMut};

let shape = Shape::new([1, 1, 3])?;
let src = View::new(&[1.0, 2.0, 3.0], shape)?;
let mut dst = [0.0; 3];
partial_into(src, 2, 1, ViewMut::new(&mut dst, shape)?)?;
assert_eq!(dst, [1.0, 1.0, -1.0]); // true
```

### `derivatives::sobel_into`

```rust
pub fn sobel_into<const D: usize>(
    src: View<'_, f32, D>,
    dst: ViewMut<'_, f32, D>,
) -> Result<(), ImageError>
where
    Shape<D>: Spatial<D>,
```

Measure edge strength using the magnitude of the 2D or 3D Sobel gradient. Smooth each transverse axis with normalized weights and treat samples outside the volume as zero.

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
pub fn structure_tensor_into<const D: usize>(
    src: View<'_, f32, D>,
    sigma: Option<(f64, usize)>,
    rho: Option<(f64, usize)>,
    dst: SymmetricField<'_, D>,
) -> Result<(), ImageError>
where
    Shape<D>: Spatial<D>,
```

Compute the structure tensor at each sample to describe how intensity varies in different directions. This call allocates temporary coefficients and scratch.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `sigma` — Initial smoothing as (scale, radius) in samples. None or zero scale skips this stage.
- `rho` — Product integration as (scale, radius) in samples. None or zero scale skips this stage.
- `dst` — A SymmetricMatrix2 (XX, XY, YY) or SymmetricMatrix3 (XX, XY, XZ, YY, YZ, ZZ) of matching views.

### `derivatives::SymmetricField`

```rust
pub type SymmetricField<'a, const D: usize> = <Shape<D> as Spatial<D>>::Matrix<ViewMut<'a, f32, D>>;
```

Writable upper triangle in XX, XY, YY or XX, XY, XZ, YY, YZ, ZZ order.

### Derivatives for streaming

Use windowed derivatives on planar tiles or volume slabs. The plane calls emit a single plane of a 3D result. For repeated structure tensor calculations, prepare [`StructureTensor`](#derivativesstructuretensor) once. Use [`apply_windowed`](#structuretensorapply_windowed) to write a tile or slab or [`apply`](#structuretensorapply) for a whole image.

[`Operator::apply`](#operatorapply) streams through a contiguous volume internally. Its workspace depends on the XY plane size, while the input and each output component must cover the whole volume.

- [GaussianPartial::axis_order](#gaussianpartialaxis_order) · [GaussianPartial::convolve_integer_with_workspace](#gaussianpartialconvolve_integer_with_workspace) · [GaussianPartial::convolve_with_workspace](#gaussianpartialconvolve_with_workspace) · [GaussianPartial::required_integer_workspace](#gaussianpartialrequired_integer_workspace)
- [GaussianPartial::required_workspace](#gaussianpartialrequired_workspace) · [gradient_plane_into](#derivativesgradient_plane_into) · [gradient_plane_with_boundary_into](#derivativesgradient_plane_with_boundary_into) · [gradient_windowed_into](#derivativesgradient_windowed_into)
- [hessian_plane_into](#derivativeshessian_plane_into) · [hessian_plane_with_boundary_into](#derivativeshessian_plane_with_boundary_into) · [hessian_windowed_into](#derivativeshessian_windowed_into) · [Kind](#derivativeskind)
- [laplacian_plane_into](#derivativeslaplacian_plane_into) · [laplacian_plane_with_boundary_into](#derivativeslaplacian_plane_with_boundary_into) · [laplacian_windowed_into](#derivativeslaplacian_windowed_into) · [Method](#derivativesmethod)
- [Operator](#derivativesoperator) · [OperatorSample](#derivativesoperatorsample) · [Partial::convolve_windowed](#partialconvolve_windowed) · [partial_windowed_into](#derivativespartial_windowed_into)
- [sobel_wide_into](#derivativessobel_wide_into) · [sobel_windowed_into](#derivativessobel_windowed_into) · [Spatial](#derivativesspatial) · [structure_tensor_windowed_into](#derivativesstructure_tensor_windowed_into)
- [StructureTensor](#derivativesstructuretensor) · [WideSobel](#derivativeswidesobel)

#### `GaussianPartial::axis_order`

```rust
pub fn axis_order<const D: usize>(
    self,
    axes: [usize; D],
) -> Result<Self, ImageError>
```

Change the order of evaluation while keeping all settings on their original axes. The default is YX or ZYX. Reordering can change rounding and the integer workspace requirement. Query storage after setting the order.

- `axes` — Permutation of array axes in YX or ZYX order, including skipped axes.

#### `GaussianPartial::convolve_integer_with_workspace`

```rust
pub fn convolve_integer_with_workspace<T: Scalar, const D: usize>(
    &self,
    src: View<'_, T, D>,
    work: &mut [f64],
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Compute a Gaussian partial with caller-owned coefficient and cache storage. Each pass uses Float64. Only the final integer store rounds to nearest with ties to even and saturates to the destination range.

- `src` — Packed YX or ZYX integer image.
- `work` — At least `Self::required_integer_workspace` Float64 elements.
- `dst` — Output image of the same type and shape.

#### `GaussianPartial::convolve_with_workspace`

```rust
pub fn convolve_with_workspace<T: Scalar, U: OperatorSample, const D: usize>(
    &self,
    src: View<'_, T, D>,
    work: &mut [U],
    dst: ViewMut<'_, U, D>,
) -> Result<(), ImageError>
```

Compute a floating-point Gaussian partial using caller-owned scratch. A single longest line also suffices when the preferred planes would exceed your memory budget. Both routes use the same filter coefficients.

- `src` — Packed YX or ZYX input image.
- `work` — `Self::required_workspace` destination elements or one longest line. Each active axis separately allocates its Float64 coefficients.
- `dst` — Matching Float32 or Float64 image.

#### `GaussianPartial::required_integer_workspace`

```rust
pub fn required_integer_workspace<const D: usize>(
    &self,
    shape: Shape<D>,
) -> Result<usize, ImageError>
```

Return the number of Float64 workspace elements for a Gaussian partial with integer output. This includes coefficients, a line and a tiled rolling cache.

- `shape` — Logical YX or ZYX image dimensions.

#### `GaussianPartial::required_workspace`

```rust
pub fn required_workspace<const D: usize>(
    &self,
    shape: Shape<D>,
) -> Result<usize, ImageError>
```

Return the preferred floating workspace in destination elements. A first partial in YX or ZYX order uses one XY plane per intermediate result (zero, one or two planes). Other orders use one longest line. Filter coefficients are allocated separately.

- `shape` — Full YX or ZYX image dimensions.

#### `derivatives::gradient_plane_into`

```rust
pub fn gradient_plane_into(
    src: PlaneWindow<'_, f32, impl AsRef<[f32]>>,
    z: usize,
    dst: Vector3<&mut [f32]>,
) -> Result<(), ImageError>
```

Estimate the X, Y and Z components of the intensity gradient on one XY plane.

Use the adjacent planes for the Z derivative and zero outside the volume. As in `gradient_into`, a unit rise along X gives an interior X component of +1.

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

Estimate the intensity gradient on one XY plane using the selected XY exterior.

The X, Y and Z components follow the sign convention of `gradient_plane_into`.

The boundary rule applies only at the physical X and Y edges. The Z derivative uses the adjacent planes and zero beyond the volume.

**Arguments**

- `src` — Center plane and its immediate Z neighbors, clipped to the volume.
- `z` — Global plane index, starting at zero.
- `boundary` — Physical XY extension rule. The Z exterior is zero.
- `dst` — One full XY plane per result component.

#### `derivatives::gradient_windowed_into`

```rust
pub fn gradient_windowed_into<const D: usize>(
    src: Window<'_, f32, D>,
    boundary: Boundary,
    dst: GradientField<'_, D>,
) -> Result<(), ImageError>
where
    Shape<D>: Spatial<D>,
```

Compute the same intensity gradient as `gradient_into` for an XY tile or full-XY slab. Supply a one-sample halo clipped at physical edges. A periodic tile must cover any wrapped axis.

**Arguments**

- `src` — Logical source with all interior neighbors required for the destination region.
- `boundary` — Physical XY extension rule. The Z exterior is zero.
- `dst` — A Vector2 of X, Y views or a Vector3 of X, Y, Z views with the same region.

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

Compute the six Hessian components on one XY plane using the selected XY exterior. The rule applies only in X and Y. Samples beyond the volume in Z count as zero.

**Arguments**

- `src` — Borrowed planes covering the clipped support at z.
- `z` — Global zero-based index of the output plane.
- `boundary` — Physical XY extension rule. The Z exterior is zero.
- `dst` — Six separate writable fields in XX, XY, XZ, YY, YZ, ZZ order.

#### `derivatives::hessian_windowed_into`

```rust
pub fn hessian_windowed_into<const D: usize>(
    src: Window<'_, f32, D>,
    boundary: Boundary,
    dst: SymmetricField<'_, D>,
) -> Result<(), ImageError>
where
    Shape<D>: Spatial<D>,
```

Compute the same second derivatives as `hessian_into` for an XY tile or full-XY slab. Supply a one-sample halo clipped at physical edges. A periodic tile must cover any wrapped axis.

**Arguments**

- `src` — Logical source with all interior neighbors required for the destination region.
- `boundary` — Physical XY extension rule. The Z exterior is zero.
- `dst` — A SymmetricMatrix2 (XX, XY, YY) or SymmetricMatrix3 (XX, XY, XZ, YY, YZ, ZZ) of matching views.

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

Compute the Laplacian on one XY plane using the selected XY exterior.

The boundary rule applies only at the physical X and Y edges. The Z derivative uses the adjacent planes and zero beyond the volume.

**Arguments**

- `src` — Center plane and its immediate Z neighbors, clipped to the volume.
- `z` — Global plane index, starting at zero.
- `boundary` — Physical XY extension rule. The Z exterior is zero.
- `dst` — One full XY plane per result component.

#### `derivatives::laplacian_windowed_into`

```rust
pub fn laplacian_windowed_into<const D: usize>(
    src: Window<'_, f32, D>,
    boundary: Boundary,
    dst: ViewMut<'_, f32, D>,
) -> Result<(), ImageError>
where
    Shape<D>: Spatial<D>,
```

Compute the Laplacian for an XY tile or full-XY slab using the same stencil as `laplacian_into`.

**Arguments**

- `src` — Logical source with all interior neighbors required for the destination region.
- `boundary` — Physical XY extension rule. The Z exterior is zero.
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

- `Centered` — Smooth once, then take centered differences. Apply the boundary rule to the smoothed samples. The first derivative is half the difference between the next and previous samples. For a Hessian, use three-point second differences on the diagonal and successive first differences for the mixed terms.
- `Gaussian` — Differentiate with a sampled first derivative of the Gaussian along one axis and smooth along the other two. Requires positive `sigma`. If the sampled radius rounds to zero, the derivative is zero.
- `Centered4` — Use a fourth-order centered first difference over five positions. Extend the input using the selected boundary rule before smoothing, so the stencil can use smoothed values beyond the image.

#### `derivatives::Operator`

```rust
pub struct Operator { /* private fields */ }
```

Compute the gradient, Hessian or structure tensor eigenpairs of a dense 3D image.

Use `Kind::Gradient` to measure how fast intensity changes along each axis or `Kind::Hessian` to measure local curvature. Derivatives are in voxel units, with one sample step along each axis. Gradients and Hessians default to zero exterior. Choose the extension with `Self::boundary`. `Method` determines when it applies.

For local orientation, the operator averages gradient outer products at scale `rho` and diagonalizes the resulting structure tensor. `Kind::Largest` gives the direction of greatest variation, often the normal to a surface. `Kind::Smallest` can trace a fiber along which intensity varies little. Choose `Kind::Middle` for the intermediate direction or `Kind::Full` for all three. A direction is unique up to sign only when its eigenvalue is distinct. In a constant region no direction is preferred. For the six matrix entries themselves, see `StructureTensor`, which has its own derivative and boundary rules.

Prepare coefficients once with `Operator::new` and call `Operator::apply`. To reuse scratch, obtain its length from `Operator::required_workspace` and call `Operator::apply_with_workspace`. For a given operator, scratch size depends only on the height and width of an XY plane.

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
let operator = Operator::new(Kind::Gradient, Method::Centered, 0.0, 0.0)?.boundary(chunkprocessing::Boundary::Nearest);
let [mut dz, mut dy, mut dx] = [[0.0; 27]; 3];
operator.apply(src, &mut [&mut dz, &mut dy, &mut dx])?;
assert_eq!([dz[13], dy[13], dx[13]], [100.0, 10.0, 1.0]); // true
assert_eq!(dx[12], 0.5); // true
```

**Streaming and advanced methods** · [`Operator::required_workspace`](#operatorrequired_workspace) · [`Operator::apply_with_workspace`](#operatorapply_with_workspace)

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

##### `Operator::boundary`

```rust
pub fn boundary(self, boundary: Boundary) -> Self
```

Select the physical exterior for smoothing and differentiating the input. Gradients and Hessians default to zero. Tensor integration keeps its own nearest-edge convention for the product fields.

- `boundary` — Sampling rule for all three axes. Constants must be finite.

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
    out: &mut [&mut [T]],
) -> Result<(), ImageError>
```

Compute the requested derivative or tensor fields, reserving the operator’s temporary planes.

**Arguments**

- `src` — A contiguous Float32 or Float64 volume. Supply finite samples with representable intermediate results.
- `out` — One independent writable slice per component in `Kind` order, each with exactly `src.shape().elements()?` entries of the input type.

**Errors**

Before writing, returns `ImageError::Layout` for noncontiguous input, `ImageError::Buffer` for the wrong number or length of output slices, or `ImageError::Workspace` for insufficient scratch.

##### `Operator::apply_with_workspace`

```rust
pub fn apply_with_workspace<T: OperatorSample>(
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

#### `Partial::convolve_windowed`

```rust
pub fn convolve_windowed(
    &self,
    src: Window<'_, f32, 3>,
    dst: ViewMut<'_, f32, 3>,
) -> Result<(), ImageError>
```

Differentiate the requested region without copying the input halo.

- `src` — Input window covering the stencil, including any wrapped neighbors.
- `dst` — Output view defining the requested global region.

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

#### `derivatives::sobel_wide_into`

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

#### `derivatives::sobel_windowed_into`

```rust
pub fn sobel_windowed_into<const D: usize>(
    src: Window<'_, f32, D>,
    dst: ViewMut<'_, f32, D>,
) -> Result<(), ImageError>
where
    Shape<D>: Spatial<D>,
```

Measure Sobel edge strength in the destination region using neighboring samples from the borrowed window. In 2D smooth the transverse axis with `[1,2,1]/4`. In 3D smooth Z then Y/X for the first two differences, X then Y for the last. Reuse the same 3 by 3 neighborhood of row segments for all three.

**Arguments**

- `src` — Logical source with all interior neighbors required for the destination region.
- `dst` — Output view defining the requested global region.

#### `derivatives::Spatial`

```rust
pub trait Spatial<const D: usize> {
    type Vector<C>;
    type Matrix<C>;
}
```

Associate each image rank with the matching Cartesian field types. The source shape chooses this implementation at compile time.

##### `Spatial::Vector`

```rust
type Vector<C>
```

Vector2 for a plane or Vector3 for a volume.

##### `Spatial::Matrix`

```rust
type Matrix<C>
```

SymmetricMatrix2 for a plane or SymmetricMatrix3 for a volume.

#### `derivatives::structure_tensor_windowed_into`

```rust
pub fn structure_tensor_windowed_into<const D: usize>(
    src: Window<'_, f32, D>,
    sigma: Option<(f64, usize)>,
    rho: Option<(f64, usize)>,
    dst: SymmetricField<'_, D>,
) -> Result<(), ImageError>
where
    Shape<D>: Spatial<D>,
```

Compute the structure tensor in the requested region using neighboring samples from the window. This call allocates temporary coefficients and scratch.

`sigma` smooths the image and `rho` smooths the gradient products. Each is an optional (standard deviation, radius) pair in samples. Use `StructureTensor` to reuse coefficients and supply scratch.

**Arguments**

- `src` — Logical source with all interior neighbors required for the destination region.
- `sigma` — Initial smoothing as (scale, radius) in samples. None or zero scale skips this stage.
- `rho` — Product integration as (scale, radius) in samples. None or zero scale skips this stage.
- `dst` — A SymmetricMatrix2 (XX, XY, YY) or SymmetricMatrix3 (XX, XY, XZ, YY, YZ, ZZ) of matching views.

```rust
use chunkprocessing::{Shape, structure_tensor_windowed_into, SymmetricMatrix3, ViewMut, Window};
let ramp: [f32; 27] = std::array::from_fn(|i| (i % 3) as f32);
let shape = Shape::new([3; 3])?;
let src = Window::whole(&ramp, shape)?;
let mut fields = [[0.; 27]; 6];
let [xx, xy, xz, yy, yz, zz] = fields.each_mut().map(|p| ViewMut::new(p, shape));
let dst = SymmetricMatrix3::from_array([xx?, xy?, xz?, yy?, yz?, zz?]);
structure_tensor_windowed_into(src, None, None, dst)?;
assert_eq!(fields.map(|p| p[13]), [1., 0., 0., 0., 0., 0.]); // true
```

#### `derivatives::StructureTensor`

```rust
pub struct StructureTensor { /* private fields */ }
```

Reusable structure tensor filter. Each output matrix is the outer product of the image gradient, optionally smoothed over a neighborhood. Use `Self::required_workspace` and `Self::apply_with_workspace` for allocation-free execution.

**Streaming and advanced methods** · [`StructureTensor::required_workspace`](#structuretensorrequired_workspace) · [`StructureTensor::apply_with_workspace`](#structuretensorapply_with_workspace) · [`StructureTensor::apply_windowed`](#structuretensorapply_windowed)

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
pub fn required_workspace<const D: usize>(
    &self,
    domain: Shape<D>,
    out: Region<D>,
) -> Result<usize, ImageError>
where
    Shape<D>: Spatial<D>,
```

Return the number of Float32 scratch elements needed to emit a planar tile or full-XY slab.

**Arguments**

- `domain` — Full physical image shape, including parts outside the borrowed region.
- `out` — Global output region. In 3D this must span both X and Y.

##### `StructureTensor::apply`

```rust
pub fn apply<const D: usize>(
    &self,
    src: View<'_, f32, D>,
    dst: SymmetricField<'_, D>,
) -> Result<(), ImageError>
where
    Shape<D>: Spatial<D>,
```

Compute the three or six independent tensor components for a complete image.

This temporarily allocates `Self::required_workspace` Float32 elements. Planar scratch holds rolling rows. In 3D the gradients occupy three full volumes. For bounded slabs use `Self::apply_windowed` with caller storage.

**Arguments**

- `src` — Complete input image in YX or ZYX order.
- `dst` — A SymmetricMatrix2 (XX, XY, YY) or SymmetricMatrix3 (XX, XY, XZ, YY, YZ, ZZ) of matching views.

##### `StructureTensor::apply_with_workspace`

```rust
pub fn apply_with_workspace<const D: usize>(
    &self,
    src: View<'_, f32, D>,
    work: &mut [f32],
    dst: SymmetricField<'_, D>,
) -> Result<(), ImageError>
where
    Shape<D>: Spatial<D>,
```

Compute the structure tensor using caller-provided scratch.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `work` — Float32 elements from required_workspace for the domain and output region.
- `dst` — A SymmetricMatrix2 (XX, XY, YY) or SymmetricMatrix3 (XX, XY, XZ, YY, YZ, ZZ) of matching views.

##### `StructureTensor::apply_windowed`

```rust
pub fn apply_windowed<const D: usize>(
    &self,
    src: Window<'_, f32, D>,
    work: &mut [f32],
    dst: SymmetricField<'_, D>,
) -> Result<(), ImageError>
where
    Shape<D>: Spatial<D>,
```

Compute the structure tensor for a planar tile or a slab of full XY planes. All views must have the same origin and shape. Supply a halo of the two active radii plus one sample, clipped only at physical edges.

**Arguments**

- `src` — Logical source with all interior neighbors required for the destination region.
- `work` — Float32 elements from required_workspace for the domain and output region.
- `dst` — A SymmetricMatrix2 (XX, XY, YY) or SymmetricMatrix3 (XX, XY, XZ, YY, YZ, ZZ) of matching views.

#### `derivatives::WideSobel`

```rust
pub trait WideSobel:
    SobelSample
    + Into<i64>
    + MagnitudeConversion { }
```

An integer sample type accepted by `sobel_wide_into`.

Use `T: WideSobel` for signed or unsigned 8-, 16- and 32-bit inputs. The kernel converts the magnitude to `SobelSample::Output`, the same destination type used by `sobel_magnitude_into`.

## fft

**Whole images and shared types** · [Streaming and advanced use](#fft-for-streaming)

- [Complex](#fftcomplex) · [Component](#fftcomponent) · [component_into](#fftcomponent_into) · [conjugate_into](#fftconjugate_into)
- [forward_in_place](#fftforward_in_place) · [forward_into](#fftforward_into) · [forward_real_into](#fftforward_real_into) · [inverse_in_place](#fftinverse_in_place)
- [inverse_into](#fftinverse_into) · [inverse_real_into](#fftinverse_real_into) · [shift_into](#fftshift_into)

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
pub fn forward_in_place<const D: usize>(
    data: ViewMut<'_, Complex32, D>,
) -> Result<(), ImageError>
```

Replace a complex image with its unscaled Fourier spectrum.

**Arguments**

- `data` — Contiguous complex image in YX or ZYX order.

### `fft::forward_into`

```rust
pub fn forward_into<const D: usize>(
    src: View<'_, Complex32, D>,
    dst: ViewMut<'_, Complex32, D>,
) -> Result<(), ImageError>
```

Compute the unscaled Fourier transform of a complex image, preserving the input.

**Arguments**

- `src` — Contiguous complex samples in YX or ZYX order.
- `dst` — Separate full spectrum of the same shape.

### `fft::forward_real_into`

```rust
pub fn forward_real_into<const D: usize>(
    src: View<'_, f32, D>,
    dst: ViewMut<'_, Complex32, D>,
) -> Result<(), ImageError>
```

Transform real samples into a packed spectrum of shape `[D,H,W/2+1]`. Preserves the input using a temporary row of W floats. If the input can be overwritten, `forward_real_destructive_into` avoids copying each row.

**Arguments**

- `src` — Borrowed samples in contiguous row-major order.
- `dst` — Complex bins in YX or ZYX order with X length floor(W/2) + 1.

### `fft::inverse_in_place`

```rust
pub fn inverse_in_place<const D: usize>(
    data: ViewMut<'_, Complex32, D>,
) -> Result<(), ImageError>
```

Replace a full complex spectrum with its normalized inverse transform.

**Arguments**

- `data` — Contiguous unshifted spectrum in YX or ZYX order.

### `fft::inverse_into`

```rust
pub fn inverse_into<const D: usize>(
    src: View<'_, Complex32, D>,
    dst: ViewMut<'_, Complex32, D>,
) -> Result<(), ImageError>
```

Reconstruct a complex image from a full spectrum, dividing by the sample count.

**Arguments**

- `src` — Contiguous unshifted complex spectrum, preserved on return.
- `dst` — Separate complex image of the same shape.

### `fft::inverse_real_into`

```rust
pub fn inverse_real_into<const D: usize>(
    src: View<'_, Complex32, D>,
    dst: ViewMut<'_, f32, D>,
) -> Result<(), ImageError>
```

Reconstruct a real image in `dst` while preserving the original spectrum in `src`. This allocates one writable copy of the spectrum. Use `inverse_real_destructive_into` to avoid that allocation.

**Arguments**

- `src` — Borrowed spectrum in unshifted frequency order.
- `dst` — Spatial samples at the original width, including odd widths.

### `fft::shift_into`

```rust
pub fn shift_into<const D: usize>(
    src: View<'_, Complex32, D>,
    dst: ViewMut<'_, Complex32, D>,
) -> Result<(), ImageError>
```

Shift each frequency axis into a separate destination. Both views must be contiguous, start at the origin and have matching extents.

**Arguments**

- `src` — Borrowed samples in contiguous row-major order.
- `dst` — Separate storage of the matching logical size.

### FFT for streaming

- [forward_real_destructive_into](#fftforward_real_destructive_into) · [inverse_real_destructive_into](#fftinverse_real_destructive_into) · [Plan](#fftplan)

#### `fft::forward_real_destructive_into`

```rust
pub fn forward_real_destructive_into<const D: usize>(
    src: ViewMut<'_, f32, D>,
    dst: ViewMut<'_, Complex32, D>,
) -> Result<(), ImageError>
```

Transform a disposable real image into a separate packed complex spectrum.

This lends each X row directly to the FFT, avoiding a temporary row and a copy of every input sample. The caller retains both buffers. To keep the image intact, use `forward_real_into`.

**Arguments**

- `src` — Writable contiguous image. Its contents are unspecified after execution.
- `dst` — Complex spectrum of shape `[D, H, W / 2 + 1]`, with integer division.

#### `fft::inverse_real_destructive_into`

```rust
pub fn inverse_real_destructive_into<const D: usize>(
    src: ViewMut<'_, Complex32, D>,
    dst: ViewMut<'_, f32, D>,
) -> Result<(), ImageError>
```

Reconstruct a real image in `dst` using the packed spectrum in `src` as workspace.

The inverse Y pass and any preceding inverse Z pass reuse `src` for intermediate values. The final X pass writes normalized real samples to `dst`. This saves a full spectrum copy. Use `inverse_real_into` if you need the original spectrum again.

**Arguments**

- `src` — Writable packed spectrum. Its contents are unspecified after execution.
- `dst` — Spatial samples at the original width, including odd widths.

#### `fft::Plan`

```rust
pub struct Plan(/* private fields */);
```

Immutable, shareable transform. Planning allocates tables. Execution borrows only the supplied buffers. Give concurrent calls separate scratch.

**Streaming and advanced methods** · [`Plan::complex_1d`](#plancomplex_1d) · [`Plan::forward_work_len`](#planforward_work_len) · [`Plan::inverse_work_len`](#planinverse_work_len) · [`Plan::forward_real_destructive_into`](#planforward_real_destructive_into) · [`Plan::inverse_real_destructive_into`](#planinverse_real_destructive_into) · [`Plan::forward_1d_in_place`](#planforward_1d_in_place) · [`Plan::inverse_1d_in_place`](#planinverse_1d_in_place)

##### `Plan::real`

```rust
pub fn real<const D: usize>(shape: Shape<D>) -> Result<Self, ImageError>
```

Prepare a reusable Fourier transform between real images and packed complex spectra. Keep the original width for the inverse.

**Arguments**

- `shape` — Logical image dimensions in array order, fastest axis last.

##### `Plan::complex`

```rust
pub fn complex<const D: usize>(shape: Shape<D>) -> Result<Self, ImageError>
```

Prepare forward and inverse Fourier transforms for complex data with a full spectrum.

**Arguments**

- `shape` — Logical image dimensions in array order, fastest axis last.

##### `Plan::complex_1d`

```rust
pub fn complex_1d(length: usize) -> Result<Self, ImageError>
```

Prepare a one-dimensional Fourier transform for batches of equal-length signals. The number of signals can vary between calls to `Self::forward_1d_in_place` and `Self::inverse_1d_in_place`.

**Arguments**

- `length` — Positive number of samples along the transformed axis.

##### `Plan::forward_work_len`

```rust
pub fn forward_work_len(&self) -> usize
```

Return the forward scratch length in `Complex32` elements. The preserving real forward also requires a separate row of W Float32 samples.

##### `Plan::inverse_work_len`

```rust
pub fn inverse_work_len(&self) -> usize
```

Return the inverse scratch length in `Complex32` elements. The preserving real inverse also requires a writable packed spectrum.

##### `Plan::forward_real_into`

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
- `dst` — Complex bins in YX or ZYX order with X length floor(W/2) + 1.

##### `Plan::forward_real_destructive_into`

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

##### `Plan::inverse_real_into`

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

##### `Plan::inverse_real_destructive_into`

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

##### `Plan::forward_into`

```rust
pub fn forward_into(
    &self,
    src: &[Complex32],
    work: &mut [Complex32],
    dst: &mut [Complex32],
) -> Result<(), ImageError>
```

Compute the unscaled Fourier transform of a complex image, preserving the input.

**Arguments**

- `src` — Complex samples of the planned shape.
- `work` — At least `Self::forward_work_len` complex scratch elements.
- `dst` — Separate full spectrum of the same shape.

##### `Plan::inverse_into`

```rust
pub fn inverse_into(
    &self,
    src: &[Complex32],
    work: &mut [Complex32],
    dst: &mut [Complex32],
) -> Result<(), ImageError>
```

Reconstruct a complex image from a full spectrum, dividing by the sample count.

**Arguments**

- `src` — Unshifted spectrum of the planned shape, preserved on return.
- `work` — At least `Self::inverse_work_len` complex scratch elements.
- `dst` — Separate complex image of the same shape.

##### `Plan::forward_in_place`

```rust
pub fn forward_in_place(
    &self,
    data: &mut [Complex32],
    work: &mut [Complex32],
) -> Result<(), ImageError>
```

Replace a complex image or interleaved 1D batch with its unscaled Fourier transform.

**Arguments**

- `data` — All complex samples in the planned layout.
- `work` — At least `Self::forward_work_len` complex scratch elements.

##### `Plan::inverse_in_place`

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

##### `Plan::forward_1d_in_place`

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

##### `Plan::inverse_1d_in_place`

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

## geometry

**Whole images and shared types** · [Streaming and advanced use](#geometry-for-streaming)

- [CriticalKind](#geometrycriticalkind) · [CriticalPoint](#geometrycriticalpoint) · [CriticalPoint2](#geometrycriticalpoint2) · [Draw](#geometrydraw)
- [intersect_curves](#geometryintersect_curves) · [intersect_line_surface](#geometryintersect_line_surface) · [intersect_line_triangle](#geometryintersect_line_triangle) · [intersect_lines](#geometryintersect_lines)
- [intersect_surfaces](#geometryintersect_surfaces) · [intersect_triangles](#geometryintersect_triangles) · [Length](#geometrylength) · [SurfaceArea](#geometrysurfacearea)
- [ZOrder](#geometryzorder) · [ZSpan](#geometryzspan)

### `geometry::CriticalKind`

```rust
#[repr(u64)]
pub enum CriticalKind {
    Unknown = 0,
    Maximum = 1,
    Minimum = 2,
    Saddle = 3,
    Degenerate = 4,
}
```

Select the polarity of a grid search or describe a stationary point’s Hessian. Grid searches accept Unknown, Maximum and Minimum. Hessian classification always returns a measured kind, including Degenerate for a zero eigenvalue.

- `Unknown` — Accept either strict peak or strict trough, with an absolute threshold.
- `Maximum` — All Hessian eigenvalues are negative.
- `Minimum` — All Hessian eigenvalues are positive.
- `Saddle` — The Hessian has both positive and negative eigenvalues.
- `Degenerate` — At least one Hessian eigenvalue is zero to working precision. The cutoff is 128 times Float64 epsilon times the largest absolute eigenvalue.

### `geometry::CriticalPoint`

```rust
#[repr(C)]
pub struct CriticalPoint {
    pub position: Point3<f64>,
    pub eigenvalues: [f64; 3],
    pub kind: CriticalKind,
}
```

A stationary location with the eigenvalues of the sampled intensity Hessian.

- `position` — Fractional XYZ sample coordinates relative to the global image origin.
- `eigenvalues` — Interpolated Hessian eigenvalues in descending algebraic order.
- `kind` — Local classification using the signs of the three eigenvalues.

### `geometry::CriticalPoint2`

```rust
pub struct CriticalPoint2 {
    pub position: Point2<f64>,
    pub eigenvalues: [f64; 2],
    pub kind: CriticalKind,
}
```

A stationary point of an XY image classified by the interpolated Hessian.

- `position` — Subpixel XY coordinates in sample units with the first center at (0,0).
- `eigenvalues` — Two principal curvatures in descending algebraic order.
- `kind` — Local behavior inferred from the curvature signs.

### `geometry::Draw`

```rust
pub trait Draw<const D: usize> {
    // Required method
    fn draw_into<T: Copy>(
        &self,
        value: T,
        dst: ViewMut<'_, T, D>,
    ) -> Result<(), ImageError>;
}
```

Paint the cells touched by points, segments or triangular faces. Import this trait to draw a primitive, a slice of primitives, a curve or a surface mesh. Points use Float64 coordinates or integer grid indices (`usize`). A `CriticalPoint` is drawn at its position. Segments, triangles, curves and meshes use Float64 vertices. Coordinates are XY or XYZ sample centers. Touching a shared face, edge or corner marks every incident cell. A mesh draws its surface only.

```rust
use chunkprocessing::{geometry::Draw, Line, Point2, Shape, ViewMut};
let line = Line { a: Point2 { x: 0., y: 0. }, b: Point2 { x: 2., y: 2. } };
let mut pixels = [0u8; 9];
line.draw_into(5, ViewMut::new(&mut pixels, Shape::new([3,3])?)?)?;
assert_eq!(pixels, [5,5,0, 5,5,5, 0,5,5]); // true
```

#### `Draw::draw_into`

```rust
fn draw_into<T: Copy>(
    &self,
    value: T,
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Set intersected pixels or voxels without clearing the rest of the image. Use finite coordinates of magnitude at most 2^52. A batch is validated before writing. There is no heap scratch or implicit closing of curves.

- `value` — Replacement sample, copied exactly on every hit.
- `dst` — Existing YX or ZYX image, optionally strided. Position tiles with `ViewMut::at`. Exclusive ends may be at most 2^52. Draw a single XY plane into a depth-one view at its global Z index.

### `geometry::intersect_curves`

```rust
pub fn intersect_curves<'a>(
    a: &'a [Line<Point2<f64>>],
    b: &'a [Line<Point2<f64>>],
) -> impl Iterator<Item = Point2<f64>> + 'a
```

Visit XY crossings of two curves in segment-pair order without allocating. Shared endpoints may appear several times. See `intersect_lines`.

- `a`, `b` — Borrowed segment lists or streamed parts of two curves.

### `geometry::intersect_line_surface`

```rust
pub fn intersect_line_surface(
    line: Line<Point3<f64>>,
    faces: &[Triangle<f64>],
) -> impl Iterator<Item = Point3<f64>> + '_
```

Visit transverse hits in face order, retaining repeated shared-edge hits.

- `line` — Closed XYZ segment.
- `faces` — Borrowed triangle batch in the same coordinates.

### `geometry::intersect_line_triangle`

```rust
pub fn intersect_line_triangle(
    line: Line<Point3<f64>>,
    face: Triangle<f64>,
) -> Option<Point3<f64>>
```

Locate a transverse crossing of a finite XYZ segment and a triangular face. Include the perimeter and endpoints. Ignore coplanar segments and collapsed faces.

- `line` — Closed segment in the coordinate system of `face`.
- `face` — Finite triangle in either winding order.

### `geometry::intersect_lines`

```rust
pub fn intersect_lines(
    a: Line<Point2<f64>>,
    b: Line<Point2<f64>>,
) -> Option<Point2<f64>>
```

Find the XY crossing of two closed straight segments. Endpoints count. Parallel, collinear and zero-length pairs return None.

- `a`, `b` — Finite segments in the same Cartesian coordinate system.

### `geometry::intersect_surfaces`

```rust
pub fn intersect_surfaces<'a>(
    a: &'a [Triangle<f64>],
    b: &'a [Triangle<f64>],
) -> impl Iterator<Item = Line<Point3<f64>>> + 'a
```

Visit intersection segments of two surfaces without a global vertex table. Each pair of faces contributes at most one segment. Preselect spatially overlapping batches to limit the number of pair tests.

- `a`, `b` — Borrowed XYZ face batches. Shared edges can yield repeated segments.

### `geometry::intersect_triangles`

```rust
pub fn intersect_triangles(
    a: Triangle<f64>,
    b: Triangle<f64>,
) -> Option<Line<Point3<f64>>>
```

Return the segment common to two nonparallel triangular faces. Ignore coplanar overlap, collapsed faces and point contacts. Order endpoints by increasing coordinate along the dominant direction.

- `a`, `b` — Finite XYZ triangles in a common coordinate system.

### `geometry::Length`

```rust
pub trait Length<const D: usize> {
    // Required method
    fn length(&self, spacing: [f64; D]) -> Result<f64, ImageError>;
}
```

Measure the total length of a borrowed batch of XY or XYZ segments. Use the written prefix of a contour or intersection buffer.

#### `Length::length`

```rust
fn length(&self, spacing: [f64; D]) -> Result<f64, ImageError>
```

Sum distances along explicit segments in input order. Empty batches give zero.

- `spacing` — Positive finite sample sizes in XY or XYZ order, matching the endpoints.

### `geometry::SurfaceArea`

```rust
pub trait SurfaceArea {
    // Required method
    fn surface_area(&self, spacing: [f64; 3]) -> Result<f64, ImageError>;
}
```

Measure a borrowed batch of triangles without constructing a mesh.

#### `SurfaceArea::surface_area`

```rust
fn surface_area(&self, spacing: [f64; 3]) -> Result<f64, ImageError>
```

Sum unsigned physical areas in input order. Empty batches give zero. Use the same spacing for all batches and add the returned areas.

- `spacing` — Positive finite sample sizes in XYZ order.

### `geometry::ZOrder`

```rust
pub trait ZOrder {
    // Required methods
    fn z_order(&self) -> Result<ZSpan, ImageError>;
    fn sort_by_z_in_place(&mut self) -> Result<ZSpan, ImageError>;
}
```

Check or prepare XYZ geometry for a forward sweep through output planes. Untransformed detector batches from layer Z can go directly to planes Z and Z+1 with `super::Draw`. Neither drawing nor detection requires sorting.

#### `ZOrder::z_order`

```rust
fn z_order(&self) -> Result<ZSpan, ImageError>
```

Inspect a primitive slice, curve or mesh in one pass without mutation. Use the bounds to skip disjoint output slabs or retire a completed batch.

#### `ZOrder::sort_by_z_in_place`

```rust
fn sort_by_z_in_place(&mut self) -> Result<ZSpan, ImageError>
```

Order complete records by first touched plane without allocating. Validate the entire batch first. Already ordered batches remain unchanged. Otherwise equal keys may change order. Vertex order is preserved.

### `geometry::ZSpan`

```rust
pub struct ZSpan {
    pub first_plane: i64,
    pub end_plane: i64,
    pub is_sorted: bool,
}
```

Planes touched by a batch before clipping to a particular destination. Bounds include possible negative indices and are both zero for an empty batch.

- `first_plane` — Lowest touched plane, inclusive.
- `end_plane` — One beyond the highest touched plane, including faces that span many layers.
- `is_sorted` — Whether the first touched planes are nondecreasing. End planes may be unordered.

### Geometry for streaming

- [ExtremaBatch](#geometryextremabatch) · [fast_extrema_plane_into](#geometryfast_extrema_plane_into) · [intersect_line_surface_into](#geometryintersect_line_surface_into) · [intersect_lines_into](#geometryintersect_lines_into)
- [intersect_surfaces_into](#geometryintersect_surfaces_into) · [IntersectionBatch](#geometryintersectionbatch) · [marching_tetrahedra_padded_plane_into](#geometrymarching_tetrahedra_padded_plane_into) · [marching_tetrahedra_plane_into](#geometrymarching_tetrahedra_plane_into)
- [MeshBatch](#geometrymeshbatch) · [scale_extrema_plane_into](#geometryscale_extrema_plane_into) · [surface_caps_plane_into](#geometrysurface_caps_plane_into) · [SurfaceFace](#geometrysurfaceface)
- [zero_lines_rows_into](#geometryzero_lines_rows_into) · [zero_surface_plane_into](#geometryzero_surface_plane_into)

#### `geometry::ExtremaBatch`

```rust
pub struct ExtremaBatch {
    pub written: usize,
    pub next_cell: Option<usize>,
}
```

Progress through complete cells of a volume or one Z layer.

- `written` — Number of initialized points in the destination prefix.
- `next_cell` — Next cell or interior grid sample in the same scan, or None when complete.

#### `geometry::fast_extrema_plane_into`

```rust
pub fn fast_extrema_plane_into(
    planes: [&[f32]; 3],
    shape: Shape<2>,
    kind: CriticalKind,
    threshold: f64,
    indices: &mut [i32],
) -> Result<usize, ImageError>
```

Find strict spatial extrema in the center of three response planes. Return the number of row-major offsets `y * width + x` written, skipping the XY border.

- `planes` — Previous, center and next response planes in Z order. Supply real neighbors.
- `shape` — Common YX dimensions of every response plane.
- `kind` — Maximum or Minimum selects one polarity. Unknown selects both. Saddle and Degenerate require curvature and are rejected.
- `threshold` — Inclusive cutoff as in `View::fast_extrema`. Ties fail.
- `indices` — Reserve one i32 per interior pixel. Only the returned prefix changes.

#### `geometry::intersect_line_surface_into`

```rust
pub fn intersect_line_surface_into(
    lines: &[Line<Point3<f64>>],
    faces: &[Triangle<f64>],
    first_pair: usize,
    dst: &mut [Point3<f64>],
) -> Result<IntersectionBatch, ImageError>
```

Write transverse crossings between XYZ segments and a surface, in segment then face order.

- `lines` — Finite XYZ segments, including both endpoints.
- `faces` — Finite triangles. A shared edge can give multiple hits.
- `first_pair` — Zero or `IntersectionBatch::next_pair` for these lists.
- `dst` — Space for at least one XYZ point.

#### `geometry::intersect_lines_into`

```rust
pub fn intersect_lines_into(
    a: &[Line<Point2<f64>>],
    b: &[Line<Point2<f64>>],
    first_pair: usize,
    dst: &mut [Point2<f64>],
) -> Result<IntersectionBatch, ImageError>
```

Write XY crossings of two segment lists into a reusable buffer. Visit every right segment for each left segment. Keep repeated endpoint hits.

- `a`, `b` — Finite XY segments in the same coordinate system.
- `first_pair` — Zero or `IntersectionBatch::next_pair` for these lists.
- `dst` — Space for at least one point. Only the written prefix changes.

#### `geometry::intersect_surfaces_into`

```rust
pub fn intersect_surfaces_into(
    a: &[Triangle<f64>],
    b: &[Triangle<f64>],
    first_pair: usize,
    dst: &mut [Line<Point3<f64>>],
) -> Result<IntersectionBatch, ImageError>
```

Write the transverse intersection segments of two surfaces in face-pair order.

- `a`, `b` — Finite triangles in the same XYZ coordinates. See `intersect_triangles`.
- `first_pair` — Zero or `IntersectionBatch::next_pair` for these lists.
- `dst` — Space for at least one XYZ segment.

#### `geometry::IntersectionBatch`

```rust
pub struct IntersectionBatch {
    pub written: usize,
    pub next_pair: Option<usize>,
}
```

Progress through two borrowed primitive lists in left-major order.

- `written` — Number of points or segments in the output prefix.
- `next_pair` — First untested pair, or None when every pair has been examined.

#### `geometry::marching_tetrahedra_padded_plane_into`

```rust
pub fn marching_tetrahedra_padded_plane_into<T: Scalar>(
    planes: [Option<View<'_, T, 2>>; 2],
    origins: [Point3<f64>; 2],
    iso: f64,
    first_cell: usize,
    dst: &mut [Triangle<f64>],
) -> Result<MeshBatch, ImageError>
```

Extract a bounded batch of isosurface triangles between two independent XY planes. Cells are visited in row order, including a virtual zero border. A cell is never split across calls. No heap storage or expanded planes are needed.

- `planes` — Lower and upper contiguous, origin-zero YX views of equal shape. Use None for one exterior plane at the first or last Z face.
- `origins` — Global XYZ positions of pixel (0,0) on both planes, including any exterior plane. Use integral indices within ±2^52 including padding.
- `iso` — Finite isovalue. Samples must be finite. Discard the current batch if a nonfinite sample is encountered during extraction.
- `first_cell` — Start at zero, then pass `MeshBatch::next_cell` for the same pair until it is None.
- `dst` — At least 12 triangles, enough for one complete cell. Only the first `MeshBatch::written` entries change on success.

#### `geometry::marching_tetrahedra_plane_into`

```rust
pub fn marching_tetrahedra_plane_into<T: Scalar>(
    planes: [View<'_, T, 2>; 2],
    origin: Point3<f64>,
    iso: f64,
    first_cell: usize,
    dst: &mut [Triangle<f64>],
) -> Result<MeshBatch, ImageError>
```

Trace the measured isosurface between two adjacent planes without padding. Each batch contains whole cells. Discard a failed batch on nonfinite data.

- `planes` — Lower and upper aligned contiguous YX planes, locally based at zero.
- `origin` — Integral global XYZ location of the first lower sample.
- `iso` — Finite level. Samples at or above it are inside.
- `first_cell` — Zero or the previous continuation on this pair.
- `dst` — At least 12 triangles. Only the reported prefix is initialized.

#### `geometry::MeshBatch`

```rust
pub struct MeshBatch {
    pub written: usize,
    pub next_cell: Option<usize>,
}
```

Progress through a contour or surface scan. No input borrow survives the call.

- `written` — Number of initialized segments or triangles in the output prefix.
- `next_cell` — First unprocessed cell for the same input, or None when complete.

#### `geometry::scale_extrema_plane_into`

```rust
pub fn scale_extrema_plane_into(
    lower: Option<[&[f32]; 3]>,
    current: [&[f32]; 3],
    upper: Option<[&[f32]; 3]>,
    shape: Shape<2>,
    contrast: f64,
    indices: &mut [i32],
) -> Result<usize, ImageError>
```

Find strict peaks and troughs across space and scale in precomputed response planes. Return the number of row-major XY offsets written for the current scale and center Z plane. See `View::scale_extrema` for neighborhood and tie rules.

- `lower` — Three Z planes at the previous scale, or None at the first scale.
- `current` — Previous, center and next Z planes at this scale.
- `upper` — Next scale, or None at the final scale. Supply at least one adjacent scale.
- `shape` — Common YX dimensions of every response plane.
- `contrast` — Inclusive, finite, nonnegative lower bound on absolute response.
- `indices` — Reserve one i32 per interior pixel. Only the returned prefix changes.

#### `geometry::surface_caps_plane_into`

```rust
pub fn surface_caps_plane_into<T: Scalar>(
    planes: [View<'_, T, 2>; 2],
    origin: Point3<f64>,
    iso: f64,
    face: SurfaceFace,
    first_cell: usize,
    dst: &mut [Triangle<f64>],
) -> Result<MeshBatch, ImageError>
```

Cap one physical boundary strip of a plane pair in caller storage. Process X and Y boundaries on each pair, MinZ on the first pair and MaxZ on the last. Use only faces on the global image boundary.

- `planes` — Same adjacent YX views as `marching_tetrahedra_plane_into`.
- `origin` — Integral global XYZ location of the first lower sample.
- `iso` — Same finite level as the open surface.
- `face` — Physical face to clip.
- `first_cell` — Zero or the previous continuation for this pair and face.
- `dst` — At least four triangles. Discard a failed batch on nonfinite data.

#### `geometry::SurfaceFace`

```rust
pub enum SurfaceFace {
    MinX,
    MaxX,
    MinY,
    MaxY,
    MinZ,
    MaxZ,
}
```

Physical image face to cap for display. Never cap an internal tile seam.

- `MinX` — First column.
- `MaxX` — Last column.
- `MinY` — First row.
- `MaxY` — Last row.
- `MinZ` — First plane.
- `MaxZ` — Last plane.

#### `geometry::zero_lines_rows_into`

```rust
pub fn zero_lines_rows_into<T: Scalar>(
    rows: [&[T]; 2],
    origin: Point2<f64>,
    dst: &mut [Line<Point2<f64>>],
) -> Result<usize, ImageError>
```

Trace the zero contour between two adjacent rows into caller storage. Returns the number of segments written. Share one sample column between horizontal tiles and one row between vertical tiles. No heap storage.

- `rows` — Upper then lower finite rows of equal nonzero length. Discard this batch if a nonfinite sample is encountered.
- `origin` — Global XY index of the first upper sample. Keep the entire tile within ±2^52.
- `dst` — Space for two segments per cell, or 2 × (width − 1).

#### `geometry::zero_surface_plane_into`

```rust
pub fn zero_surface_plane_into<T: Scalar>(
    planes: [View<'_, T, 2>; 2],
    origin: Point3<f64>,
    first_cell: usize,
    dst: &mut [Triangle<f64>],
) -> Result<MeshBatch, ImageError>
```

Extract a bounded batch of zero-level triangles between adjacent XY planes. Share one sample at each tile seam and visit each unpadded cell once.

- `planes` — Lower and upper contiguous local YX views of equal shape. Discard this batch if a nonfinite sample is encountered.
- `origin` — Global XYZ index of the first lower sample. Keep both planes inside ±2^52.
- `first_cell` — Start at zero, then resume at `MeshBatch::next_cell` in the same pair until complete.
- `dst` — At least 12 faces. Use only the first `MeshBatch::written`.

## linear_algebra

**Whole images and shared types** · [Streaming and advanced use](#linear-algebra-for-streaming)

- [outer_product3_into](#linear_algebraouter_product3_into) · [pca_into](#linear_algebrapca_into) · [Transform](#linear_algebratransform)

### `linear_algebra::outer_product3_into`

```rust
pub fn outer_product3_into(
    gradient: Vector3<&[f32]>,
    dst: SymmetricMatrix3<&mut [f32]>,
) -> Result<(), ImageError>
```

Form the six independent entries of the outer product of each XYZ gradient with itself.

**Arguments**

- `gradient` — Gradient components in XYZ order, one sample per position.
- `dst` — Six separate writable fields in XX, XY, XZ, YY, YZ, ZZ order.

### `linear_algebra::pca_into`

```rust
pub fn pca_into<T: Copy + Into<f64>>(
    components: &[&[T]],
    (values, rows): (&mut [f64], &mut [f64]),
) -> Result<(), ImageError>
```

Find the principal directions and variances of a complete set of aligned channels.

Use `Pca` instead when samples arrive in batches. This one-call version uses C+C² temporary Float64 elements regardless of the sample count.

- `components` — C ≥ 2 nonempty, equal-length channel slices.
- `(values, rows)` — C descending population variances and C² entries of the corresponding unit directions, one direction per row.

### `linear_algebra::Transform`

```rust
pub trait Transform {
    type Map: Copy;

    // Required method
    fn transform_in_place(&mut self, map: impl Into<Self::Map>);
}
```

Apply a Cartesian affine map to points or a batch of geometric objects. Import this trait to transform a curve, mesh or borrowed slice without allocating.

```rust
use chunkprocessing::{linear_algebra::Transform, Point2};
let mut point = Point2 { x: 2., y: 1. };
point.transform_in_place([[0., -1., 0.], [1., 0., 0.]]);
assert_eq!(point.xy(), [-1., 2.]); // true
```

#### `Transform::Map`

```rust
type Map: Copy
```

The affine map matching the geometry’s dimension.

#### `Transform::transform_in_place`

```rust
fn transform_in_place(&mut self, map: impl Into<Self::Map>)
```

Replace every vertex by its affine image, preserving primitive order. Use finite coordinates and coefficients with representable products and sums. A reflection reverses geometric orientation without reordering vertices.

- `map` — An affine map, augmented rows with translation last, or a matrix for a linear map.

### Linear algebra for streaming

- [Pca](#linear_algebrapca)

#### `linear_algebra::Pca`

```rust
pub struct Pca { /* private fields */ }
```

Running multichannel statistics for principal component analysis.

**Streaming and advanced methods** · [`Pca::solve_with_workspace_into`](#pcasolve_with_workspace_into)

##### `Pca::new`

```rust
pub fn new(c: usize) -> Result<Self, ImageError>
```

Allocate running covariance state for the requested channel count.

**Arguments**

- `c` — Number of aligned component channels.

##### `Pca::update`

```rust
pub fn update<T: Copy + Into<f64>>(
    &mut self,
    components: &[&[T]],
) -> Result<(), ImageError>
```

Update the running covariance statistics with the next set of aligned component slices.

**Arguments**

- `components` — One equally long slice per channel, in the order used to build the model.

##### `Pca::covariance_into`

```rust
pub fn covariance_into(&self, dst: &mut [f64]) -> Result<(), ImageError>
```

Compute the covariance matrix from the accumulated samples and write it in row-major order.

**Arguments**

- `dst` — Square row-major matrix with one row per channel.

##### `Pca::solve_into`

```rust
pub fn solve_into(
    &self,
    (values, rows): (&mut [f64], &mut [f64]),
) -> Result<(), ImageError>
```

Find the principal directions and variances using a temporary square covariance matrix. Variances are in descending order. Each row is the corresponding unit direction.

**Arguments**

- `(values, rows)` — Space for C eigenvalues and C squared row-major eigenvector entries.

##### `Pca::solve_with_workspace_into`

```rust
pub fn solve_with_workspace_into(
    &self,
    scratch: &mut [f64],
    (values, rows): (&mut [f64], &mut [f64]),
) -> Result<(), ImageError>
```

Find the principal directions and their variances from the accumulated covariance matrix. The eigenvalues run from largest to smallest. Row `i` of the output matrix is the unit direction associated with eigenvalue `i`.

**Arguments**

- `scratch` — C squared Float64 elements for the covariance solver.
- `(values, rows)` — Space for C eigenvalues and C squared row-major eigenvector entries.

## median

**Whole images and shared types** · [Streaming and advanced use](#median-for-streaming)

- [median_into](#medianmedian_into) · [median_with_boundary_into](#medianmedian_with_boundary_into)

### `median::median_into`

```rust
pub fn median_into<T: MedianSample, const D: usize>(
    src: View<'_, T, D>,
    radius: usize,
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Filter an image by the median with zero exterior, skipping singleton axes. The call reserves the preferred selection buffer for this shape and radius.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `radius` — Half width in samples. A singleton axis always contributes only its center.
- `dst` — Writable view of the target shape, with one result per output position.

### `median::median_with_boundary_into`

```rust
pub fn median_with_boundary_into<T: MedianSample, const D: usize>(
    src: View<'_, T, D>,
    radius: usize,
    boundary: Boundary<T>,
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Filter an image by the median with the selected boundary rule. The call reserves the preferred selection buffer for this shape and radius.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `radius` — Half width in samples. A singleton axis always contributes only its center.
- `boundary` — Extension rule at a physical image edge. Interior chunk seams require real input samples.
- `dst` — Writable view of the target shape, with one result per output position.

### Median for streaming

Rust infers the sample and output types from your views. When writing a generic filter, use [`T: MedianSample`](#medianmediansample) for the input. If the destination has a separate type parameter, also require [`U: MedianOutput<T>`](#medianmedianoutput).

- [median_output_into](#medianmedian_output_into) · [median_output_windowed_into](#medianmedian_output_windowed_into) · [median_output_with_workspace_into](#medianmedian_output_with_workspace_into) · [median_plane_into](#medianmedian_plane_into)
- [median_preferred_scratch_len](#medianmedian_preferred_scratch_len) · [median_scratch_len](#medianmedian_scratch_len) · [median_scratch_len_for](#medianmedian_scratch_len_for) · [median_windowed_into](#medianmedian_windowed_into)
- [median_with_boundary_windowed_into](#medianmedian_with_boundary_windowed_into) · [median_with_boundary_with_workspace_into](#medianmedian_with_boundary_with_workspace_into) · [median_with_workspace_into](#medianmedian_with_workspace_into) · [MedianOutput](#medianmedianoutput)
- [MedianSample](#medianmediansample)

#### `median::median_output_into`

```rust
pub fn median_output_into<T: MedianSample, U: MedianOutput<T>, const D: usize>(
    src: View<'_, T, D>,
    radius: usize,
    boundary: Boundary<T>,
    dst: ViewMut<'_, U, D>,
) -> Result<(), ImageError>
```

Select each median in the input type and convert once at the final write. The call reserves the preferred selection buffer for this shape and radius.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `radius` — Half width in samples. A singleton axis always contributes only its center.
- `boundary` — Extension rule at a physical image edge. Interior chunk seams require real input samples.
- `dst` — Writable view of the target shape, with one result per output position.

#### `median::median_output_windowed_into`

```rust
pub fn median_output_windowed_into<T: MedianSample, U: MedianOutput<T>>(
    src: Window<'_, T, 3>,
    radius: usize,
    boundary: Boundary<T>,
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

#### `median::median_output_with_workspace_into`

```rust
pub fn median_output_with_workspace_into<T: MedianSample, U: MedianOutput<T>, const D: usize>(
    src: View<'_, T, D>,
    radius: usize,
    boundary: Boundary<T>,
    work: &mut [T],
    dst: ViewMut<'_, U, D>,
) -> Result<(), ImageError>
```

Select each median in the input type and convert it once to the output type. Size scratch in input elements.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `radius` — Half width in samples. A singleton axis always contributes only its center.
- `boundary` — Extension rule at a physical image edge. Interior chunk seams require real input samples.
- `work` — Selection buffer of at least `median_scratch_len_for(shape, radius)?` input elements. A larger preferred buffer may enable histogram selection.
- `dst` — Writable view of the target shape, with one result per output position.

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

#### `median::median_preferred_scratch_len`

```rust
pub fn median_preferred_scratch_len<T: MedianSample>(
    shape: impl Into<Shape<3>>,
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
median::median_with_workspace_into(input, 2, &mut work, output)?;
assert_eq!((dst[62], dst[0]), (62, 0)); // true
```

#### `median::median_scratch_len`

```rust
pub fn median_scratch_len(radius: usize) -> Result<usize, ImageError>
```

Return a conservative median scratch length for a full cube when the image shape is unknown.

**Arguments**

- `radius` — Half width along each of three axes, assuming none are singleton.

#### `median::median_scratch_len_for`

```rust
pub fn median_scratch_len_for<const D: usize>(
    shape: Shape<D>,
    radius: usize,
) -> Result<usize, ImageError>
```

Return the minimum median scratch length in input elements, `(2 * radius + 1)^k`, where `k` counts logical axes longer than one. Use the full image shape even when writing a single plane. See `median_preferred_scratch_len`.

**Arguments**

- `shape` — Logical image dimensions in array order, fastest axis last.
- `radius` — Half width in samples. A singleton axis always contributes only its center.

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
    boundary: Boundary<T>,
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

#### `median::median_with_boundary_with_workspace_into`

```rust
pub fn median_with_boundary_with_workspace_into<T: MedianSample, const D: usize>(
    src: View<'_, T, D>,
    radius: usize,
    boundary: Boundary<T>,
    work: &mut [T],
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Filter the image by the exact neighborhood median using the chosen boundary rule and caller-provided scratch.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `radius` — Half width in samples. A singleton axis always contributes only its center.
- `boundary` — Extension rule at a physical image edge. Interior chunk seams require real input samples.
- `work` — Selection buffer of at least `median_scratch_len_for(shape, radius)?` input elements. A larger preferred buffer may enable histogram selection.
- `dst` — Writable view of the target shape, with one result per output position.

#### `median::median_with_workspace_into`

```rust
pub fn median_with_workspace_into<T: MedianSample, const D: usize>(
    src: View<'_, T, D>,
    radius: usize,
    work: &mut [T],
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Replace each sample with the median of its neighborhood, using zero outside the image and skipping singleton axes.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `radius` — Half width in samples. A singleton axis always contributes only its center.
- `work` — Selection buffer of at least `median_scratch_len_for(shape, radius)?` input elements. A larger preferred buffer may enable histogram selection.
- `dst` — Writable view of the target shape, with one result per output position.

#### `median::MedianOutput`

```rust
pub trait MedianOutput<T>: Sized {
    // Required methods
    fn store(v: T) -> Self;
    fn identity(src: &[T], dst: &mut [Self]);
}
```

Convert the selected vote only. Identity preserves mask canonicalization.

##### `MedianOutput::store`

```rust
fn store(v: T) -> Self
```

Convert the selected vote to destination precision.

##### `MedianOutput::identity`

```rust
fn identity(src: &[T], dst: &mut [Self])
```

Write the radius-zero result, converting each selected sample once.

#### `median::MedianSample`

```rust
pub trait MedianSample: Copy + Default {
    // Required method
    fn select_middle(cube: &mut [Self]) -> Self;

    // Provided method
    fn copy_identity(src: &[Self], dst: &mut [Self]) { ... }
}
```

A zero default and an in-place order statistic for a nonempty odd cube. Floating-point samples use total order, including signed zeros and NaNs.

##### `MedianSample::select_middle`

```rust
fn select_middle(cube: &mut [Self]) -> Self
```

Partition the votes in place and return the middle order statistic.

##### `MedianSample::copy_identity`

```rust
fn copy_identity(src: &[Self], dst: &mut [Self])
```

Copy a radius-zero result into a same-type destination.

## morphology

**Whole images and shared types** · [Streaming and advanced use](#morphology-for-streaming)

- [Ball](#morphologyball) · [bounding_boxes_into](#morphologybounding_boxes_into) · [connected_components_into](#morphologyconnected_components_into) · [edt_into](#morphologyedt_into)
- [fill_holes](#morphologyfill_holes) · [GreySample](#morphologygreysample) · [Label](#morphologylabel) · [label_into](#morphologylabel_into)
- [maximum_into](#morphologymaximum_into) · [minimum_into](#morphologyminimum_into) · [Rectangle](#morphologyrectangle) · [remove_small_objects](#morphologyremove_small_objects)
- [signed_distance_into](#morphologysigned_distance_into)

### `morphology::Ball`

```rust
pub struct Ball { /* private fields */ }
```

A filled ball that defines the neighborhood for dilation and erosion. A YX image uses a disk. A ZYX volume uses a ball even at depth one. Samples outside the image count as zero. You can reuse the same ball across pixel types.

Use `ball.xy()` to filter each plane of a volume as a separate 2D image. The exact ball becomes a disk of the same radius. For example, dilating a single bright voxel with a radius of one reaches its four immediate neighbors in the same plane. The 3D ball also reaches the voxels directly above and below it.

```rust
use chunkprocessing::{Shape, Ball, View, ViewMut};
let ball = Ball::new(1)?;
let shape = Shape::new([3, 3, 3])?;
let mut pixels = [0u8; 27];
pixels[13] = 1; // Center of the middle plane.
let src = View::new(&pixels, shape)?;
let mut out = [0; 27];
ball.xy().dilate(src, ViewMut::new(&mut out, shape)?)?;
assert_eq!(out[..9], [0; 9]); // true
assert_eq!(out[9..18], [0, 1, 0, 1, 1, 1, 0, 1, 0]); // true
assert_eq!(out[18..], [0; 9]); // true

ball.dilate(src, ViewMut::new(&mut out, shape)?)?;
assert_eq!([out[4], out[13], out[22]], [1, 1, 1]); // true
```

**Streaming and advanced methods** · [`Ball::decompose`](#balldecompose) · [`Ball::passes`](#ballpasses) · [`Ball::branches`](#ballbranches) · [`Ball::packed_workspace_len`](#ballpacked_workspace_len) · [`Ball::apply_packed`](#ballapply_packed) · [`Ball::apply_packed_with_workspace`](#ballapply_packed_with_workspace) · [`Ball::apply`](#ballapply) · [`Ball::required_workspace`](#ballrequired_workspace) · [`Ball::apply_with_workspace`](#ballapply_with_workspace)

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

Return a structuring element that reads only the current XY plane.

Pass the entire volume as usual. Each output plane depends only on the input at the same Z index. Zero exterior applies at the X and Y edges. This also lets you erode a single-plane image without treating the missing planes above and below it as background.

For `ball.approximate()`, each directional line is projected onto the XY plane. Lines parallel to Z are omitted.

#### `Ball::minimum`

```rust
pub fn minimum<T: GreySample, const D: usize>(
    &self,
    src: View<'_, T, D>,
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Replace each sample with the lowest value in its neighborhood.

For pooled storage use `Self::apply_with_workspace` with `Operation::Minimum`.

**Arguments**

- `src` — Complete image in ZYX order.
- `dst` — Writable image with the same shape as `src`.

#### `Ball::maximum`

```rust
pub fn maximum<T: GreySample, const D: usize>(
    &self,
    src: View<'_, T, D>,
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Replace each sample with the highest value in its neighborhood.

For pooled storage use `Self::apply_with_workspace` with `Operation::Maximum`.

**Arguments**

- `src` — Complete image in ZYX order.
- `dst` — Writable image with the same shape as `src`.

#### `Ball::erode`

```rust
pub fn erode<T: GreySample, const D: usize>(
    &self,
    src: View<'_, T, D>,
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Shrink bright regions by taking the minimum over the structuring element.

For pooled storage use `Self::apply_with_workspace` with `Operation::Minimum`.

**Arguments**

- `src` — Complete image in ZYX order.
- `dst` — Writable image with the same shape as `src`.

#### `Ball::dilate`

```rust
pub fn dilate<T: GreySample, const D: usize>(
    &self,
    src: View<'_, T, D>,
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Expand bright regions by taking the maximum over the reflected structuring element.

For pooled storage use `Self::apply_with_workspace` with `Operation::Dilation`.

**Arguments**

- `src` — Complete image in ZYX order.
- `dst` — Writable image with the same shape as `src`.

#### `Ball::open`

```rust
pub fn open<T: GreySample, const D: usize>(
    &self,
    src: View<'_, T, D>,
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Remove small bright features by eroding the image and then dilating it.

For pooled storage use `Self::apply_with_workspace` with `Operation::Opening`.

**Arguments**

- `src` — Complete image in ZYX order.
- `dst` — Writable image with the same shape as `src`.

#### `Ball::close`

```rust
pub fn close<T: GreySample, const D: usize>(
    &self,
    src: View<'_, T, D>,
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Fill small dark gaps by dilating the image and then eroding it.

For pooled storage use `Self::apply_with_workspace` with `Operation::Closing`.

**Arguments**

- `src` — Complete image in ZYX order.
- `dst` — Writable image with the same shape as `src`.

#### `Ball::white_tophat`

```rust
pub fn white_tophat<T: GreySample, const D: usize>(
    &self,
    src: View<'_, T, D>,
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Isolate small bright features by subtracting the opening from the input.

For pooled storage use `Self::apply_with_workspace` with `Operation::WhiteTophat`.

**Arguments**

- `src` — Complete image in ZYX order.
- `dst` — Writable image with the same shape as `src`.

#### `Ball::black_tophat`

```rust
pub fn black_tophat<T: GreySample, const D: usize>(
    &self,
    src: View<'_, T, D>,
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Isolate small dark features by subtracting the input from the closing.

For pooled storage use `Self::apply_with_workspace` with `Operation::BlackTophat`.

**Arguments**

- `src` — Complete image in ZYX order.
- `dst` — Writable image with the same shape as `src`.

### `morphology::bounding_boxes_into`

```rust
pub fn bounding_boxes_into<L: Copy + TryInto<usize>, const D: usize>(
    labels: View<'_, L, D>,
    starts: &mut [[usize; D]],
    stops: &mut [[usize; D]],
    present: &mut [u8],
) -> Result<(), ImageError>
```

Find the smallest axis-aligned box containing every sample of each positive label.

Coordinates follow the input axes, such as YX for a plane and ZYX for a volume. Rust infers the number of axes (one through four) from the view and output rows. Singleton axes are preserved.

- `labels` — Contiguous, zero-origin image. Ignore nonpositive labels and labels larger than the number of requested rows.
- `starts` — Inclusive lower coordinates for label `i + 1` in row `i`.
- `stops` — Exclusive upper coordinates in the same order.
- `present` — One byte per row. An observed label sets it to one. Missing labels leave zero in all three tables.

```rust
use chunkprocessing::{morphology::bounding_boxes_into, Shape, View};
let labels = View::new(&[0, 0, 1, 0, 1, 1], Shape::new([2, 3])?)?;
let mut starts = [[0; 2]];
let mut stops = [[0; 2]];
let mut present = [0];
bounding_boxes_into(labels, &mut starts, &mut stops, &mut present)?;
assert_eq!(starts, [[0, 1]]); // true
assert_eq!(stops, [[2, 3]]); // true
assert_eq!(present, [1]); // true
```

### `morphology::connected_components_into`

```rust
pub fn connected_components_into<const D: usize>(
    src: View<'_, u8, D>,
    dst: ViewMut<'_, u32, D>,
) -> Result<u32, ImageError>
```

Count and label foreground components with four neighbors in 2D and six in 3D. The temporary parent table holds ceil(N/2) + 1 UInt32 entries for N pixels.

**Arguments**

- `src` — Complete mask. Zero is background and nonzero is foreground.
- `dst` — Writable view of the target shape, with one result per output position.

```rust
use chunkprocessing::{Shape, morphology, View, ViewMut};
let shape = Shape::new([1, 2, 2])?;
let src = View::new(&[1, 0, 0, 1], shape)?;
let mut labels = [0; 4];
let n = morphology::connected_components_into(src, ViewMut::new(&mut labels,shape)?)?;
assert_eq!((n,labels),(2,[1,0,0,2])); // true
```

### `morphology::edt_into`

```rust
pub fn edt_into<T: OrderedSample, const D: usize>(
    src: View<'_, T, D>,
    dst: ViewMut<'_, f64, D>,
) -> Result<(), ImageError>
```

Compute the Euclidean distance to the nearest zero sample on a unit grid. Use contiguous, zero-origin views. If every sample is foreground, distances are measured from YX `(-1, 0)` or ZYX `(-1, 0, 0)`. One temporary line holds three Float64 values per position along the longest axis.

**Arguments**

- `src` — Complete mask. Zero is background and nonzero is foreground.
- `dst` — Distance to the nearest zero sample, in pixels, for each input position.

```rust
use chunkprocessing::{Shape, morphology::edt_into, View, ViewMut};
let dims = Shape::new([1, 2, 3])?;
let mask = View::new(&[0u8, 1, 1, 1, 1, 1], dims)?;
let mut distances = [0.; 6];
edt_into(mask, ViewMut::new(&mut distances, dims)?)?;
assert_eq!(distances, [0., 1., 2., 1., 2f64.sqrt(), 5f64.sqrt()]); // true
```

### `morphology::fill_holes`

```rust
pub fn fill_holes<const D: usize>(
    src: View<'_, u8, D>,
    limit: u32,
    value: u8,
    dst: ViewMut<'_, u8, D>,
) -> Result<(), ImageError>
```

Fill connected regions of zeros containing at most `limit` samples. On a YX image the border closes each four-connected region. A region touching an edge or corner qualifies, even if it covers the entire image. Only pixels inside the image count toward the limit.

In a ZYX volume a six-connected region touching any outer face stays zero. This includes every voxel when the volume has a singleton axis.

The call reserves one UInt32 label per sample plus parent and size tables. Use `fill_holes_with_workspace_into` to reuse these buffers.

- `src` — Complete YX or ZYX mask.
- `limit` — Inclusive size cutoff from zero through `i32::MAX`.
- `value` — Nonzero byte written into each selected hole.
- `dst` — Matching contiguous output mask.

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
pub fn label_into<T: OrderedSample, L: Label, const D: usize>(
    src: View<'_, T, D>,
    connectivity: u8,
    dst: ViewMut<'_, L, D>,
) -> Result<usize, ImageError>
```

Label nonzero samples with the requested connectivity and return the component count. The temporary parent table holds ceil(N/2) + 1 entries of the output type.

**Arguments**

- `src` — Complete mask. Zero is background and nonzero is foreground.
- `connectivity` — In 2D, 1 or 2 selects four or eight neighbors. In 3D, 1, 2 or 3 selects 6, 18 or 26 neighbors.
- `dst` — Writable view of the target shape, with one result per output position.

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

### `morphology::Rectangle`

```rust
pub struct Rectangle<T, const D: usize = 3> {
    pub size: [usize; D],
    pub anchor: [usize; D],
    pub boundary: Boundary<T>,
}
```

A full rectangular footprint. The views supply the image dimensions. The anchor is the position of the current pixel inside the footprint. Dilation reverses the offsets, while maximum uses them directly.

```rust
use chunkprocessing::{Shape, morphology::Rectangle, Boundary, View, ViewMut};
let rect = Rectangle {
    size: [1, 1, 2], anchor: [0; 3], boundary: Boundary::<u16>::Nearest,
};
let shape = Shape::new([1, 1, 4])?;
let src = View::new(&[2, 7, 1, 5], shape)?;
let mut out = [0; 4];
rect.dilate(src, ViewMut::new(&mut out, shape)?)?;
assert_eq!(out, [2, 7, 7, 5]); // true
```

- `size` — Positive widths of the rectangle in YX or ZYX order.
- `anchor` — Zero-based position of the center vote along each axis.
- `boundary` — Border rule at the physical domain.

**Streaming and advanced methods** · [`Rectangle::apply`](#rectangleapply) · [`Rectangle::required_workspace`](#rectanglerequired_workspace) · [`Rectangle::apply_with_workspace`](#rectangleapply_with_workspace) · [`Rectangle::rank`](#rectanglerank) · [`Rectangle::rank_with_workspace`](#rectanglerank_with_workspace) · [`Rectangle::apply_ordered`](#rectangleapply_ordered) · [`Rectangle::apply_ordered_with_workspace`](#rectangleapply_ordered_with_workspace)

#### `Rectangle::minimum`

```rust
pub fn minimum(
    &self,
    src: View<'_, T, D>,
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Replace each sample with the lowest value in its neighborhood.

For pooled storage use `Self::apply_with_workspace` with `Operation::Minimum`.

**Arguments**

- `src` — Complete image in ZYX order.
- `dst` — Writable image with the same shape as `src`.

#### `Rectangle::maximum`

```rust
pub fn maximum(
    &self,
    src: View<'_, T, D>,
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Replace each sample with the highest value in its neighborhood.

For pooled storage use `Self::apply_with_workspace` with `Operation::Maximum`.

**Arguments**

- `src` — Complete image in ZYX order.
- `dst` — Writable image with the same shape as `src`.

#### `Rectangle::erode`

```rust
pub fn erode(
    &self,
    src: View<'_, T, D>,
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Shrink bright regions by taking the minimum over the structuring element.

For pooled storage use `Self::apply_with_workspace` with `Operation::Minimum`.

**Arguments**

- `src` — Complete image in ZYX order.
- `dst` — Writable image with the same shape as `src`.

#### `Rectangle::dilate`

```rust
pub fn dilate(
    &self,
    src: View<'_, T, D>,
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Expand bright regions by taking the maximum over the reflected structuring element.

For pooled storage use `Self::apply_with_workspace` with `Operation::Dilation`.

**Arguments**

- `src` — Complete image in ZYX order.
- `dst` — Writable image with the same shape as `src`.

#### `Rectangle::open`

```rust
pub fn open(
    &self,
    src: View<'_, T, D>,
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Remove small bright features by eroding the image and then dilating it.

For pooled storage use `Self::apply_with_workspace` with `Operation::Opening`.

**Arguments**

- `src` — Complete image in ZYX order.
- `dst` — Writable image with the same shape as `src`.

#### `Rectangle::close`

```rust
pub fn close(
    &self,
    src: View<'_, T, D>,
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Fill small dark gaps by dilating the image and then eroding it.

For pooled storage use `Self::apply_with_workspace` with `Operation::Closing`.

**Arguments**

- `src` — Complete image in ZYX order.
- `dst` — Writable image with the same shape as `src`.

#### `Rectangle::white_tophat`

```rust
pub fn white_tophat(
    &self,
    src: View<'_, T, D>,
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Isolate small bright features by subtracting the opening from the input.

For pooled storage use `Self::apply_with_workspace` with `Operation::WhiteTophat`.

**Arguments**

- `src` — Complete image in ZYX order.
- `dst` — Writable image with the same shape as `src`.

#### `Rectangle::black_tophat`

```rust
pub fn black_tophat(
    &self,
    src: View<'_, T, D>,
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Isolate small dark features by subtracting the input from the closing.

For pooled storage use `Self::apply_with_workspace` with `Operation::BlackTophat`.

**Arguments**

- `src` — Complete image in ZYX order.
- `dst` — Writable image with the same shape as `src`.

### `morphology::remove_small_objects`

```rust
pub fn remove_small_objects<const D: usize>(
    src: View<'_, u8, D>,
    limit: u32,
    dst: ViewMut<'_, u8, D>,
) -> Result<(), ImageError>
```

Remove foreground objects containing at most `limit` samples. Use four neighbors on a plane and six in a volume. All nonzero bytes count as foreground. Larger objects keep their original values. The call reserves one UInt32 label per sample plus parent and size tables. Use `remove_small_objects_with_workspace_into` to reuse these buffers.

- `src` — Complete YX or ZYX mask.
- `limit` — Inclusive size cutoff from zero through `i32::MAX`.
- `dst` — Matching contiguous output mask.

### `morphology::signed_distance_into`

```rust
pub fn signed_distance_into<const D: usize>(
    src: View<'_, u8, D>,
    radius: usize,
    dst: ViewMut<'_, f32, D>,
) -> Result<(), ImageError>
```

Compute signed distances within the specified band. Reserve one Float64 field and a line for the complete image. A YX image uses only samples inside the image. A ZYX volume also counts both planes immediately beyond the physical Z faces as background. A missing opposite class within the band gives NaN.

**Arguments**

- `src` — Complete mask. Zero is background and nonzero is foreground.
- `radius` — Positive band radius. Distances at or beyond this cutoff become NaN.
- `dst` — Signed distances in pixels. Foreground is negative and background is positive.

### Morphology for streaming

- [Ball::apply](#ballapply) · [Ball::apply_packed](#ballapply_packed) · [Ball::apply_packed_with_workspace](#ballapply_packed_with_workspace) · [Ball::apply_with_workspace](#ballapply_with_workspace)
- [Ball::branches](#ballbranches) · [Ball::decompose](#balldecompose) · [Ball::packed_workspace_len](#ballpacked_workspace_len) · [Ball::passes](#ballpasses)
- [Ball::required_workspace](#ballrequired_workspace) · [BallPass](#morphologyballpass) · [BinaryDifference](#morphologybinarydifference) · [BinaryFilter](#morphologybinaryfilter)
- [BinaryOp](#morphologybinaryop) · [compact_labels](#morphologycompact_labels) · [connected_components_windowed_into](#morphologyconnected_components_windowed_into) · [connected_components_with_workspace_into](#morphologyconnected_components_with_workspace_into)
- [distance_input_range](#morphologydistance_input_range) · [distance_scratch_for](#morphologydistance_scratch_for) · [DistancePlanes](#morphologydistanceplanes) · [DistanceWorkspace](#morphologydistanceworkspace)
- [edt_with_workspace_into](#morphologyedt_with_workspace_into) · [extrema_output_into](#morphologyextrema_output_into) · [extrema_output_windowed_into](#morphologyextrema_output_windowed_into) · [fill_holes_windowed_into](#morphologyfill_holes_windowed_into)
- [fill_holes_with_workspace_into](#morphologyfill_holes_with_workspace_into) · [label_plane_into](#morphologylabel_plane_into) · [label_windowed_into](#morphologylabel_windowed_into) · [label_with_workspace_into](#morphologylabel_with_workspace_into)
- [label_workspace_len](#morphologylabel_workspace_len) · [LabelScan](#morphologylabelscan) · [maximum_windowed_into](#morphologymaximum_windowed_into) · [merge_label_faces](#morphologymerge_label_faces)
- [minimum_windowed_into](#morphologyminimum_windowed_into) · [Neighborhood](#morphologyneighborhood) · [Operation](#morphologyoperation) · [Propagate](#morphologypropagate)
- [Rectangle::apply](#rectangleapply) · [Rectangle::apply_ordered](#rectangleapply_ordered) · [Rectangle::apply_ordered_with_workspace](#rectangleapply_ordered_with_workspace) · [Rectangle::apply_with_workspace](#rectangleapply_with_workspace)
- [Rectangle::rank](#rectanglerank) · [Rectangle::rank_with_workspace](#rectanglerank_with_workspace) · [Rectangle::required_workspace](#rectanglerequired_workspace) · [remap_labels](#morphologyremap_labels)
- [remove_small_objects_windowed_into](#morphologyremove_small_objects_windowed_into) · [remove_small_objects_with_workspace_into](#morphologyremove_small_objects_with_workspace_into) · [signed_distance_planes_into](#morphologysigned_distance_planes_into) · [signed_distance_slab_into](#morphologysigned_distance_slab_into)
- [signed_distance_windowed_into](#morphologysigned_distance_windowed_into) · [signed_distance_with_workspace_into](#morphologysigned_distance_with_workspace_into) · [slab_parent_len](#morphologyslab_parent_len)

#### `Ball::apply`

```rust
pub fn apply<T: GreySample, const D: usize>(
    &self,
    src: View<'_, T, D>,
    op: Operation,
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Filter the whole image, reserving only the scratch required by this operation. Multipass filters may need up to one temporary volume.

**Arguments**

- `src` — Complete image in ZYX order.
- `op` — Rank or morphological operation.
- `dst` — Writable image with the same shape as `src`.

#### `Ball::apply_packed`

```rust
pub fn apply_packed<const D: usize>(
    self,
    src: BinaryView<'_, D>,
    filter: BinaryFilter,
    dst: BinaryViewMut<'_, D>,
) -> Result<(), ImageError>
```

Filter a packed mask, reserving at most one temporary packed image.

**Arguments**

- `src` — Packed UInt64 rows with low X in the low bits and zero high padding.
- `filter` — Binary operation, including the order of its erosion and dilation passes.
- `dst` — Packed image with the same logical shape as `src`.

#### `Ball::apply_packed_with_workspace`

```rust
pub fn apply_packed_with_workspace<const D: usize>(
    self,
    src: BinaryView<'_, D>,
    filter: BinaryFilter,
    scratch: &mut [u64],
    dst: BinaryViewMut<'_, D>,
) -> Result<(), ImageError>
```

Filter a packed binary image with this ball without expanding it to a byte mask. Both views must use packed `u64` storage and agree on every pixel extent. Mismatched layouts return `ImageError::Layout` and insufficient scratch returns `ImageError::Workspace` before any writes. For streaming use `Self::passes` and `BallPass::apply`.

**Arguments**

- `src` — Packed UInt64 rows with low X in the low bits and zero high padding.
- `filter` — Binary operation, including the order of its erosion and dilation passes.
- `scratch` — Separate `u64` buffer sized by `Self::packed_workspace_len`. Identity needs no scratch.
- `dst` — Packed image with the same logical shape as `src`.

#### `Ball::apply_with_workspace`

```rust
pub fn apply_with_workspace<T: GreySample, const D: usize>(
    &self,
    src: View<'_, T, D>,
    op: Operation,
    work: &mut [T],
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Apply the selected morphological filter to a dense volume using this ball and zero exterior at every pass. Maximum uses the erosion offsets. Dilation reflects them.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `op` — Requested rank or morphology operation.
- `work` — Exclusive element storage sized by required_workspace for this operation and shape. Reuse after the call returns.
- `dst` — Writable view of the target shape, with one result per output position.

#### `Ball::branches`

```rust
pub fn branches(
    self,
    op: BinaryDifference,
) -> (Option<BinaryFilter>, Option<BinaryFilter>, Self)
```

Plan a binary difference by returning the left filter, right filter and ball.

Apply both filters to the original mask using the returned ball. Use the original mask unchanged wherever the filter is `None`. Combine the results with `Logic::Difference` to keep pixels in the left mask that are absent from the right. `BinaryDifference::Contour` uses radius one and preserves the selected axes and algorithm.

```rust
use chunkprocessing::{Ball, BinaryDifference, BinaryFilter};
let ball = Ball::new(2)?;
let (left, right, support) = ball.branches(BinaryDifference::Gradient);
assert_eq!(left, Some(BinaryFilter::Dilate)); // true
assert_eq!(right, Some(BinaryFilter::Erode)); // true
assert_eq!(support, ball); // true
```

**Arguments**

- `op` — Choose a white or black top hat, a morphological gradient or a contour.

#### `Ball::decompose`

```rust
pub fn decompose(self) -> impl DoubleEndedIterator<Item = BallPass>
```

Iterate over the elements that compose this ball in dilation order. Use `Self::passes` for a filter.

#### `Ball::packed_workspace_len`

```rust
pub fn packed_workspace_len<const D: usize>(
    self,
    filter: BinaryFilter,
    shape: Shape<D>,
) -> Result<usize, ImageError>
```

Return the number of `u64` scratch elements needed to filter a packed mask with `Self::apply_packed`.

**Arguments**

- `filter` — Binary operation, including the order of its erosion and dilation passes.
- `shape` — Logical image dimensions in array order, fastest axis last.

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

#### `Ball::required_workspace`

```rust
pub fn required_workspace<const D: usize>(
    &self,
    op: Operation,
    shape: Shape<D>,
) -> Result<usize, ImageError>
```

Return the number of scratch elements needed to filter an image with this ball. Multiple passes alternate between the destination and one borrowed work volume.

**Arguments**

- `op` — Requested rank or morphology operation.
- `shape` — Logical image dimensions in array order, fastest axis last.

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

#### `morphology::BinaryDifference`

```rust
pub enum BinaryDifference {
    WhiteTopHat,
    BlackTopHat,
    Gradient,
    Contour,
}
```

A morphological filter that keeps foreground pixels present in the first mask and absent from the second. Use `Ball::branches` to obtain both filters.

- `WhiteTopHat` — Original foreground minus its opening.
- `BlackTopHat` — Closing minus the original foreground.
- `Gradient` — Dilation minus erosion.
- `Contour` — Inner contour of the foreground, obtained by subtracting its radius-one erosion.

#### `morphology::BinaryFilter`

```rust
pub enum BinaryFilter {
    Dilate,
    Erode,
    Open,
    Close,
}
```

Choose the complete filter to apply to a binary mask. Use `Ball::apply_packed` to run it on a packed volume or `Ball::passes` to schedule individual passes.

- `Dilate` — Expand the foreground using the ball.
- `Erode` — Shrink the foreground using the ball.
- `Open` — Erode then dilate.
- `Close` — Dilate then erode.

#### `morphology::BinaryOp`

```rust
pub enum BinaryOp {
    Dilate,
    Erode,
}
```

The operation to perform in one `BallPass`. `Ball::passes` pairs each pass with the dilation or erosion required at that stage of the filter.

- `Dilate` — Expand the foreground using this pass’s neighborhood.
- `Erode` — Shrink the foreground using this pass’s neighborhood.

#### `morphology::compact_labels`

```rust
pub fn compact_labels<L: Label>(parents: &mut [L]) -> Result<usize, ImageError>
```

Assign consecutive identifiers to connected components by compacting the active parent table in place, including the background entry. Return the object count. The resulting map numbers roots by first occurrence. Never use a compacted table for further scans or joins.

**Arguments**

- `parents` — Mutable union-find table with entry zero reserved for background.

#### `morphology::connected_components_windowed_into`

```rust
pub fn connected_components_windowed_into<const D: usize>(
    src: Window<'_, u8, D>,
    parents: &mut [u32],
    dst: ViewMut<'_, u32, D>,
) -> Result<u32, ImageError>
```

Label four-connected pixels or six-connected voxels across a complete borrowed domain.

**Arguments**

- `src` — Complete logical domain. All owners must be present.
- `parents` — Mutable table with `label_workspace_len(shape)?` entries including background.
- `dst` — Contiguous, zero-origin labels covering the complete domain. Zero is background.

#### `morphology::connected_components_with_workspace_into`

```rust
pub fn connected_components_with_workspace_into<const D: usize>(
    src: View<'_, u8, D>,
    parents: &mut [u32],
    dst: ViewMut<'_, u32, D>,
) -> Result<u32, ImageError>
```

Label four-connected pixels or six-connected voxels with a reusable parent table.

**Arguments**

- `src` — Complete mask. Zero is background and nonzero is foreground.
- `parents` — Mutable table with `label_workspace_len(shape)?` entries including background.
- `dst` — Writable view of the target shape, with one result per output position.

#### `morphology::distance_input_range`

```rust
pub fn distance_input_range<const D: usize>(
    domain: Shape<D>,
    first: u64,
    count: usize,
    radius: usize,
) -> Result<Range<u64>, ImageError>
```

Return the half-open input range for signed distances along the first array axis. The range covers full rows in 2D or full XY planes in 3D, clipped at both ends.

**Arguments**

- `domain` — Full physical image shape, including parts outside the borrowed region.
- `first` — Global index of the first output row or plane.
- `count` — Number of consecutive output rows or planes.
- `radius` — Positive band radius. Distances at or beyond this cutoff become NaN.

#### `morphology::distance_scratch_for`

```rust
pub fn distance_scratch_for<const D: usize>(
    domain: Shape<D>,
    max_output_depth: usize,
    radius: usize,
) -> Result<(usize, usize), ImageError>
```

Return the maximum lengths of the field and envelope buffers needed for signed distance calculations, both in f64 elements.

**Arguments**

- `domain` — Full physical image shape, including parts outside the borrowed region.
- `max_output_depth` — Maximum rows per call for YX or planes per call for ZYX.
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

#### `morphology::DistanceWorkspace`

```rust
pub struct DistanceWorkspace<const D: usize = 3> { /* private fields */ }
```

Reusable storage for banded signed distances on row strips or XY slabs.

**Streaming and advanced methods** · [`DistanceWorkspace::signed_windowed_into`](#distanceworkspacesigned_windowed_into)

##### `DistanceWorkspace::new`

```rust
pub fn new(
    domain: Shape<D>,
    max_output_depth: usize,
    radius: usize,
) -> Result<Self, ImageError>
```

Reserve banded-distance storage for the largest output strip or slab.

**Arguments**

- `domain` — Full physical image shape, including parts outside the borrowed region.
- `max_output_depth` — Maximum rows per call for YX or planes per call for ZYX.
- `radius` — Positive band radius. Distances at or beyond this cutoff become NaN.

##### `DistanceWorkspace::signed_into`

```rust
pub fn signed_into(
    &mut self,
    src: View<'_, u8, D>,
    dst: ViewMut<'_, f32, D>,
) -> Result<(), ImageError>
```

Compute a whole signed distance field within the reserved output depth.

**Arguments**

- `src` — Complete mask. Zero is background and nonzero is foreground.
- `dst` — Writable view of the target shape, with one result per output position.

##### `DistanceWorkspace::signed_windowed_into`

```rust
pub fn signed_windowed_into(
    &mut self,
    src: Window<'_, u8, D>,
    dst: ViewMut<'_, f32, D>,
) -> Result<(), ImageError>
```

Compute signed distances in full-width rows or full XY planes with the reserved scratch.

**Arguments**

- `src` — Logical source with all interior neighbors required for the destination region.
- `dst` — Output view defining the requested global region.

#### `morphology::edt_with_workspace_into`

```rust
pub fn edt_with_workspace_into<T: OrderedSample, const D: usize>(
    src: View<'_, T, D>,
    line: &mut [[f64; 3]],
    dst: ViewMut<'_, f64, D>,
) -> Result<(), ImageError>
```

Write the Euclidean distance to the nearest zero on a unit grid.

Both views must be contiguous, start at the origin and have equal YX or ZYX extents. Supply one scratch triple per sample of the longest axis. All axis passes reuse the destination. If every sample is foreground, distances are measured from YX `(-1, 0)` or ZYX `(-1, 0, 0)`.

**Arguments**

- `src` — Complete mask. Zero is background and nonzero is foreground.
- `line` — One writable Float64 triple per position along the longest axis.
- `dst` — Distance to the nearest zero sample, in pixels, for each input position.

#### `morphology::extrema_output_into`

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

#### `morphology::fill_holes_windowed_into`

```rust
pub fn fill_holes_windowed_into<const D: usize>(
    src: Window<'_, u8, D>,
    limit: u32,
    value: u8,
    labels: &mut [u32],
    parents: &mut [u32],
    sizes: &mut [u64],
    dst: &mut [u8],
) -> Result<(), ImageError>
```

Perform `fill_holes` across borrowed chunks of one image.

- `src` — Window covering the complete YX or ZYX mask. Chunk seams do not close regions.
- `limit` — Inclusive size cutoff from zero through `i32::MAX`.
- `value` — Nonzero byte written into each selected hole.
- `labels` — One label per sample.
- `parents`, `sizes` — At least `label_workspace_len` entries each.
- `dst` — One byte per sample in contiguous YX or ZYX order.

#### `morphology::fill_holes_with_workspace_into`

```rust
pub fn fill_holes_with_workspace_into<const D: usize>(
    src: View<'_, u8, D>,
    limit: u32,
    value: u8,
    labels: &mut [u32],
    parents: &mut [u32],
    sizes: &mut [u64],
    dst: ViewMut<'_, u8, D>,
) -> Result<(), ImageError>
```

Perform `fill_holes` with caller-owned workspace.

- `src` — Complete YX or ZYX mask.
- `limit` — Inclusive size cutoff from zero through `i32::MAX`.
- `value` — Nonzero byte written into each selected hole.
- `labels` — One label per sample.
- `parents`, `sizes` — At least `label_workspace_len` entries each.
- `dst` — Matching contiguous output mask.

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
pub fn label_windowed_into<T: OrderedSample, L: Label, const D: usize>(
    src: Window<'_, T, D>,
    connectivity: u8,
    parents: &mut [L],
    dst: ViewMut<'_, L, D>,
) -> Result<usize, ImageError>
```

Label foreground components across chunk boundaries with the chosen connectivity. Supply the entire domain, a parent table and a contiguous, zero-origin output view. The window may span multiple independent owners.

**Arguments**

- `src` — Complete logical domain. All owners must be present.
- `connectivity` — In 2D, 1 or 2 selects four or eight neighbors. In 3D, 1, 2 or 3 selects 6, 18 or 26 neighbors.
- `parents` — Mutable table with `label_workspace_len(shape)?` entries including background.
- `dst` — Contiguous, zero-origin labels covering the complete domain. Zero is background.

#### `morphology::label_with_workspace_into`

```rust
pub fn label_with_workspace_into<T: OrderedSample, L: Label, const D: usize>(
    src: View<'_, T, D>,
    connectivity: u8,
    parents: &mut [L],
    dst: ViewMut<'_, L, D>,
) -> Result<usize, ImageError>
```

Label nonzero samples using the chosen connectivity. Reserve ceil(N/2)+1 parents.

**Arguments**

- `src` — Complete mask. Zero is background and nonzero is foreground.
- `connectivity` — In 2D, 1 or 2 selects four or eight neighbors. In 3D, 1, 2 or 3 selects 6, 18 or 26 neighbors.
- `parents` — Mutable table with `label_workspace_len(shape)?` entries including background.
- `dst` — Writable view of the target shape, with one result per output position.

#### `morphology::label_workspace_len`

```rust
pub fn label_workspace_len<const D: usize>(
    shape: Shape<D>,
) -> Result<usize, ImageError>
```

Return the parent entry count for a complete plane or volume, including background.

**Arguments**

- `shape` — Logical image dimensions in array order, fastest axis last.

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
assert_eq!(dst, [2, 8, 8, 5, 5, 5]); // true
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

#### `morphology::Neighborhood`

```rust
pub struct Neighborhood<'a, T, const D: usize = 3> {
    pub offsets: &'a [[i32; D]],
    pub boundary: Boundary<T>,
}
```

A borrowed list of active footprint offsets and a border policy.

- `offsets` — Active displacements from the anchor in YX or ZYX order.
- `boundary` — Border rule at the physical domain.

**Streaming and advanced methods** · [`Neighborhood::apply`](#neighborhoodapply) · [`Neighborhood::required_workspace`](#neighborhoodrequired_workspace) · [`Neighborhood::apply_with_workspace`](#neighborhoodapply_with_workspace) · [`Neighborhood::rank`](#neighborhoodrank) · [`Neighborhood::rank_with_workspace`](#neighborhoodrank_with_workspace) · [`Neighborhood::structured_workspace_len`](#neighborhoodstructured_workspace_len) · [`Neighborhood::structured`](#neighborhoodstructured) · [`Neighborhood::structured_with_workspace`](#neighborhoodstructured_with_workspace) · [`Neighborhood::structured_wide`](#neighborhoodstructured_wide) · [`Neighborhood::structured_wide_with_workspace`](#neighborhoodstructured_wide_with_workspace)

##### `Neighborhood::apply`

```rust
pub fn apply(
    &self,
    src: View<'_, T, D>,
    op: Operation,
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Filter the whole image, reserving only the scratch required by this operation. Multipass filters may need up to one temporary volume.

**Arguments**

- `src` — Complete image in ZYX order.
- `op` — Rank or morphological operation.
- `dst` — Writable image with the same shape as `src`.

##### `Neighborhood::minimum`

```rust
pub fn minimum(
    &self,
    src: View<'_, T, D>,
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Replace each sample with the lowest value in its neighborhood.

For pooled storage use `Self::apply_with_workspace` with `Operation::Minimum`.

**Arguments**

- `src` — Complete image in ZYX order.
- `dst` — Writable image with the same shape as `src`.

##### `Neighborhood::maximum`

```rust
pub fn maximum(
    &self,
    src: View<'_, T, D>,
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Replace each sample with the highest value in its neighborhood.

For pooled storage use `Self::apply_with_workspace` with `Operation::Maximum`.

**Arguments**

- `src` — Complete image in ZYX order.
- `dst` — Writable image with the same shape as `src`.

##### `Neighborhood::erode`

```rust
pub fn erode(
    &self,
    src: View<'_, T, D>,
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Shrink bright regions by taking the minimum over the structuring element.

For pooled storage use `Self::apply_with_workspace` with `Operation::Minimum`.

**Arguments**

- `src` — Complete image in ZYX order.
- `dst` — Writable image with the same shape as `src`.

##### `Neighborhood::dilate`

```rust
pub fn dilate(
    &self,
    src: View<'_, T, D>,
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Expand bright regions by taking the maximum over the reflected structuring element.

For pooled storage use `Self::apply_with_workspace` with `Operation::Dilation`.

**Arguments**

- `src` — Complete image in ZYX order.
- `dst` — Writable image with the same shape as `src`.

##### `Neighborhood::open`

```rust
pub fn open(
    &self,
    src: View<'_, T, D>,
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Remove small bright features by eroding the image and then dilating it.

For pooled storage use `Self::apply_with_workspace` with `Operation::Opening`.

**Arguments**

- `src` — Complete image in ZYX order.
- `dst` — Writable image with the same shape as `src`.

##### `Neighborhood::close`

```rust
pub fn close(
    &self,
    src: View<'_, T, D>,
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Fill small dark gaps by dilating the image and then eroding it.

For pooled storage use `Self::apply_with_workspace` with `Operation::Closing`.

**Arguments**

- `src` — Complete image in ZYX order.
- `dst` — Writable image with the same shape as `src`.

##### `Neighborhood::white_tophat`

```rust
pub fn white_tophat(
    &self,
    src: View<'_, T, D>,
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Isolate small bright features by subtracting the opening from the input.

For pooled storage use `Self::apply_with_workspace` with `Operation::WhiteTophat`.

**Arguments**

- `src` — Complete image in ZYX order.
- `dst` — Writable image with the same shape as `src`.

##### `Neighborhood::black_tophat`

```rust
pub fn black_tophat(
    &self,
    src: View<'_, T, D>,
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Isolate small dark features by subtracting the input from the closing.

For pooled storage use `Self::apply_with_workspace` with `Operation::BlackTophat`.

**Arguments**

- `src` — Complete image in ZYX order.
- `dst` — Writable image with the same shape as `src`.

##### `Neighborhood::median`

```rust
pub fn median(
    &self,
    src: View<'_, T, D>,
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Select the median within the footprint, using the upper middle value for an even sample count.

For pooled storage use `Self::apply_with_workspace` with `Operation::Median`.

**Arguments**

- `src` — Complete image in ZYX order.
- `dst` — Writable image with the same shape as `src`.

##### `Neighborhood::required_workspace`

```rust
pub fn required_workspace(
    &self,
    op: Operation,
    shape: Shape<D>,
) -> Result<usize, ImageError>
```

Return the number of scratch elements needed to filter an image of this shape with the selected operation.

**Arguments**

- `op` — Requested rank or morphology operation.
- `shape` — Logical image dimensions in array order, fastest axis last.

##### `Neighborhood::apply_with_workspace`

```rust
pub fn apply_with_workspace(
    &self,
    src: View<'_, T, D>,
    op: Operation,
    work: &mut [T],
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Filter the complete image with the selected neighborhood operation, writing to a separate destination and reusing caller scratch.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `op` — Requested rank or morphology operation.
- `work` — Exclusive element storage sized by required_workspace for this operation and shape. Reuse after the call returns.
- `dst` — Writable view of the target shape, with one result per output position.

##### `Neighborhood::rank`

```rust
pub fn rank<U: RankOutput<T>>(
    &self,
    src: View<'_, T, D>,
    op: Operation,
    dst: ViewMut<'_, U, D>,
) -> Result<(), ImageError>
```

Select a footprint rank and convert once to the output type.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `op` — Requested rank or morphology operation.
- `dst` — Writable view of the target shape, with one result per output position.

##### `Neighborhood::rank_with_workspace`

```rust
pub fn rank_with_workspace<U: RankOutput<T>>(
    &self,
    src: View<'_, T, D>,
    op: Operation,
    work: &mut [T],
    dst: ViewMut<'_, U, D>,
) -> Result<(), ImageError>
```

Select a minimum, maximum or median within each footprint before converting the result to the output type.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `op` — Requested rank or morphology operation.
- `work` — Exclusive element storage sized by required_workspace for this operation and shape. Reuse after the call returns.
- `dst` — Writable view of the target shape, with one result per output position.

##### `Neighborhood::structured_workspace_len`

```rust
pub fn structured_workspace_len(
    &self,
    op: Operation,
    shape: Shape<D>,
) -> Result<usize, ImageError>
```

Return the number of scratch elements needed for a structuring element with a height at each offset.

**Arguments**

- `op` — Requested rank or morphology operation.
- `shape` — Logical image dimensions in array order, fastest axis last.

##### `Neighborhood::structured`

```rust
pub fn structured(
    &self,
    src: View<'_, T, D>,
    op: Operation,
    heights: &[f64],
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Filter with non-flat structural heights and a temporary rolling cache.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `op` — Requested rank or morphology operation.
- `heights` — One structural height per active offset, subtracted for erosion and added for dilation.
- `dst` — Writable view of the target shape, with one result per output position.

##### `Neighborhood::structured_with_workspace`

```rust
pub fn structured_with_workspace(
    &self,
    src: View<'_, T, D>,
    op: Operation,
    heights: &[f64],
    work: &mut [T],
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Apply a non-flat morphological filter by adjusting each neighboring value by its structural height before selecting the extremum. Convert once per pass.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `op` — Requested rank or morphology operation.
- `heights` — One structural height per active offset, subtracted for erosion and added for dilation.
- `work` — Elements from structured_workspace_len, using the declared intermediate type.
- `dst` — Writable view of the target shape, with one result per output position.

##### `Neighborhood::structured_wide`

```rust
pub fn structured_wide(
    &self,
    src: View<'_, T, D>,
    op: Operation,
    heights: &[i64],
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
where
    T: Into<i64> + TryFrom<i64>,
```

Apply non-flat morphology with a temporary Int64 cache for exact intermediate results.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `op` — Requested rank or morphology operation.
- `heights` — One structural height per active offset, subtracted for erosion and added for dilation.
- `dst` — Writable view of the target shape, with one result per output position.

##### `Neighborhood::structured_wide_with_workspace`

```rust
pub fn structured_wide_with_workspace(
    &self,
    src: View<'_, T, D>,
    op: Operation,
    heights: &[i64],
    work: &mut [i64],
    dst: ViewMut<'_, T, D>,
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

#### `morphology::Operation`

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

#### `morphology::Propagate`

```rust
#[repr(transparent)]
pub struct Propagate<T>(pub T);
```

Float storage with NaN-propagating rank operations and signed-zero order.

#### `Rectangle::apply`

```rust
pub fn apply(
    &self,
    src: View<'_, T, D>,
    op: Operation,
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Filter the whole image, reserving only the scratch required by this operation. Multipass filters may need up to one temporary volume.

**Arguments**

- `src` — Complete image in ZYX order.
- `op` — Rank or morphological operation.
- `dst` — Writable image with the same shape as `src`.

#### `Rectangle::apply_ordered`

```rust
pub fn apply_ordered<U: RankOutput<T>>(
    &self,
    src: View<'_, T, D>,
    op: Operation,
    passes: [(usize, Boundary<T>); D],
    dst: ViewMut<'_, U, D>,
) -> Result<(), ImageError>
```

Filter in the requested axis order with a separate boundary rule per pass.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `op` — Requested rank or morphology operation.
- `passes` — Axis and boundary pairs in execution order.
- `dst` — Writable view of the target shape, with one result per output position.

#### `Rectangle::apply_ordered_with_workspace`

```rust
pub fn apply_ordered_with_workspace<U: RankOutput<T>>(
    &self,
    src: View<'_, T, D>,
    op: Operation,
    passes: [(usize, Boundary<T>); D],
    work: &mut [T],
    dst: ViewMut<'_, U, D>,
) -> Result<(), ImageError>
```

Apply rectangular extrema in the given axis permutation, with an independent border rule per pass.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `op` — Requested rank or morphology operation.
- `passes` — Axis and boundary pairs in execution order.
- `work` — Exclusive element storage sized by required_workspace for this operation and shape. Reuse after the call returns.
- `dst` — Writable view of the target shape, with one result per output position.

#### `Rectangle::apply_with_workspace`

```rust
pub fn apply_with_workspace(
    &self,
    src: View<'_, T, D>,
    op: Operation,
    work: &mut [T],
    dst: ViewMut<'_, T, D>,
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
    src: View<'_, T, D>,
    op: Operation,
    dst: ViewMut<'_, U, D>,
) -> Result<(), ImageError>
```

Select rectangular extrema and convert once to the output type.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `op` — Requested rank or morphology operation.
- `dst` — Writable view of the target shape, with one result per output position.

#### `Rectangle::rank_with_workspace`

```rust
pub fn rank_with_workspace<U: RankOutput<T>>(
    &self,
    src: View<'_, T, D>,
    op: Operation,
    work: &mut [T],
    dst: ViewMut<'_, U, D>,
) -> Result<(), ImageError>
```

Select rectangular extrema in the source type and convert at the final store.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `op` — Requested rank or morphology operation.
- `work` — Exclusive element storage sized by required_workspace for this operation and shape. Reuse after the call returns.
- `dst` — Writable view of the target shape, with one result per output position.

#### `Rectangle::required_workspace`

```rust
pub fn required_workspace(
    &self,
    op: Operation,
    shape: Shape<D>,
) -> Result<usize, ImageError>
```

Return the number of scratch elements needed to filter an image of this shape with the selected operation.

**Arguments**

- `op` — Requested rank or morphology operation.
- `shape` — Logical image dimensions in array order, fastest axis last.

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

#### `morphology::remove_small_objects_windowed_into`

```rust
pub fn remove_small_objects_windowed_into<const D: usize>(
    src: Window<'_, u8, D>,
    limit: u32,
    labels: &mut [u32],
    parents: &mut [u32],
    sizes: &mut [u64],
    dst: &mut [u8],
) -> Result<(), ImageError>
```

Perform `remove_small_objects` across borrowed chunks of one image.

- `src` — Window covering the complete YX or ZYX mask. Chunk seams do not close regions.
- `limit` — Inclusive size cutoff from zero through `i32::MAX`.
- `labels` — One label per sample.
- `parents`, `sizes` — At least `label_workspace_len` entries each.
- `dst` — One byte per sample in contiguous YX or ZYX order.

#### `morphology::remove_small_objects_with_workspace_into`

```rust
pub fn remove_small_objects_with_workspace_into<const D: usize>(
    src: View<'_, u8, D>,
    limit: u32,
    labels: &mut [u32],
    parents: &mut [u32],
    sizes: &mut [u64],
    dst: ViewMut<'_, u8, D>,
) -> Result<(), ImageError>
```

Perform `remove_small_objects` with caller-owned workspace.

- `src` — Complete YX or ZYX mask.
- `limit` — Inclusive size cutoff from zero through `i32::MAX`.
- `labels` — One label per sample.
- `parents`, `sizes` — At least `label_workspace_len` entries each.
- `dst` — Matching contiguous output mask.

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
pub fn signed_distance_windowed_into<const D: usize>(
    src: Window<'_, u8, D>,
    radius: usize,
    field: &mut [f64],
    line: &mut [f64],
    dst: ViewMut<'_, f32, D>,
) -> Result<(), ImageError>
```

Compute signed distances for full-width rows or full XY planes. Borrow the range from `distance_input_range` and size scratch with `distance_scratch_for`.

**Arguments**

- `src` — Logical source with all interior neighbors required for the destination region.
- `radius` — Positive band radius. Distances at or beyond this cutoff become NaN.
- `field` — Float64 distance field sized by distance_scratch_for.
- `line` — Float64 envelope scratch sized by distance_scratch_for.
- `dst` — Output view defining the requested global region.

#### `morphology::signed_distance_with_workspace_into`

```rust
pub fn signed_distance_with_workspace_into<const D: usize>(
    src: View<'_, u8, D>,
    radius: usize,
    field: &mut [f64],
    line: &mut [f64],
    dst: ViewMut<'_, f32, D>,
) -> Result<(), ImageError>
```

Measure the distance to the opposite mask class within a band around the boundary. Size the two buffers with `distance_scratch_for`.

**Arguments**

- `src` — Complete mask. Zero is background and nonzero is foreground.
- `radius` — Positive band radius. Distances at or beyond this cutoff become NaN.
- `field` — Float64 distance field sized by distance_scratch_for.
- `line` — Float64 envelope scratch sized by distance_scratch_for.
- `dst` — Signed distances in pixels. Foreground is negative and background is positive.

#### `morphology::slab_parent_len`

```rust
pub fn slab_parent_len<L: Label>(
    shape: impl Into<Shape<3>>,
) -> Result<usize, ImageError>
```

Count parent entries for a four-connected plane or six-connected slab, including background. A checkerboard attains this bound because starts cannot share a face.

**Arguments**

- `shape` — Logical image dimensions in array order, fastest axis last.

## noise

**Whole images and shared types** · [Streaming and advanced use](#noise-for-streaming)

- [RandomGenerator](#noiserandomgenerator)

### `noise::RandomGenerator`

```rust
pub struct RandomGenerator { /* private fields */ }
```

A simulation stream shared by successive noise calls. Reuse the same generator across consecutive chunks. All three methods advance the same sequence by one position per active sample. Empty, identity and failed calls leave the position unchanged. Use `Self::seeded_at` for independently scheduled chunks with known sample offsets. Applying noise requires no synchronization, scratch buffer or heap allocation.

```rust
use chunkprocessing::noise::RandomGenerator;
let mut rng = RandomGenerator::seeded(42);
let mut dst = [0u16; 4];
rng.add_poisson_into(&[1, 2], 3., &mut dst[..2])?;
rng.add_poisson_into(&[3, 4], 3., &mut dst[2..])?;
```

**Streaming and advanced methods** · [`RandomGenerator::seeded_at`](#randomgeneratorseeded_at)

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

#### `RandomGenerator::add_normal_into`

```rust
pub fn add_normal_into<T: Scalar>(
    &mut self,
    src: &[T],
    mean: f64,
    stddev: f64,
    dst: &mut [T],
) -> Result<(), ImageError>
```

Add Gaussian noise and advance the generator by one draw per sample for positive deviation.

**Arguments**

- `src` — Active input samples in logical order, excluding unused capacity.
- `mean` — Mean of the added noise in intensity units.
- `stddev` — Standard deviation. Nonpositive values copy the input, ignoring the mean.
- `dst` — Writable result storage with one element per active input position.

#### `RandomGenerator::salt_and_pepper_into`

```rust
pub fn salt_and_pepper_into<T: Scalar>(
    &mut self,
    src: &[T],
    probability: f64,
    pepper: f64,
    salt: f64,
    dst: &mut [T],
) -> Result<(), ImageError>
```

Replace selected samples by salt or pepper. A positive probability consumes one position per sample.

**Arguments**

- `src` — Active input samples in logical order, excluding unused capacity.
- `probability` — Replacement probability. Nonpositive values preserve the input and values at least one replace every sample.
- `pepper` — Dark replacement value, chosen with probability one half after selection.
- `salt` — Light replacement value, chosen with probability one half after selection.
- `dst` — Writable result storage with one element per active input position.

#### `RandomGenerator::add_poisson_into`

```rust
pub fn add_poisson_into<T: Scalar>(
    &mut self,
    src: &[T],
    lambda: f64,
    dst: &mut [T],
) -> Result<(), ImageError>
```

Add Poisson noise and advance the generator for a positive rate.

**Arguments**

- `src` — Active input samples in logical order, excluding unused capacity.
- `lambda` — Finite mean count, at most 2^40. A nonpositive rate copies the input without consuming draws.
- `dst` — Writable result storage with one element per active input position.

### Noise for streaming

- [RandomGenerator::seeded_at](#randomgeneratorseeded_at)

#### `RandomGenerator::seeded_at`

```rust
pub fn seeded_at(seed: u64, first_sample: u64) -> Self
```

Start at a known position for explicitly indexed, out-of-order work.

**Arguments**

- `seed` — Seed shared by all pieces of a reproducible sequence.
- `first_sample` — Global zero-based position of the next random sample.

## registration

- [distance_plane_into](#registrationdistance_plane_into) · [distances_into](#registrationdistances_into) · [Fit](#registrationfit) · [Fit2](#registrationfit2)
- [fit_plane_translation](#registrationfit_plane_translation) · [Match2](#registrationmatch2) · [matching_distance](#registrationmatching_distance) · [matching_plane_distance](#registrationmatching_plane_distance)
- [Options](#registrationoptions) · [register](#registrationregister) · [register_plane](#registrationregister_plane) · [register_plane_ransac](#registrationregister_plane_ransac)

### `registration::distance_plane_into`

```rust
pub fn distance_plane_into(
    points: &[Point2<f64>],
    units: [f64; 2],
    dst: &mut [f64],
) -> Result<(), ImageError>
```

Write all pairwise distances between XY positions in a single plane. Supply positive `units` in XY order and exactly n² row-major entries in `dst`.

### `registration::distances_into`

```rust
pub fn distances_into(
    points: &[Point3<f64>],
    units: [f64; 3],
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
pub struct Fit<A = Affine3> {
    pub forward: A,
    pub inverse: A,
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
    pub transform: Affine2,
    pub count: usize,
    pub error: f64,
}
```

Affine fit to a set of planar correspondences.

- `transform` — Map from the first point of each correspondence to the second.
- `count` — Number of inlier correspondences.
- `error` — Residual error for the accepted correspondences.

### `registration::fit_plane_translation`

```rust
pub fn fit_plane_translation(
    fixed: View<'_, f32, 2>,
    moving: View<'_, f32, 2>,
    radius: i32,
    fraction: f64,
) -> Result<[i32; 2], ImageError>
```

Fit the integer XY translation that aligns a moving plane to a fixed plane. Return `[dx, dy]` without moving any pixels. A feature one pixel farther right in the moving plane needs a shift of `[-1, 0]`. To resample it on the fixed grid, read the moving plane at `(x - dx, y - dy)`.

The score is mean squared error over sampled pixels in the overlap. Ties prefer the smallest dy and then the smallest dx.

**Arguments**

- `fixed` — Contiguous reference plane at the origin, in YX order.
- `moving` — Contiguous plane at the origin with the same shape as `fixed`.
- `radius` — Maximum absolute displacement in pixels on each axis.
- `fraction` — Sampling fraction per axis in (0, 1]. Use 1 for every overlapping pixel.

### `registration::Match2`

```rust
pub type Match2 = (Point2<f64>, Point2<f64>);
```

Input and target XY coordinates of one correspondence.

### `registration::matching_distance`

```rust
pub fn matching_distance(
    a: &[Point3<f64>],
    b: &[Point3<f64>],
) -> Result<f64, ImageError>
```

Compute a matching score for two point sets, returning infinity if only one is empty.

**Arguments**

- `a` — First XYZ point set.
- `b` — Second XYZ point set.

### `registration::matching_plane_distance`

```rust
pub fn matching_plane_distance(
    a: &[Point2<f64>],
    b: &[Point2<f64>],
) -> Result<f64, ImageError>
```

Match two XY point sets by minimum mean assignment for equal sizes, or greedy mass transfer otherwise. Two empty sets score zero, one scores infinity.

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

### `registration::register`

```rust
pub fn register(
    fixed: &[Point3<f64>],
    moving: &[Point3<f64>],
    options: Options,
) -> Result<Fit, ImageError>
```

Fit an affine mapping between the supplied point sets.

**Arguments**

- `fixed` — Reference point set in XYZ coordinates.
- `moving` — Target point set in the corresponding coordinate system.
- `options` — Search settings controlling the affine fit and stopping criteria.

### `registration::register_plane`

```rust
pub fn register_plane(
    fixed: &[Point2<f64>],
    moving: &[Point2<f64>],
    options: Options,
) -> Result<Fit<Affine2>, ImageError>
```

Fit an XY affine map between two nonempty, unordered sets of plane landmarks. The initial translation aligns centroids. Each sweep tries four linear coefficients and two offsets using the step sizes in `options`. The best local fit maps `fixed` to `moving`. Pass its forward map to `crate::resampling::affine_plane_into` to sample the moving plane on the fixed grid. Each call is independent. For known pairs with outliers use `register_plane_ransac`.

```rust
use chunkprocessing::{registration::{register_plane, Options}, Point2};
let fixed = [[0.,0.], [3.,0.], [0.,2.]].map(Point2::from);
let moving = [[1.,2.], [1.,4.], [4.,2.]].map(Point2::from);
let fit = register_plane(&fixed, &moving, Options::default())?;
assert_eq!(fit.forward.into_rows(), [[1.,0.,1.], [0.,1.,2.]]); // true
```

### `registration::register_plane_ransac`

```rust
pub fn register_plane_ransac(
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

## resampling

**Whole images and shared types** · [Streaming and advanced use](#resampling-for-streaming)

- [affine_into](#resamplingaffine_into) · [affine_plane_into](#resamplingaffine_plane_into) · [crop_into](#resamplingcrop_into) · [euler_plane_into](#resamplingeuler_plane_into)
- [EulerPlane](#resamplingeulerplane) · [Exterior](#resamplingexterior) · [float_bounds](#resamplingfloat_bounds) · [FloatSample](#resamplingfloatsample)
- [Interpolation](#resamplinginterpolation) · [Mapping](#resamplingmapping) · [Options](#resamplingoptions) · [resample_into](#resamplingresample_into)
- [resample_plane_into](#resamplingresample_plane_into) · [resize_into](#resamplingresize_into) · [SamplingPixel](#resamplingsamplingpixel) · [Spline](#resamplingspline)

### `resampling::affine_into`

```rust
pub fn affine_into(
    src: View<'_, f32, 3>,
    transform: impl Into<Affine3>,
    background: f32,
    dst: ViewMut<'_, f32, 3>,
) -> Result<(), ImageError>
```

Resample a volume by mapping output coordinates back to the source with an affine transform. Use a constant value outside the image.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `transform` — Output-to-input XYZ map, matrix or three rows with translation last.
- `background` — Intensity used when the interpolation support falls outside the source.
- `dst` — Writable view of the target shape, with one result per output position.

### `resampling::affine_plane_into`

```rust
pub fn affine_plane_into<T: Scalar>(
    src: View<'_, T, 2>,
    transform: impl Into<Affine2>,
    mode: Interpolation,
    dst: ViewMut<'_, T, 2>,
) -> Result<(), ImageError>
```

Align a moving plane to an output grid using an XY affine map. For a fit from `crate::registration::register_plane`, use `fit.forward`. The two views must be contiguous at the origin and may differ in size.

- `src` — Moving plane in YX storage order.
- `transform` — Output-to-input XY map, matrix or two rows with translation last.
- `mode` — Nearest or bilinear sampling with zero exterior.
- `dst` — Caller-owned plane on the fixed grid.

### `resampling::crop_into`

```rust
pub fn crop_into<T: Copy, const D: usize>(
    src: View<'_, T, D>,
    offset: [u64; D],
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Copy the region starting at the YX or ZYX offset into the entire destination.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `offset` — Nonnegative YX or ZYX input coordinates corresponding to the global output origin.
- `dst` — Writable view of the target shape, with one result per output position.

### `resampling::euler_plane_into`

```rust
pub fn euler_plane_into<T: Scalar>(
    src: View<'_, T, 2>,
    transform: EulerPlane,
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

### `resampling::EulerPlane`

```rust
pub struct EulerPlane {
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
    Points(Option<&'a [f64]>, &'a [f64], &'a [f64]),
}
```

Output-to-input coordinate rule in array order. Convert a Cartesian `crate::Affine2` or `crate::Affine3` with `Mapping::from(map)`. This reverses the coordinate order and preserves Z for a planar map. For YX images, choose zoom, a map from `crate::Affine2` or `Mapping::Points(None, y, x)`. Explicit Z coordinates, Z translation and mixing Z with XY are invalid for these images. Invert a forward object transform first to sample its image.

- `Zoom` — Scale the axes independently between shapes.

**Fields**
- `Zoom.field.grid` — Align pixel extents when true or endpoint centers when false.
- `Affine` — Rows [Z, Y, X, offset].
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

### `resampling::resample_into`

```rust
pub fn resample_into<T: SamplingPixel, const D: usize>(
    src: View<'_, T, D>,
    mapping: Mapping<'_>,
    options: Options,
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Interpolate the source image at the positions specified by the mapping. Write directly to the destination without allocating a coordinate grid.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `mapping` — Output-to-input coordinate rule in array order.
- `options` — Interpolation method, exterior rule and constant fill value.
- `dst` — Writable view of the target shape, with one result per output position.

### `resampling::resample_plane_into`

```rust
pub fn resample_plane_into<T: Scalar>(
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

### `resampling::resize_into`

```rust
pub fn resize_into<T: Scalar, const D: usize>(
    src: View<'_, T, D>,
    mode: Interpolation,
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Resize to the destination extents using endpoint-aligned coordinates. `Interpolation::Linear` is bilinear on a plane and trilinear in a volume. A singleton axis on either side samples input coordinate zero.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `mode` — Nearest or linear interpolation between grid samples.
- `dst` — Writable view of the target shape, with one result per output position.

```rust
use chunkprocessing::{Shape, resampling::{self, Interpolation}, View, ViewMut};
let src = View::new(&[0u8, 10], Shape::new([1,1,2])?)?;
let mut out = [99; 3];
resampling::resize_into(src, Interpolation::Linear, ViewMut::new(&mut out, Shape::new([1,1,3])?)?)?;
assert_eq!(out, [0,5,10]); // true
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

- `rank` — Number of spatial axes. Use two for a YX view. A ZYX view also accepts two at depth one.
- `order` — Polynomial degree from two through five.
- `exterior` — Physical boundary rule.
- `fill` — Finite exterior sample for constant modes.

**Streaming and advanced methods** · [`Spline::required_workspace`](#splinerequired_workspace) · [`Spline::resample_with_workspace_into`](#splineresample_with_workspace_into) · [`Spline::resample_strided_into`](#splineresample_strided_into) · [`Spline::resample_strided_with_workspace_into`](#splineresample_strided_with_workspace_into)

#### `Spline::resample_into`

```rust
pub fn resample_into<T: Scalar, const D: usize>(
    &self,
    src: View<'_, T, D>,
    mapping: Mapping<'_>,
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Interpolate a complete image with a temporary Float64 spline coefficient field. The boundary rule may require padding. Use `required_workspace` to check the field size.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `mapping` — Output-to-input coordinate rule in array order.
- `dst` — Writable view of the target shape, with one result per output position.

### Resampling for streaming

- [affine_windowed_into](#resamplingaffine_windowed_into) · [crop_windowed_into](#resamplingcrop_windowed_into) · [resample_strided_into](#resamplingresample_strided_into) · [resize_pair_into](#resamplingresize_pair_into)
- [resize_windowed_into](#resamplingresize_windowed_into) · [Spline::required_workspace](#splinerequired_workspace) · [Spline::resample_strided_into](#splineresample_strided_into) · [Spline::resample_strided_with_workspace_into](#splineresample_strided_with_workspace_into)
- [Spline::resample_with_workspace_into](#splineresample_with_workspace_into)

#### `resampling::affine_windowed_into`

```rust
pub fn affine_windowed_into(
    src: Window<'_, f32, 3>,
    transform: impl Into<Affine3>,
    background: f32,
    dst: ViewMut<'_, f32, 3>,
) -> Result<(), ImageError>
```

Resample an output region by mapping global coordinates into a borrowed input window.

**Arguments**

- `src` — Logical source with all interior neighbors required for the destination region.
- `transform` — Output-to-input XYZ map, matrix or three rows with translation last.
- `background` — Intensity used when the interpolation support falls outside the source.
- `dst` — Output view defining the requested global region.

#### `resampling::crop_windowed_into`

```rust
pub fn crop_windowed_into<T: Copy, const D: usize>(
    src: Window<'_, T, D>,
    offset: [u64; D],
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Copy the input region at the output origin plus a YX or ZYX offset into the destination.

**Arguments**

- `src` — Logical source with all interior neighbors required for the destination region.
- `offset` — Nonnegative YX or ZYX input coordinates corresponding to the global output origin.
- `dst` — Output view defining the requested global region.

#### `resampling::resample_strided_into`

```rust
pub fn resample_strided_into<T: SamplingPixel, const D: usize>(
    src: &[T],
    shape: Shape<D>,
    strides: [usize; D],
    mapping: Mapping<'_>,
    options: Options,
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Sample borrowed positive-stride source storage. Supply element strides in YX or ZYX order.

**Arguments**

- `src` — Borrowed storage beginning at the first logical sample, including gaps between rows.
- `shape` — Logical image dimensions in array order, fastest axis last.
- `strides` — Distance in elements between adjacent samples along each logical axis.
- `mapping` — Output-to-input coordinate rule in array order.
- `options` — Interpolation method, exterior rule and constant fill value.
- `dst` — Writable view of the target shape, with one result per output position.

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
pub fn resize_windowed_into<T: Scalar, const D: usize>(
    src: Window<'_, T, D>,
    shape: Shape<D>,
    mode: Interpolation,
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Resize using global endpoint coordinates and the selected interpolation rule.

**Arguments**

- `src` — Logical source with all interior neighbors required for the destination region.
- `shape` — Global target dimensions used for endpoint alignment, including regions outside this tile.
- `mode` — Nearest or linear interpolation between grid samples.
- `dst` — Output view defining the requested global region.

#### `Spline::required_workspace`

```rust
pub fn required_workspace<const D: usize>(
    &self,
    shape: Shape<D>,
) -> Result<usize, ImageError>
```

Return the scratch length in Float64 coefficients needed for spline interpolation, including the border extension on real axes.

**Arguments**

- `shape` — Logical image dimensions in array order, fastest axis last.

#### `Spline::resample_strided_into`

```rust
pub fn resample_strided_into<T: Scalar, const D: usize>(
    &self,
    src: &[T],
    shape: Shape<D>,
    strides: [usize; D],
    mapping: Mapping<'_>,
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Interpolate a strided image using a temporary Float64 spline coefficient field.

**Arguments**

- `src` — Borrowed storage beginning at the first logical sample, including gaps between rows.
- `shape` — Logical image dimensions in array order, fastest axis last.
- `strides` — Distance in elements between adjacent samples along each logical axis.
- `mapping` — Output-to-input coordinate rule in array order.
- `dst` — Writable view of the target shape, with one result per output position.

#### `Spline::resample_strided_with_workspace_into`

```rust
pub fn resample_strided_with_workspace_into<T: Scalar, const D: usize>(
    &self,
    src: &[T],
    shape: Shape<D>,
    strides: [usize; D],
    mapping: Mapping<'_>,
    work: &mut [f64],
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Sample borrowed positive-stride source storage. Supply element strides in YX or ZYX order.

**Arguments**

- `src` — Borrowed storage beginning at the first logical sample, including gaps between rows.
- `shape` — Logical image dimensions in array order, fastest axis last.
- `strides` — Distance in elements between adjacent samples along each logical axis.
- `mapping` — Output-to-input coordinate rule in array order.
- `work` — Float64 coefficient storage sized by required_workspace for the input shape.
- `dst` — Writable view of the target shape, with one result per output position.

#### `Spline::resample_with_workspace_into`

```rust
pub fn resample_with_workspace_into<T: Scalar, const D: usize>(
    &self,
    src: View<'_, T, D>,
    mapping: Mapping<'_>,
    work: &mut [f64],
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Populate the coefficient field from source samples and interpolate directly into the output.

**Arguments**

- `src` — Complete input view in logical array order. The last axis is X.
- `mapping` — Output-to-input coordinate rule in array order.
- `work` — Float64 coefficient storage sized by required_workspace for the input shape.
- `dst` — Writable view of the target shape, with one result per output position.

## statistics

**Whole images and shared types** · [Streaming and advanced use](#statistics-for-streaming)

- [Bins](#statisticsbins) · [DenseSample](#statisticsdensesample) · [HistogramView](#statisticshistogramview) · [SparseKey](#statisticssparsekey)
- [Statistics](#statisticsstatistics) · [StatisticsSample](#statisticsstatisticssample)

### `statistics::Bins`

```rust
pub enum Bins<'a, K = f64> {
    Integer {
        first: i64,
    },
    Uniform {
        first: f64,
        step: f64,
    },
    Explicit(&'a [K]),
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

### `statistics::DenseSample`

```rust
pub trait DenseSample: Sample + Scalar { }
```

Signed or unsigned 8- or 16-bit samples with one bin per representable value.

### `statistics::HistogramView`

```rust
pub struct HistogramView<'a, K = f64> { /* private fields */ }
```

Borrow bin coordinates and counts with a checked positive total. Float64 coordinates support statistical queries and left-edge equalization. For sparse replay, `Self::explicit` infers the key type from the slice, preserving even adjacent UInt64 keys. No coordinates or counts are copied.

```rust
use chunkprocessing::statistics::HistogramView;
let h = HistogramView::integer(-1, &[3, 0, 3])?;
assert_eq!(h.otsu_threshold()?, 0.); // true
assert_eq!(h.quantile(0.5)?, -1.); // true
```

**Streaming and advanced methods** · [`HistogramView::prepare_equalization`](#histogramviewprepare_equalization) · [`HistogramView::equalize_prepared_dense_into`](#histogramviewequalize_prepared_dense_into) · [`HistogramView::equalizer`](#histogramviewequalizer)

#### `HistogramView::dense`

```rust
pub fn dense<T: DenseSample>(counts: &'a [u64]) -> Result<Self, ImageError>
```

Borrow one count per possible value of a signed or unsigned 8- or 16-bit pixel.

- `counts` — Exactly 256 or 65,536 entries, starting at the minimum of `T`.

#### `HistogramView::equalize_dense_into`

```rust
pub fn equalize_dense_into<T: DenseSample, const D: usize>(
    self,
    src: View<'_, T, D>,
    prefix: &[u64],
    rank: &mut [u64],
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Equalize a dense integer image over its full type range, checking every bin before writing.

- `src` — Samples in logical order. The histogram must span the full range of `T`.
- `prefix` — Cumulative counts from `Self::prepare_equalization`.
- `rank` — One mutable occurrence counter per bin. Carry across consecutive views.
- `dst` — Same shape as `src`. Strides and origins may differ.

#### `HistogramView::equalize_keys_into`

```rust
pub fn equalize_keys_into<const D: usize>(
    self,
    src: View<'_, K, D>,
    prefix: &[u64],
    rank: &mut [u64],
    dst: ViewMut<'_, K, D>,
) -> Result<(), ImageError>
```

Equalize exact key matches and interpolate between neighboring key midpoints. Only exact matches advance ranks. Int64 and UInt64 use exact rational masses and one nearest-even rounding at the final store.

- `src` — Samples of the same type as the keys supplied to `Self::explicit`.
- `prefix` — Cumulative counts from `Self::prepare_equalization`.
- `rank` — One occurrence counter per key, carried across consecutive views.
- `dst` — Same shape as `src`. Nonfinite samples pass through unchanged.

#### `HistogramView::equalize_bins_into`

```rust
pub fn equalize_bins_into<T: Scalar, const D: usize>(
    self,
    src: View<'_, T, D>,
    prefix: &[u64],
    rank: &mut [u64],
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Equalize intensities using the histogram coordinates as inclusive left edges. Samples below the first edge use the first bin. Each finite sample advances the rank of its bin if the bin has a nonzero count.

- `src` — Active input samples in logical order.
- `prefix` — Cumulative counts from `Self::prepare_equalization`.
- `rank` — One occurrence counter per bin, carried across consecutive views.
- `dst` — Same shape as `src`. Nonfinite samples pass through unchanged.

```rust
use chunkprocessing::{statistics::HistogramView, Shape, View, ViewMut};
let h = HistogramView::explicit(&[0., 10.], &[2, 2])?;
let (mut prefix, mut rank) = ([0; 3], [0; 2]);
h.prepare_equalization(&mut prefix, &mut rank)?;
let shape = Shape::new([3])?;
let src = View::new(&[0., 5., 0.], shape)?;
let mut dst = [0.; 3];
h.equalize_bins_into(src, &prefix, &mut rank, ViewMut::new(&mut dst, shape)?)?;
assert_eq!(dst, [1.25, 3.75, 1.25]); // true
rank.fill(0);
h.equalize_keys_into(src, &prefix, &mut rank, ViewMut::new(&mut dst, shape)?)?;
assert_eq!(dst, [1.25, 5., 3.75]); // true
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

#### `HistogramView::quantile`

```rust
pub fn quantile(self, q: f64) -> Result<f64, ImageError>
```

Find the histogram quantile by returning the first occupied coordinate whose cumulative count reaches `max(1, ceil(q × total))`.

**Arguments**

- `q` — Fraction from zero to one. One half selects the lower median.

#### `HistogramView::mean`

```rust
pub fn mean(self) -> Result<f64, ImageError>
```

Return the mean intensity, weighting each bin coordinate by its count.

#### `HistogramView::var`

```rust
pub fn var(self) -> Result<f64, ImageError>
```

Return the population variance, the mean squared deviation from the histogram mean. The denominator is the total count, including repeated samples.

#### `HistogramView::std`

```rust
pub fn std(self) -> Result<f64, ImageError>
```

Return the population standard deviation in the same units as the bin coordinates.

#### `HistogramView::skew`

```rust
pub fn skew(self) -> Result<f64, ImageError>
```

Measure asymmetry using the third standardized moment. A single occupied bin has zero variance and returns `ImageError::Kernel`.

#### `HistogramView::kurt`

```rust
pub fn kurt(self) -> Result<f64, ImageError>
```

Return Pearson kurtosis, the fourth standardized moment. A normal distribution has kurtosis 3. A single occupied bin returns `ImageError::Kernel`.

#### `HistogramView::moment`

```rust
pub fn moment(self, order: u32, center: f64) -> Result<f64, ImageError>
```

Compute the count-weighted moment about a finite center. Use zero for raw moments or `Self::central_moment` to center at the histogram mean. All moment queries operate directly on the bins without allocating.

**Arguments**

- `order` — Nonnegative integer exponent of the centered sample.
- `center` — Finite reference value subtracted before exponentiation. Zero gives raw moments.

```rust
use chunkprocessing::statistics::HistogramView;
let h = HistogramView::integer(0, &[1, 0, 1])?;
assert_eq!(h.moment(2, 0.)?, 2.); // true
assert_eq!(h.mean()?, 1.); // true
assert_eq!(h.var()?, 1.); // true
assert_eq!(h.std()?, 1.); // true
assert_eq!(h.skew()?, 0.); // true
assert_eq!(h.kurt()?, 1.); // true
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

Compute a moment after centering the bin coordinates and dividing by the population standard deviation. A single occupied bin has no standardized moments and returns `ImageError::Kernel`.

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

#### `HistogramView::explicit`

```rust
pub fn explicit(keys: &'a [K], counts: &'a [u64]) -> Result<Self, ImageError>
```

Borrow strictly ordered sample keys, or Float64 left edges for binned replay.

- `keys` — One finite coordinate per bin. The slice determines the key type.
- `counts` — Matching populations, including any empty bins.

#### `HistogramView::total`

```rust
pub fn total(self) -> u64
```

Return the total number of observations, counting repeated values separately.

### `statistics::SparseKey`

```rust
pub trait SparseKey: Replay { }
```

Sparse model keys with a type-specific interpolation and rounding rule.

### `statistics::Statistics`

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

**Streaming and advanced methods** · [`Statistics::merge`](#statisticsmerge)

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

### `statistics::StatisticsSample`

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

### Statistics for streaming

- [accumulate_projection](#statisticsaccumulate_projection) · [Equalizer](#statisticsequalizer) · [HistogramView::equalize_prepared_dense_into](#histogramviewequalize_prepared_dense_into) · [HistogramView::equalizer](#histogramviewequalizer)
- [HistogramView::prepare_equalization](#histogramviewprepare_equalization) · [merge_counts_into](#statisticsmerge_counts_into) · [Moments3](#statisticsmoments3) · [Projection](#statisticsprojection)
- [Statistics::merge](#statisticsmerge)

#### `statistics::accumulate_projection`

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

#### `statistics::Equalizer`

```rust
pub struct Equalizer<'a> { /* private fields */ }
```

A dense integer histogram with owned prefix and rank buffers for repeated equalization. Construct it with `HistogramView::equalizer`.

##### `Equalizer::reset`

```rust
pub fn reset(&mut self)
```

Restart equalization with the same histogram by clearing each bin’s occurrence rank.

##### `Equalizer::apply`

```rust
pub fn apply<T: DenseSample, const D: usize>(
    &mut self,
    src: View<'_, T, D>,
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Equalize the next image without allocating, continuing from the previous occurrence ranks. Bin zero is the minimum of T. Use the same sample type throughout each ordered sweep.

**Arguments**

- `src` — Input view in X-fastest order, skipping padding and unused capacity.
- `dst` — Same shape as `src`. Strides and origins may differ.

#### `HistogramView::equalize_prepared_dense_into`

```rust
pub fn equalize_prepared_dense_into<T: DenseSample, const D: usize>(
    src: View<'_, T, D>,
    prefix: &[u64],
    rank: &mut [u64],
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Equalize the next image in O(samples) using the cumulative counts from `Self::prepare_equalization`. This associated function needs only the prepared state, so the original histogram can be released. Keep the prefix immutable, preserving rank in stream order. Only visited bins are checked. On error discard the destination and advancing ranks.

**Arguments**

- `src` — Input view in X-fastest order, skipping padding and unused capacity.
- `prefix` — Cumulative counts starting at zero, with one more entry than bins.
- `rank` — One mutable occurrence counter per bin. Preserve across successive views and restart for each new sweep.
- `dst` — Same shape as `src`. Strides and origins may differ.

#### `HistogramView::equalizer`

```rust
pub fn equalizer(
    self,
    [low, high]: [f64; 2],
) -> Result<Equalizer<'a>, ImageError>
```

Prepare a dense histogram for repeated equalization to a custom output range. The plan borrows the counts and owns its prefix and occurrence ranks.

- `[low, high]` — Increasing finite output endpoints with a finite difference.

#### `HistogramView::prepare_equalization`

```rust
pub fn prepare_equalization(
    self,
    prefix: &mut [u64],
    rank: &mut [u64],
) -> Result<(), ImageError>
```

Prepare one ordered equalization sweep using the already validated counts.

- `prefix` — One more entry than bins. Receives cumulative counts starting at zero.
- `rank` — One occurrence counter per bin. All counters are reset to zero.

#### `statistics::merge_counts_into`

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

#### `statistics::Moments3`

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
pub fn update(&mut self, field: Vector3<&[f32]>) -> Result<(), ImageError>
```

Update the running covariance statistics with the next set of aligned component slices.

**Arguments**

- `field` — Aligned X, Y and Z components in Cartesian order.

##### `Moments3::covariance_into`

```rust
pub fn covariance_into(&self, out: &mut [f64]) -> Result<(), ImageError>
```

Compute the covariance matrix from the accumulated samples and write it in row-major order.

**Arguments**

- `out` — Nine population covariances in row-major XYZ order. Empty input is an error.

#### `statistics::Projection`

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

## types

**Whole images and shared types** · [Streaming and advanced use](#types-for-streaming)

- [Affine2](#typesaffine2) · [Affine3](#typesaffine3) · [Arithmetic](#typesarithmetic) · [BinaryView](#typesbinaryview)
- [BinaryViewMut](#typesbinaryviewmut) · [Boundary](#typesboundary) · [Comparison](#typescomparison) · [ComparisonOperand](#typescomparisonoperand)
- [Complex](#typescomplex) · [Complex32](#typescomplex32) · [Complex64](#typescomplex64) · [complex_from_cartesian_into](#typescomplex_from_cartesian_into)
- [complex_from_polar_into](#typescomplex_from_polar_into) · [Curve](#typescurve) · [ImageError](#typesimageerror) · [Line](#typesline)
- [Logic](#typeslogic) · [Matrix2](#typesmatrix2) · [Matrix3](#typesmatrix3) · [Operand](#typesoperand)
- [OrderedSample](#typesorderedsample) · [Point2](#typespoint2) · [Point3](#typespoint3) · [RankOutput](#typesrankoutput)
- [Region](#typesregion) · [SaturatingFrom](#typessaturatingfrom) · [Scalar](#typesscalar) · [Shape](#typesshape)
- [SurfaceMesh](#typessurfacemesh) · [SymmetricMatrix2](#typessymmetricmatrix2) · [SymmetricMatrix3](#typessymmetricmatrix3) · [Triangle](#typestriangle)
- [Unary](#typesunary) · [Vector2](#typesvector2) · [Vector3](#typesvector3) · [View](#typesview)
- [ViewMut](#typesviewmut)

### `types::Affine2`

```rust
pub struct Affine2 {
    pub linear: Matrix2<f64>,
    pub translation: [f64; 2],
}
```

A planar affine map. Apply the linear matrix to an XY point, then add the translation. Scale, shear, rotate and mirror about the origin. Use `Self::then` to combine maps in the order you want them applied.

```rust
use chunkprocessing::{Affine2, Point2};
let shear = Affine2::shear([[0., 0.5], [0., 0.]])?;
let map = shear.then(Affine2::translate([3., 0.]));
assert_eq!(map.transform(Point2::from([1., 2.])).xy(), [5., 2.]); // true
```

- `linear` — Linear part in XY row order.
- `translation` — Horizontal and vertical offsets.

#### `Affine2::transform`

```rust
pub fn transform(self, point: Point2<f64>) -> Point2<f64>
```

Map an XY point, adding the translation after both linear terms.

#### `Affine2::inverse`

```rust
pub fn inverse(self) -> Result<Self, ImageError>
```

Reverse a planar map. Singular maps and nonfinite coefficients in either direction return `ImageError::Kernel`.

#### `Affine2::rotate`

```rust
pub fn rotate(radians: f64) -> Result<Self, ImageError>
```

Rotate about the origin by `radians`. A positive quarter turn takes positive X to positive Y. Reject nonfinite angles.

#### `Affine2::translate`

```rust
pub fn translate(offset: [f64; 2]) -> Self
```

Add one finite offset per Cartesian coordinate.

#### `Affine2::scale`

```rust
pub fn scale(factors: [f64; 2]) -> Self
```

Scale each Cartesian coordinate about the origin by its finite factor. Negative values reverse the axis. Zero prevents inversion.

#### `Affine2::shear`

```rust
pub fn shear(slopes: [[f64; 2]; 2]) -> Result<Self, ImageError>
```

Add multiples of the other coordinates, measured from the origin. Entry `slopes[i][j]` adds that multiple of input j to output i. Supply finite slopes with zero diagonal. Multiple simultaneous shears can give a singular map.

#### `Affine2::mirror`

```rust
pub fn mirror(normal: impl Into<[f64; 2]>) -> Result<Self, ImageError>
```

Reflect in the line (2D) or plane (3D) through the origin perpendicular to `normal`. Its length is arbitrary. Reject zero and nonfinite normals.

#### `Affine2::then`

```rust
pub fn then(self, next: Self) -> Self
```

Compose maps in application order. `a.then(b)` applies a first, then b. Combine transforms before sampling to interpolate only once. Products and sums must be representable in Float64.

#### `Affine2::from_rows`

```rust
pub fn from_rows(rows: [[f64; 3]; 2]) -> Self
```

Read Cartesian affine rows with the translation in the last column.

#### `Affine2::into_rows`

```rust
pub fn into_rows(self) -> [[f64; 3]; 2]
```

Return the linear rows with a final column containing the offsets.

### `types::Affine3`

```rust
pub struct Affine3 {
    pub linear: Matrix3<f64>,
    pub translation: [f64; 3],
}
```

A spatial affine map. Apply the linear matrix to an XYZ point, then add the translation. Scale, shear, rotate and mirror about the origin. Use `Self::then` to combine maps before transforming points or resampling an image.

```rust
use chunkprocessing::{Affine3, Point3};
let map = Affine3::scale([2., 1., 1.]).then(Affine3::translate([1., 0., -2.]));
let p = Point3::from([3.,1.,5.]);
let q = map.transform(p);
assert_eq!(q.xyz(), [7.,1.,3.]); // true
assert_eq!(map.inverse()?.transform(q), p); // true
```

- `linear` — Linear part in XYZ row order.
- `translation` — X, Y and Z offsets.

#### `Affine3::transform`

```rust
pub fn transform(self, point: Point3<f64>) -> Point3<f64>
```

Map an XYZ point, adding the translation after all three linear terms.

#### `Affine3::inverse`

```rust
pub fn inverse(self) -> Result<Self, ImageError>
```

Reverse a spatial map using cofactors. The determinant must be finite and nonzero and the inverse coefficients must be finite.

#### `Affine3::rotate`

```rust
pub fn rotate(
    axis: impl Into<[f64; 3]>,
    radians: f64,
) -> Result<Self, ImageError>
```

Rotate about a line through the origin using the right-hand rule. Supply a finite nonzero XYZ `axis` of any length and a finite angle in radians. A positive quarter turn about Z takes X to Y.

#### `Affine3::translate`

```rust
pub fn translate(offset: [f64; 3]) -> Self
```

Add one finite offset per Cartesian coordinate.

#### `Affine3::scale`

```rust
pub fn scale(factors: [f64; 3]) -> Self
```

Scale each Cartesian coordinate about the origin by its finite factor. Negative values reverse the axis. Zero prevents inversion.

#### `Affine3::shear`

```rust
pub fn shear(slopes: [[f64; 3]; 3]) -> Result<Self, ImageError>
```

Add multiples of the other coordinates, measured from the origin. Entry `slopes[i][j]` adds that multiple of input j to output i. Supply finite slopes with zero diagonal. Multiple simultaneous shears can give a singular map.

#### `Affine3::mirror`

```rust
pub fn mirror(normal: impl Into<[f64; 3]>) -> Result<Self, ImageError>
```

Reflect in the line (2D) or plane (3D) through the origin perpendicular to `normal`. Its length is arbitrary. Reject zero and nonfinite normals.

#### `Affine3::then`

```rust
pub fn then(self, next: Self) -> Self
```

Compose maps in application order. `a.then(b)` applies a first, then b. Combine transforms before sampling to interpolate only once. Products and sums must be representable in Float64.

#### `Affine3::from_rows`

```rust
pub fn from_rows(rows: [[f64; 4]; 3]) -> Self
```

Read Cartesian affine rows with the translation in the last column.

#### `Affine3::into_rows`

```rust
pub fn into_rows(self) -> [[f64; 4]; 3]
```

Return the linear rows with a final column containing the offsets.

### `types::Arithmetic`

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
- `Minimum` — Return the smaller sample, ignoring a single NaN. Either sign may win a zero tie.
- `Maximum` — Return the larger sample, ignoring a single NaN. Either sign may win a zero tie.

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
assert_eq!(packed_mask, [0b101]); // true
```

#### `BinaryView::volume`

```rust
pub fn volume(self, spacing: [f64; 3]) -> Result<f64, ImageError>
```

Measure foreground volume by counting whole voxels in a byte or packed mask. Nonzero bytes count as foreground. `Self::count` returns the exact count before conversion to Float64, which can round counts above 2^53.

- `spacing` — Positive finite voxel sizes in XYZ order. Millimeters give cubic millimeters.

```rust
use chunkprocessing::{BinaryView, Shape};
let mask = BinaryView::bytes(&[0, 1, 255, 1], Shape::new([1, 2, 2])?)?;
assert_eq!(mask.volume([2., 3., 5.])?, 90.); // true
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

#### `BinaryView::cast_into`

```rust
pub fn cast_into<U: From<bool>>(
    self,
    dst: ViewMut<'_, U, D>,
) -> Result<(), ImageError>
```

Write the mask as numeric samples, using zero for background and one for foreground. Every nonzero byte is foreground. Packed rows are read directly without padding bits. Use `Self::copy_into` to change the storage of the mask itself.

- `dst` — A contiguous view of the same shape at the origin. Its sample type must implement `From<bool>`.

```rust
use chunkprocessing::{BinaryView, Shape, ViewMut};
let shape = Shape::new([3])?;
let src = BinaryView::bytes(&[2, 0, 255], shape)?;
let mut dst = [0_f32; 3];
src.cast_into(ViewMut::new(&mut dst, shape)?)?;
assert_eq!(dst, [1., 0., 1.]); // true
```

#### `BinaryView::saturating_cast_into`

```rust
pub fn saturating_cast_into<U: From<bool>>(
    self,
    dst: ViewMut<'_, U, D>,
) -> Result<(), ImageError>
```

Convert a logical mask to numeric samples. Zero and one already fit every numeric destination, so this is identical to `Self::cast_into`.

- `dst` — A contiguous view of the same shape at the origin.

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

#### `BinaryView::stretch_into`

```rust
pub fn stretch_into<U: Scalar>(
    self,
    input: [f64; 2],
    output: [f64; 2],
    dst: ViewMut<'_, U, D>,
) -> Result<(), ImageError>
```

Map background and foreground to numeric intensities without unpacking the mask. Apply `View::stretch_into` to the two logical UInt8 values once, then select the result for each pixel. Every nonzero byte means foreground.

- `input` — Finite increasing window. Use `[0., 1.]` to map the two levels directly.
- `output` — Numeric endpoints. For example, `[255., 0.]` draws dark foreground on a white background with the input window `[0., 1.]`.
- `dst` — Contiguous numeric output of the same shape at the origin.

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
pub enum Boundary<T = f64> {
    Reflect,
    Mirror,
    Nearest,
    Periodic,
    Constant(T),
}
```

Map samples outside the physical image. Interior chunk seams use real neighbors. A rectangular window in global coordinates must span any axis that wraps. For streamed local filters, the caller can instead supply wrapped neighbors in order, number the borrowed views locally and request only the center.

- `Reflect` — Reflect and repeat the edge sample.
- `Mirror` — Reflect about the edge sample without repeating it.
- `Nearest` — Clamp each coordinate to the nearest valid index.
- `Periodic` — Repeat the axis periodically. On an axis of length four, position −1 reads index 3 and position 4 reads index 0.
- `Constant` — Supply this sample outside the image. The default is constant zero.

#### `Boundary::map_constant`

```rust
pub fn map_constant<U>(self, convert: impl FnOnce(T) -> U) -> Boundary<U>
```

Convert a constant sample to a new type while preserving any index mapping.

- `convert` — Called once for a constant and never for a mapped boundary.

#### `Boundary::map`

```rust
pub fn map(self, index: i128, length: u64) -> Option<u64>
```

Map a signed sample position to an index on the physical image axis.

Positions inside the axis keep their index. Outside it, `Constant` returns `None` so the caller can supply the fill value, and `Reflect` folds the position back into the image, repeating each edge sample. An empty axis always returns `None`.

**Arguments**

- `index` — Signed sample position before applying the exterior rule.
- `length` — Physical length of this axis. Zero has no valid sample.

```rust
use chunkprocessing::Boundary;
assert_eq!(Boundary::<f64>::Periodic.map(-1, 4), Some(3)); // true
assert_eq!(Boundary::Constant(0.).map(-1, 4), None); // true
assert_eq!(Boundary::<f64>::Reflect.map(-1, 4), Some(0)); // true
assert_eq!(Boundary::<f64>::Reflect.map(4, 4), Some(3)); // true
assert_eq!(Boundary::<f64>::Reflect.map(5, 4), Some(2)); // true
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
assert_eq!(samples[0], Complex32::new(3., 4.)); // true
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

### `types::Curve`

```rust
pub struct Curve<P> {
    pub segments: Vec<Line<P>>,
}
```

A piecewise linear curve that may have several disconnected parts. Each segment carries its own endpoints so batches can be appended directly.

- `segments` — Segments in emission order. Adjacent entries need not share an endpoint.

#### `Curve::length`

```rust
pub fn length<const D: usize>(
    &self,
    spacing: [f64; D],
) -> Result<f64, ImageError>
where
    [Line<P>]: Length<D>,
```

Sum the physical lengths of the segments, leaving disconnected pieces separate. No extra segment closes the curve. An empty curve has length zero.

- `spacing` — Positive finite sample sizes in XY or XYZ order.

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

### `types::Line`

```rust
#[repr(C)]
pub struct Line<P> {
    pub a: P,
    pub b: P,
}
```

A finite straight segment including both endpoints. Use `crate::Point2` in a plane or `crate::Point3` in space.

- `a` — First endpoint.
- `b` — Second endpoint.

#### `Line::length`

```rust
pub fn length<const D: usize>(
    &self,
    spacing: [f64; D],
) -> Result<f64, ImageError>
where
    [Self]: Length<D>,
```

Measure the physical distance between the two endpoints of a finite segment. Coincident endpoints give zero.

- `spacing` — Positive finite sample sizes in XY or XYZ order.

### `types::Logic`

```rust
pub enum Logic {
    And,
    Or,
    Xor,
    Difference,
}
```

Combine corresponding bits of bytes or truth values of binary masks.

- `And` — Intersection.
- `Or` — Union.
- `Xor` — Exclusive or.
- `Difference` — Retain the left operand wherever the right is clear (A AND NOT B).

### `types::Matrix2`

```rust
#[repr(transparent)]
pub struct Matrix2<C>(pub [[C; 2]; 2]);
```

Two XY rows of a general 2×2 matrix. Each row gives one output coordinate of a linear map. Use four borrowed slices for a matrix field.

```rust
use chunkprocessing::{linear_algebra::Transform, Matrix2, Point2};
let rotation = Matrix2([[0., -1.], [1., 0.]]);
let mut p = Point2 { x: 2., y: 1. };
p.transform_in_place(rotation.with_translation([3., 0.]));
assert_eq!(p.xy(), [2., 2.]); // true
```

#### `Matrix2::transform`

```rust
pub fn transform(self, point: Point2<f64>) -> Point2<f64>
```

Apply the linear map to an XY point about the origin.

#### `Matrix2::determinant`

```rust
pub fn determinant(self) -> f64
```

Compute the signed area scale in Float64, assuming representable products.

#### `Matrix2::trace`

```rust
pub fn trace(self) -> f64
```

Sum the X and Y diagonal entries in Float64.

#### `Matrix2::determinant_into`

```rust
pub fn determinant_into(self, dst: &mut [f64]) -> Result<(), ImageError>
```

Write one signed determinant per matrix without a temporary field.

- `dst` — One Float64 per position. All component slices must match its length.

#### `Matrix2::trace_into`

```rust
pub fn trace_into(self, dst: &mut [f64]) -> Result<(), ImageError>
```

Sum the diagonals across a field of matrices.

- `dst` — One Float64 per position. All component slices must match its length.

#### `Matrix2::with_translation`

```rust
pub fn with_translation(self, translation: [f64; 2]) -> Affine2
```

Build an affine map that adds Cartesian offsets after the linear transformation.

### `types::Matrix3`

```rust
#[repr(transparent)]
pub struct Matrix3<C>(pub [[C; 3]; 3]);
```

Three XYZ rows of a general 3×3 matrix or field of matrices. Row i determines output component i when multiplying a column vector. The array can hold numbers or nine independently borrowed slices. Use `Self::trace` or `Self::determinant` for scalar entries. Their `_into` forms take a field and fill a caller-owned slice of results. A `SymmetricMatrix3` can be expanded with `Matrix3::from(symmetric)`.

```rust
use chunkprocessing::{linear_algebra::Transform, Matrix3, Point3};
let rotation = Matrix3([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]);
let mut point = Point3 { x: 2., y: 1., z: 3. };
point.transform_in_place(rotation);
assert_eq!(point.xyz(), [-1., 2., 3.]); // true
```

#### `Matrix3::transform`

```rust
pub fn transform(self, point: Point3<f64>) -> Point3<f64>
```

Apply the linear map to an XYZ point about the origin.

#### `Matrix3::determinant`

```rust
pub fn determinant(self) -> f64
```

Compute the signed volume scale of a Cartesian map in Float64. The cofactor expansion assumes representable products and sums.

#### `Matrix3::trace`

```rust
pub fn trace(self) -> f64
```

Sum the three diagonal entries in Float64.

#### `Matrix3::determinant_into`

```rust
pub fn determinant_into(self, dst: &mut [f64]) -> Result<(), ImageError>
```

Write one signed determinant per matrix without a temporary field.

- `dst` — One Float64 per position. All component slices must match its length.

#### `Matrix3::trace_into`

```rust
pub fn trace_into(self, dst: &mut [f64]) -> Result<(), ImageError>
```

Sum the diagonals across a field of matrices.

- `dst` — One Float64 per position. All component slices must match its length.

#### `Matrix3::with_translation`

```rust
pub fn with_translation(self, translation: [f64; 3]) -> Affine3
```

Build an affine map that adds Cartesian offsets after the linear transformation.

### `types::Operand`

```rust
pub enum Operand<'a, const D: usize> {
    Image(View<'a, f32, D>),
    Scalar(f32),
}
```

Supply an image or a broadcast scalar to `View::arithmetic_into`. Pass the image or number directly on the right. For a scalar on the left, call `Self::arithmetic_into` on `Operand::Scalar(value)`.

- `Image` — One value at each image position.
- `Scalar` — Reuse a single value at every position.

#### `Operand::arithmetic_into`

```rust
pub fn arithmetic_into(
    self,
    rhs: impl Into<Operand<'a, D>>,
    op: Arithmetic,
    dst: ViewMut<'_, f32, D>,
) -> Result<(), ImageError>
```

Apply arithmetic with this operand on the left, for example a constant divided by an image.

- `rhs` — A Float32 scalar or a contiguous image at the origin.
- `op` — Operation in left-to-right order.
- `dst` — Contiguous image at the origin. Its shape defines the extent for both operands.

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

### `types::Point2`

```rust
#[repr(C)]
pub struct Point2<T> {
    pub x: T,
    pub y: T,
}
```

A position in a plane, with named Cartesian coordinates.

- `x` — Position along X, the column axis.
- `y` — Position along Y, the row axis.

#### `Point2::xy`

```rust
pub fn xy(self) -> [T; 2]
```

Return the coordinates in Cartesian order for geometric calculations.

#### `Point2::yx`

```rust
pub fn yx(self) -> [T; 2]
```

Return the coordinates in row and column order for array indexing.

### `types::Point3`

```rust
#[repr(C)]
pub struct Point3<T> {
    pub x: T,
    pub y: T,
    pub z: T,
}
```

A position in three dimensions with named Cartesian coordinates.

Use `Point3<usize>` for voxel locations or `Point3<f64>` for continuous coordinates. `Self::xyz` and `Self::zyx` only change the component order. Both preserve the type, units and origin.

```rust
use chunkprocessing::types::Point3;

let point = Point3 { x: 3, y: 2, z: 1 };
assert_eq!(point.xyz(), [3, 2, 1]); // true
assert_eq!(point.zyx(), [1, 2, 3]); // true
```

- `x` — Position along X, the column axis.
- `y` — Position along Y, the row axis.
- `z` — Position along Z, the plane axis.

#### `Point3::xyz`

```rust
pub fn xyz(self) -> [T; 3]
```

Return the coordinates in Cartesian order `[x, y, z]` for geometric calculations.

#### `Point3::zyx`

```rust
pub fn zyx(self) -> [T; 3]
```

Return the coordinates in array order `[z, y, x]` for indexing a volume.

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

### `types::SaturatingFrom`

```rust
pub trait SaturatingFrom<T> {
    // Required method
    fn saturated(x: T) -> Self;
}
```

Convert one numeric sample using the same rules as `View::saturating_cast_into`. Integer destinations clamp to their range, round floating inputs to nearest with ties to even and map NaN to zero. Floating destinations use the ordinary floating conversion.

#### `SaturatingFrom::saturated`

```rust
fn saturated(x: T) -> Self
```

Convert one pixel using the destination’s saturation rules.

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

Use this bound for generic arithmetic on 8-, 16- or 32-bit integers and on `f32` or `f64`. For ordering and foreground tests alone, `OrderedSample` also supports 64-bit integers. Each operation defines its working precision and rounding. To convert an image explicitly, use `crate::View::saturating_cast_into`.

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

### `types::SurfaceMesh`

```rust
pub struct SurfaceMesh<T> {
    pub triangles: Vec<Triangle<T>>,
}
```

A surface represented by explicit triangular faces in Cartesian space. Each face carries its own vertices. The mesh needs no global vertex index.

- `triangles` — Triangles in emission order, suitable for `SurfaceMesh::surface_area`.

#### `SurfaceMesh::surface_area`

```rust
pub fn surface_area(&self, spacing: [f64; 3]) -> Result<f64, ImageError>
```

Sum the unsigned areas of all supplied faces without adding boundary caps. Repeated triangles count each time. An empty mesh gives zero.

- `spacing` — Positive finite sample sizes in XYZ order.

### `types::SymmetricMatrix2`

```rust
pub struct SymmetricMatrix2<C> {
    pub xx: C,
    pub xy: C,
    pub yy: C,
}
```

A symmetric XY matrix or a field of such matrices. The two off-diagonal entries share the same component, `xy`.

```rust
use chunkprocessing::SymmetricMatrix2;
let matrix = SymmetricMatrix2 { xx: 3., xy: 1., yy: 2. };
assert_eq!(matrix.trace(), 5.); // true
assert_eq!(matrix.determinant(), 5.); // true
```

- `xx` — X diagonal.
- `xy` — XY and YX.
- `yy` — Y diagonal.

#### `SymmetricMatrix2::transform`

```rust
pub fn transform(self, point: Point2<f64>) -> Point2<f64>
```

Multiply an XY point by this symmetric matrix.

#### `SymmetricMatrix2::eigenvalues_into`

```rust
pub fn eigenvalues_into(self, out: [&mut [f32]; 2]) -> Result<(), ImageError>
```

Write the two eigenvalues at each position, largest first, without computing directions. Both output slices must match the input length. Nonfinite matrices yield NaNs.

#### `SymmetricMatrix2::eigenvector_into`

```rust
pub fn eigenvector_into(
    self,
    index: usize,
    out: [&mut [f32]; 2],
) -> Result<(), ImageError>
```

Write one unit eigenvector per matrix into matching X and Y slices. Select 0 for the largest eigenvalue or 1 for the smallest. See `Self::eigen_into` for sign and nonfinite handling.

#### `SymmetricMatrix2::eigen_into`

```rust
pub fn eigen_into(self, out: [&mut [f32]; 6]) -> Result<(), ImageError>
```

Solve the XY matrix field in Float64. Write two descending eigenvalues followed by two XY direction pairs, one sample per input position. The largest absolute component is positive, with X winning ties. Nonfinite input gives six NaNs at that position.

#### `SymmetricMatrix2::eigen`

```rust
pub fn eigen(self) -> Result<([f64; 2], Matrix2<f64>), ImageError>
```

Diagonalize one finite XY matrix. Return descending eigenvalues and matching unit directions as rows. Equal roots use the X and Y axes.

#### `SymmetricMatrix2::determinant`

```rust
pub fn determinant(self) -> f64
```

Compute the signed determinant of one symmetric matrix in Float64.

#### `SymmetricMatrix2::trace`

```rust
pub fn trace(self) -> f64
```

Sum the diagonal entries in Float64. For a Hessian this is the Laplacian.

#### `SymmetricMatrix2::determinant_into`

```rust
pub fn determinant_into(self, dst: &mut [f64]) -> Result<(), ImageError>
```

Write one signed determinant per symmetric matrix.

- `dst` — One Float64 per position. All component slices must match its length.

#### `SymmetricMatrix2::trace_into`

```rust
pub fn trace_into(self, dst: &mut [f64]) -> Result<(), ImageError>
```

Write the trace at each position, for example to recover the Laplacian from Hessians.

- `dst` — One Float64 per position. All component slices must match its length.

#### `SymmetricMatrix2::from_array`

```rust
pub fn from_array([xx, xy, yy]: [C; 3]) -> Self
```

Build a matrix from its upper triangle in `[xx, xy, yy]` order.

#### `SymmetricMatrix2::into_array`

```rust
pub fn into_array(self) -> [C; 3]
```

Return the three independent entries in `[xx, xy, yy]` order.

#### `SymmetricMatrix2::as_slices`

```rust
pub fn as_slices<T>(&self) -> SymmetricMatrix2<&[T]>
where
    C: AsRef<[T]>,
```

Borrow the XX, XY and YY buffers as independent read-only sample slices.

#### `SymmetricMatrix2::as_mut_slices`

```rust
pub fn as_mut_slices<T>(&mut self) -> SymmetricMatrix2<&mut [T]>
where
    C: AsMut<[T]>,
```

Borrow all three component buffers for writing without copying samples.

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

`C` is the type of each component, such as `xx` or `xy`. For one matrix, `C` can be a single number such as `f64`. Use `Self::eigen` for one Float64 matrix and `Self::eigen_into`, `Self::eigenvalues_into` or `Self::eigenvector_into` for a field of borrowed Float32 slices.

```rust
use chunkprocessing::SymmetricMatrix3;

// One real matrix with rows [4, 1, 2], [1, 5, 3] and [2, 3, 6].
let matrix = SymmetricMatrix3::<f64> {
    xx: 4., xy: 1., xz: 2.,
            yy: 5., yz: 3.,
                    zz: 6.,
};
assert_eq!(matrix.into_array(), [4., 1., 2., 5., 3., 6.]); // true
```

For a field of matrices, `C` can be a buffer such as `Vec<f32>`. Each buffer holds one component across all voxels. For example, `xy[i]` is the XY entry of the matrix at voxel `i`. Component volumes share the same `[z, y, x]` spatial indexing. Use `Self::as_slices` or `Self::as_mut_slices` to lend the six buffers to a kernel without copying them.

- `xx` — X diagonal.
- `xy` — XY and YX.
- `xz` — XZ and ZX.
- `yy` — Y diagonal.
- `yz` — YZ and ZY.
- `zz` — Z diagonal.

#### `SymmetricMatrix3::transform`

```rust
pub fn transform(self, point: Point3<f64>) -> Point3<f64>
```

Multiply an XYZ point by this symmetric matrix.

#### `SymmetricMatrix3::eigenvalues_into`

```rust
pub fn eigenvalues_into(self, out: [&mut [f32]; 3]) -> Result<(), ImageError>
```

Write three descending algebraic eigenvalues per XX, XY, XZ, YY, YZ, ZZ sample. Nonfinite matrices yield NaNs locally. The six inputs and three outputs must have identical lengths. No workspace or heap allocation is needed.

**Arguments**

- `out` — One writable slice per eigenvalue, largest first.

#### `SymmetricMatrix3::eigenvector_into`

```rust
pub fn eigenvector_into(
    self,
    index: usize,
    out: Vector3<&mut [f32]>,
) -> Result<(), ImageError>
```

Write XYZ for the requested unit eigenvector (0 largest, 2 smallest). See `Self::eigen_into` for ordering, signs and exceptional values.

**Arguments**

- `index` — Direction index in descending eigenvalue order, 0 largest through 2 smallest.
- `out` — Writable X, Y and Z components of the selected unit direction.

#### `SymmetricMatrix3::eigen_into`

```rust
pub fn eigen_into(self, out: [&mut [f32]; 12]) -> Result<(), ImageError>
```

Solve a batch of XX, XY, XZ, YY, YZ, ZZ matrices in Float64. Write three descending Float32 eigenvalues followed by their three unit XYZ vectors. Largest absolute component positive, XYZ tie order. Repeated roots use coordinate axes for diagonal matrices or a fixed-order Jacobi basis. Nonfinite matrices yield twelve NaNs. All spans have equal active length.

**Arguments**

- `out` — Three descending eigenvalue slices followed by three XYZ direction triples, all of matching length.

#### `SymmetricMatrix3::eigen`

```rust
pub fn eigen(self) -> Result<([f64; 3], Matrix3<f64>), ImageError>
```

Compute eigenvalues and eigenvectors of a real symmetric three-by-three matrix.

Return eigenvalues in descending algebraic order and their corresponding unit eigenvectors as rows. The direction within a repeated eigenspace is not unique. Nonfinite entries return `ImageError::Kernel`. For many independent Float32 samples use `SymmetricMatrix3::eigen_into`.

#### `SymmetricMatrix3::determinant`

```rust
pub fn determinant(self) -> f64
```

Compute the signed determinant of one symmetric matrix in Float64.

#### `SymmetricMatrix3::trace`

```rust
pub fn trace(self) -> f64
```

Sum the diagonal entries in Float64. For a Hessian this is the Laplacian.

#### `SymmetricMatrix3::determinant_into`

```rust
pub fn determinant_into(self, dst: &mut [f64]) -> Result<(), ImageError>
```

Write one signed determinant per symmetric matrix.

- `dst` — One Float64 per position. All component slices must match its length.

#### `SymmetricMatrix3::trace_into`

```rust
pub fn trace_into(self, dst: &mut [f64]) -> Result<(), ImageError>
```

Write the trace at each position, for example to recover the Laplacian from Hessians.

- `dst` — One Float64 per position. All component slices must match its length.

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
assert_eq!(matrix.yz, 3.); // true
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
assert_eq!(xy, &[1., 3.]); // true
assert_eq!(xy.as_ptr(), field.xy.as_ptr()); // true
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
use chunkprocessing::derivatives::forstner_response3_into;

// Two voxels, each with its own XYZ vector and resulting matrix.
const VOXELS: usize = 2;
let mut t = SymmetricMatrix3 {
    xx: [0.; VOXELS], xy: [0.; VOXELS], xz: [0.; VOXELS],
    yy: [0.; VOXELS], yz: [0.; VOXELS], zz: [0.; VOXELS],
};
let output: SymmetricMatrix3<&mut [f32]> = t.as_mut_slices();
outer_product3_into(chunkprocessing::Vector3([&[2., 1.], &[-3., 0.], &[5., 1.]]), output)?;
assert_eq!(t.yz, [-15., 0.]); // true
let mut score = [0.; VOXELS];
forstner_response3_into(t.as_slices(), &mut score)?;
// Rank-one matrices have zero determinant.
assert_eq!(score, [0., 0.]); // true
```

### `types::Triangle`

```rust
#[repr(C)]
pub struct Triangle<T> {
    pub a: Point3<T>,
    pub b: Point3<T>,
    pub c: Point3<T>,
}
```

An ordered triangle with three Cartesian vertices. Surface extraction uses Float64 voxel coordinates. Use `Triangle::surface_area` with XYZ spacing to measure a face in physical units.

- `a` — First vertex of the oriented face.
- `b` — Second vertex in winding order.
- `c` — Third vertex in winding order.

#### `Triangle::surface_area`

```rust
pub fn surface_area(&self, spacing: [f64; 3]) -> Result<f64, ImageError>
```

Measure the unsigned physical area of one triangle, independent of winding. A collapsed triangle contributes zero.

- `spacing` — Positive finite sample sizes in XYZ order. Millimeters give square millimeters.

### `types::Unary`

```rust
pub enum Unary {
    Abs,
    Log,
    Sqrt,
    Square,
    ShiftScale(f32, f32),
    Invert(f32),
}
```

Single-input pointwise Float32 transform.

- `Abs` — Absolute value.
- `Log` — Natural logarithm.
- `Sqrt` — Square root.
- `Square` — Multiply the sample by itself.
- `ShiftScale` — Add the first parameter and multiply by the second.
- `Invert` — Subtract each sample from the supplied maximum.

### `types::Vector2`

```rust
#[repr(transparent)]
pub struct Vector2<C>(pub [C; 2]);
```

A vector or two independent component fields in Cartesian X, Y order. For an image gradient, supply X and Y destinations with the same YX shape.

#### `Vector2::magnitude_into`

```rust
pub fn magnitude_into(self, dst: &mut [f32]) -> Result<(), ImageError>
```

Write the Euclidean length of each XY vector to an equally long destination.

#### `Vector2::squared_magnitude_into`

```rust
pub fn squared_magnitude_into(self, dst: &mut [f32]) -> Result<(), ImageError>
```

Write the sum of squared XY components for each vector without taking a square root.

#### `Vector2::dot_into`

```rust
pub fn dot_into(
    self,
    reference: Vector2<f32>,
    dst: &mut [f32],
) -> Result<(), ImageError>
```

Dot each XY vector with one finite reference vector. All buffers must have equal lengths.

#### `Vector2::project_into`

```rust
pub fn project_into(
    self,
    basis: Matrix2<f32>,
    dst: Vector2<&mut [f32]>,
) -> Result<(), ImageError>
```

Apply a finite two-row matrix to an XY field, writing one independent buffer per row.

#### `Vector2::as_slices`

```rust
pub fn as_slices<T>(&self) -> Vector2<&[T]>
where
    C: AsRef<[T]>,
```

Borrow the Cartesian component buffers without copying any samples.

#### `Vector2::as_mut_slices`

```rust
pub fn as_mut_slices<T>(&mut self) -> Vector2<&mut [T]>
where
    C: AsMut<[T]>,
```

Lend the component buffers to a kernel as independent writable slices.

### `types::Vector3`

```rust
#[repr(transparent)]
pub struct Vector3<C>(pub [C; 3]);
```

Components in Cartesian order `[x, y, z]`, independent of spatial indexing.

For a gradient field, pass `Vector3([dx, dy, dz])`. Use the same `[z, y, x]` index in each component volume to read the vector at one voxel.

Use `Vector3<f32>` for one vector, `Vector3<&[f32]>` for three borrowed component buffers or `Vector3<ViewMut<f32, 3>>` for a gradient destination. The wrapper has the same layout as its array. The kernel checks the lengths or positions of the components, which can come from independent allocations.

Call `Self::as_slices` to get a borrowed field. Magnitudes, angles, projection and products with a fixed reference operate on `Vector3<&[f32]>`. `Self::cross_fields_into` also supports two Float64 fields.

```rust
use chunkprocessing::Vector3;
let field = Vector3([[3., 0.], [4., 0.], [0., 2.]]);
let mut lengths = [0.; 2];
field.as_slices().magnitude_into(&mut lengths)?;
assert_eq!(lengths, [5., 2.]); // true
```

#### `Vector3::magnitude_into`

```rust
pub fn magnitude_into(self, out: &mut [f32]) -> Result<(), ImageError>
```

Write the Euclidean length of each vector given separate XYZ components.

**Arguments**

- `out` — Writable result storage with one element per active input position.

#### `Vector3::project_into`

```rust
pub fn project_into(
    self,
    basis: Matrix3<f32>,
    dst: Vector3<&mut [f32]>,
) -> Result<(), ImageError>
```

Multiply each XYZ vector by a three-row basis into three output slices.

**Arguments**

- `basis` — Three XYZ basis rows. The result contains one dot product per row.
- `dst` — Three independent result slices in XYZ order, each covering the requested samples.

#### `Vector3::squared_magnitude_into`

```rust
pub fn squared_magnitude_into(self, out: &mut [f32]) -> Result<(), ImageError>
```

Sum the squares of corresponding XYZ components.

**Arguments**

- `out` — Writable result storage with one element per active input position.

#### `Vector3::dot_into`

```rust
pub fn dot_into(
    self,
    reference: Vector3<f32>,
    out: &mut [f32],
) -> Result<(), ImageError>
```

Take the dot product of each vector with the same reference vector.

**Arguments**

- `reference` — One finite reference vector in XYZ order, shared by every position.
- `out` — Writable result storage with one element per active input position.

#### `Vector3::cross_into`

```rust
pub fn cross_into(
    self,
    reference: Vector3<f32>,
    out: Vector3<&mut [f32]>,
) -> Result<(), ImageError>
```

Write each input vector crossed with the reference vector in XYZ order.

**Arguments**

- `reference` — One finite reference vector in XYZ order, shared by every position.
- `out` — Three independent result slices in XYZ order, each covering the requested samples.

#### `Vector3::angle_into`

```rust
pub fn angle_into(
    self,
    reference: Vector3<f32>,
    out: &mut [f32],
) -> Result<(), ImageError>
```

Write angles to a nonzero reference in radians. A near-zero input vector gives NaN.

**Arguments**

- `reference` — One finite reference vector in XYZ order, shared by every position.
- `out` — Writable result storage with one element per active input position.

#### `Vector3::cross_fields_into`

```rust
pub fn cross_fields_into(
    self,
    b: Vector3<&[T]>,
    dst: Vector3<&mut [T]>,
) -> Result<(), ImageError>
```

Write the right-handed cross product of two independently stored XYZ fields.

All nine spans must have the same length. Empty fields are valid. Float32 and Float64 use two separately rounded products per difference. Other Rust element types follow their own multiplication and subtraction rules. Use `Vector3::cross_into` for a constant Float32 reference vector.

**Arguments**

- `b` — Right XYZ field with one equal-length slice per component.
- `dst` — Three independent result slices in XYZ order, each covering the requested samples.

```rust
use chunkprocessing::Vector3;
let mut dst = Vector3([[0f64; 1]; 3]);
let x = Vector3([[1.], [0.], [0.]]);
x.as_slices().cross_fields_into(Vector3([&[0.], &[1.], &[0.]]), dst.as_mut_slices())?;
assert_eq!(dst.0, [[0.], [0.], [1.]]); // true
```

#### `Vector3::as_slices`

```rust
pub fn as_slices<T>(&self) -> Vector3<&[T]>
where
    C: AsRef<[T]>,
```

Borrow the Cartesian component buffers without copying any samples.

#### `Vector3::as_mut_slices`

```rust
pub fn as_mut_slices<T>(&mut self) -> Vector3<&mut [T]>
where
    C: AsMut<[T]>,
```

Lend the component buffers to a kernel as independent writable slices.

### `types::View`

```rust
pub struct View<'a, T, const D: usize> { /* private fields */ }
```

Borrow a 1D–4D image for reading, with optional gaps between rows, planes or volumes.

**Streaming and advanced methods** · [`View::surface_caps_into`](#viewsurface_caps_into) · [`View::zero_lines_into`](#viewzero_lines_into) · [`View::fast_extrema_into`](#viewfast_extrema_into) · [`View::scale_extrema_into`](#viewscale_extrema_into) · [`View::fast_extrema_into (2D)`](#viewfast_extrema_into-2d) · [`View::scale_extrema_into (2D)`](#viewscale_extrema_into-2d) · [`View::extrema_into`](#viewextrema_into) · [`View::extrema_into (2D)`](#viewextrema_into-2d) · [`View::marching_tetrahedra_padded`](#viewmarching_tetrahedra_padded) · [`View::marching_tetrahedra_padded_into`](#viewmarching_tetrahedra_padded_into) · [`View::zero_surface_into`](#viewzero_surface_into) · [`View::marching_tetrahedra_into`](#viewmarching_tetrahedra_into) · [`View::hessian_at_into`](#viewhessian_at_into) · [`View::hessian_at_into (2D)`](#viewhessian_at_into-2d) · [`View::accumulate_histogram_into`](#viewaccumulate_histogram_into) · [`View::accumulate_binned_into`](#viewaccumulate_binned_into) · [`View::strided`](#viewstrided)

#### `View::surface_caps`

```rust
pub fn surface_caps(self, iso: f64) -> Result<Vec<Triangle<f64>>, ImageError>
```

Generate only the additional triangles needed to close the selected region on the six image faces for visualization. Append them to `Self::marching_tetrahedra` output after measuring the open surface. Clipping uses the original samples so holes and disconnected regions are preserved. A singleton dimension has no volumetric cells.

- `self` — Same contiguous ZYX field as the measured surface.
- `iso` — Same finite level. Cap the side at or above this value.

#### `View::zero_lines`

```rust
pub fn zero_lines(self) -> Result<Curve<Point2<f64>>, ImageError>
```

Trace a signed image’s zero crossings as subpixel XY segments. Each square is split from top left to bottom right, matching the XY faces of `View::zero_surface`. A segment ends at each triangle edge. No exterior samples are added. Zero is on the nonnegative side.

- `self` — Contiguous origin-zero YX view with finite samples. A single row or column produces an empty curve.

```rust
use chunkprocessing::{Shape, View};
let src = View::new(&[-1, 3, -1, 3], Shape::new([2, 2])?)?;
let curve = src.zero_lines()?;
assert_eq!(curve.segments.len(), 2); // true
assert!(curve.segments.iter().all(|s| s.a.x == 0.25 && s.b.x == 0.25)); // true
```

#### `View::fast_extrema`

```rust
pub fn fast_extrema(
    self,
    kind: CriticalKind,
    threshold: f64,
) -> Result<Vec<Point3<usize>>, ImageError>
```

Find peaks and troughs in a 3D response image. A peak must exceed all its neighbors and a trough must be lower than all of them. A tie rejects the candidate even when it meets the inclusive threshold. Return zero-based `Point3` voxel locations in scan order (X fastest), excluding all six faces. Use `Point3::xyz` for Cartesian coordinates or `Point3::zyx` for indexing. Only the result list allocates. Use `fast_extrema_plane_into` for fixed storage.

- `self` — Contiguous Float32 volume at the origin.
- `kind` — Maximum or Minimum selects one polarity. Unknown selects both. Saddle and Degenerate require curvature and are rejected.
- `threshold` — Inclusive lower bound for peaks, upper bound for troughs, or lower bound on magnitude for Unknown. NaN selects nothing. Ignore NaN neighbors and exclude NaN centers.

```rust
use chunkprocessing::{geometry::CriticalKind, Shape, View};
let mut scores = [0_f32; 60];
scores[33] = 5.;
let src = View::new(&scores, Shape::new([3, 4, 5])?)?;
let peaks = src.fast_extrema(CriticalKind::Maximum, 5.)?;
assert_eq!(peaks[0].xyz(), [3, 2, 1]); // true
assert_eq!(peaks[0].zyx(), [1, 2, 3]); // true
```

#### `View::scale_extrema`

```rust
pub fn scale_extrema(
    self,
    lower: Option<View<'_, f32, 3>>,
    upper: Option<View<'_, f32, 3>>,
    contrast: f64,
) -> Result<Vec<Point3<usize>>, ImageError>
```

Find strict peaks and troughs at one scale of a 3D response pyramid. Return zero-based `Point3` locations at the current scale in scan order (X fastest), excluding all six spatial faces. Compare with 80 neighbors, or 53 at a scale endpoint. Ties fail, NaN centers fail and NaN neighbors do not veto. Only the result list allocates.

- `lower` — Previous volume, or None at the first scale.
- `self` — Response volume to test. All views must be contiguous at the origin and have the same shape.
- `upper` — Next volume, or None at the last scale. Supply at least one adjacent scale.
- `contrast` — Inclusive, finite, nonnegative lower bound on absolute response.

#### `View::fast_extrema (2D)`

```rust
pub fn fast_extrema(
    self,
    kind: CriticalKind,
    threshold: f64,
) -> Result<Vec<Point2<usize>>, ImageError>
```

Find strict peaks or troughs relative to eight XY neighbors, excluding the border. The inclusive threshold is a minimum for peaks, a maximum for troughs, or a minimum absolute response for Unknown. Ties reject a candidate.

#### `View::scale_extrema (2D)`

```rust
pub fn scale_extrema(
    self,
    lower: Option<View<'_, f32, 2>>,
    upper: Option<View<'_, f32, 2>>,
    contrast: f64,
) -> Result<Vec<Point2<usize>>, ImageError>
```

Find strict spatial extrema that also beat all nine neighbors in each adjacent scale. Supply at least one adjacent packed XY image and a finite nonnegative minimum absolute contrast.

#### `View::extrema`

```rust
pub fn extrema(self) -> Result<Vec<CriticalPoint>, ImageError>
```

Locate subpixel peaks, troughs, saddles and degenerate stationary points. Solve for a simultaneous zero of the centered XYZ partials in each tetrahedron, then classify the interpolated Hessian. No threshold or discrete peak is required. Flat regions and singular systems are skipped. Cells need a real one-sample halo on every face. Images with fewer than four samples along any axis give no hits.

- `self` — Finite contiguous ZYX scalar samples at local origin zero. Only the result vector allocates. Use `PlaneWindow::extrema_plane_into` for streaming.

```rust
use chunkprocessing::{geometry::CriticalKind, Shape, View};
let data: [f64; 64] = std::array::from_fn(|i| {
    let [x, y, z] = [i % 4, i / 4 % 4, i / 16].map(|v| v as f64);
    (x-1.25).powi(2) + (y-1.5).powi(2) + (z-1.75).powi(2)
});
let hits = View::new(&data, Shape::new([4; 3])?)?.extrema()?;
assert_eq!(hits[0].position.xyz(), [1.25, 1.5, 1.75]); // true
assert_eq!(hits[0].kind, CriticalKind::Minimum); // true
```

#### `View::extrema (2D)`

```rust
pub fn extrema(self) -> Result<Vec<CriticalPoint2>, ImageError>
```

Find isolated zeros of the interpolated XY gradient in a packed image. Search both triangles of every interior cell and classify each hit once. Images smaller than four samples on either axis have no interior cells.

#### `View::zero_surface`

```rust
pub fn zero_surface(self) -> Result<SurfaceMesh<f64>, ImageError>
```

Trace the zero level of a signed volume within its measured domain. Interpolate each sign-changing edge in Float64. Zero belongs to the nonnegative side. Skip collapsed faces and leave the perimeter open.

- `self` — Contiguous origin-zero ZYX view with finite samples. Singleton axes give an empty mesh. Use `zero_surface_plane_into` to bound output storage independently of the volume.

#### `View::marching_tetrahedra`

```rust
pub fn marching_tetrahedra(
    self,
    iso: f64,
) -> Result<Vec<Triangle<f64>>, ImageError>
```

Extract the measured level surface, leaving cuts at the image boundary open. Normals point out of the region at or above the level. Use `Self::surface_caps` separately if a closed display surface is desired.

- `self` — Finite, contiguous ZYX samples at local origin zero.
- `iso` — Finite level to locate by piecewise linear interpolation.

#### `View::hessian_at`

```rust
pub fn hessian_at(
    self,
    point: Point3<f64>,
) -> Result<SymmetricMatrix3<f64>, ImageError>
```

Evaluate the centered Hessian at a fractional location in a scalar volume. Only four neighboring Hessians are needed. Their barycentric weights follow the same tetrahedral subdivision as `Self::extrema`.

- `self` — Contiguous origin-zero ZYX scalar samples, with at least four per axis.
- `point` — Global XYZ position in the closed interval [1, length − 2] on each axis.

#### `View::hessian_at (2D)`

```rust
pub fn hessian_at(
    self,
    point: Point2<f64>,
) -> Result<SymmetricMatrix2<f64>, ImageError>
```

Interpolate the XY Hessian over the same triangular cells used by the stationary point detector. Supply finite sample coordinates in the closed interior [1,width−2] × [1,height−2]. The packed image must span at least four samples on each axis.

#### `View::histogram_into`

```rust
pub fn histogram_into(self, bins: &mut [u64]) -> Result<(), ImageError>
```

Count each integer intensity in this image, replacing the contents of `bins`.

Supply 256 counters for 8-bit pixels or 65,536 for 16-bit pixels. The first bin represents the minimum of the pixel type. Padding and unused capacity are skipped. A wrong bin count leaves the buffer unchanged.

```rust
use chunkprocessing::{Shape, View};

let view = View::new(&[0u8, 1, 1, 2, 1, 2], Shape::new([2, 3])?)?;
let mut bins = [0u64; 256];
view.histogram_into(&mut bins)?;
assert_eq!(&bins[..3], &[1, 3, 2]); // true
```

#### `View::binned_into`

```rust
pub fn binned_into(
    self,
    edges: &[f64],
    bins: &mut [u64],
) -> Result<(), ImageError>
```

Count finite pixels by intensity interval, replacing the contents of `bins`.

Supply one finite, strictly increasing left edge per counter, with at least one bin. An exact tie goes to the bin starting at that edge. The first and last bins include the lower and upper tails. Invalid edges or lengths leave the counters unchanged.

#### `View::arithmetic_into`

```rust
pub fn arithmetic_into(
    self,
    rhs: impl Into<Operand<'a, D>>,
    op: Arithmetic,
    dst: ViewMut<'_, f32, D>,
) -> Result<(), ImageError>
```

Combine this image with another image or a constant, sample by sample. Checked division rejects either sign of zero before writing any result.

- `rhs` — A Float32 value or a contiguous image of the same shape.
- `op` — Operation with this image on the left.
- `dst` — Contiguous result of the same shape. All images start at the origin.

```rust
use chunkprocessing::types::{Arithmetic, Operand, Shape, View, ViewMut};
let shape = Shape::new([2])?;
let image = View::new(&[2., 4.], shape)?;
let mut result = [0.; 2];
image.arithmetic_into(8., Arithmetic::Divide, ViewMut::new(&mut result, shape)?)?;
assert_eq!(result, [0.25, 0.5]); // true
Operand::Scalar(8.).arithmetic_into(image, Arithmetic::Divide, ViewMut::new(&mut result, shape)?)?;
assert_eq!(result, [4., 2.]); // true
```

#### `View::mask_into`

```rust
pub fn mask_into(
    self,
    mask: BinaryView<'_, D>,
    outside: T,
    dst: ViewMut<'_, T, D>,
) -> Result<(), ImageError>
```

Keep foreground samples and replace the background with a constant.

- `mask` — Matching byte or packed mask. Any nonzero byte selects the input. Packed rows are read directly, skipping padding bits.
- `outside` — Value to write at every background position.
- `dst` — Matching output. Both numeric views must be contiguous at the origin.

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

With a byte `crate::ViewMut`, scalar thresholds allow strided views. Image pairs require contiguous views. A `BinaryViewMut` accepts contiguous inputs and writes byte or packed output. Packed output uses at most 1 KiB of local mask storage.

All views must start at the origin and have the same shape. Unused trailing samples are ignored. Use `crate::Window::compare_into` to write part of an image or read across independently allocated views.

**Arguments**

- `rhs` — One value of type `T` (requires `Copy`) or another view with the same sample type and shape. A scalar is reused without allocating an image.
- `comparison` — Test the source sample against the right operand. With a NaN on either side only `NotEqual` passes.
- `dst` — A byte `ViewMut<u8, D>` or a `BinaryViewMut<D>` for either form. Each passing sample writes 1 and every other sample writes 0.

```rust
use chunkprocessing::{Comparison, BinaryViewMut, Shape, View};
let shape = Shape::new([3])?;
let a = View::new(&[2u8, 0, 255], shape)?;
let b = View::new(&[255u8, 0, 255], shape)?;
let mut mask = [0; 3];
a.compare_into(2, Comparison::Greater, BinaryViewMut::bytes(&mut mask, shape)?)?;
assert_eq!(mask, [0, 0, 1]); // true
a.compare_into(b, Comparison::Equal, BinaryViewMut::bytes(&mut mask, shape)?)?;
assert_eq!(mask, [0, 1, 1]); // true
```

#### `View::cast_into`

```rust
pub fn cast_into<U: From<T>>(
    self,
    dst: ViewMut<'_, U, D>,
) -> Result<(), ImageError>
```

Convert each sample using the destination’s From implementation. For example, every UInt16 intensity is exactly representable in Float32. For narrowing with saturation use `Self::saturating_cast_into`.

- `dst` — Matching numeric output. Both views must be contiguous at the origin. Unused capacity is ignored.

```rust
use chunkprocessing::{Shape, View, ViewMut};
let shape = Shape::new([2])?;
let src = View::new(&[0_u16, 65535], shape)?;
let mut dst = [0_f32; 2];
src.cast_into(ViewMut::new(&mut dst, shape)?)?;
assert_eq!(dst, [0., 65535.]); // true
```

#### `View::saturating_cast_into`

```rust
pub fn saturating_cast_into<U: SaturatingFrom<T>>(
    self,
    dst: ViewMut<'_, U, D>,
) -> Result<(), ImageError>
```

Convert each sample, clamping to the destination range for integer output. Floating inputs round to nearest with ties to even. NaNs become zero for integer output. Floating destinations use ordinary IEEE conversion.

- `dst` — Matching numeric output. Both views must be contiguous at the origin. Unused capacity is ignored.

#### `View::bitwise_into`

```rust
pub fn bitwise_into(
    self,
    rhs: Self,
    op: Logic,
    dst: ViewMut<'_, u8, D>,
) -> Result<(), ImageError>
```

Combine corresponding bits in two byte images, preserving all eight bits. For example, AND of 2 and 1 is 0. For foreground masks use `crate::BinaryView::logic_into`, where both values are true.

- `rhs` — Second byte image with the same shape.
- `op` — Bitwise operation. Difference computes `self & !rhs`.
- `dst` — Matching byte output. All views must be contiguous at the origin.

#### `View::bitwise_not_into`

```rust
pub fn bitwise_not_into(self, dst: ViewMut<'_, u8, D>) -> Result<(), ImageError>
```

Invert all eight bits in each input byte. For example, 1 becomes 254. To complement a mask use `crate::BinaryView::not_into`.

- `dst` — Matching byte output. Both views must be contiguous at the origin.

#### `View::range_into`

```rust
pub fn range_into(
    self,
    [lo, hi]: [f32; 2],
    dst: BinaryViewMut<'_, D>,
) -> Result<(), ImageError>
```

Select Float32 intensities in a closed interval and write a binary mask. NaN samples are outside. Reversed or NaN bounds give an empty selection.

- `[lo, hi]` — Inclusive lower and upper limits.
- `dst` — Matching byte or packed mask. Input must be contiguous at the origin.

#### `View::unary_into`

```rust
pub fn unary_into(
    self,
    op: Unary,
    dst: ViewMut<'_, f32, D>,
) -> Result<(), ImageError>
```

Transform each Float32 intensity independently.

- `op` — Transformation to apply. To limit intensities use `Self::clamp_into`.
- `dst` — Matching Float32 output. Both views must be contiguous at the origin.

#### `View::clamp_into`

```rust
pub fn clamp_into(
    self,
    [lo, hi]: [f32; 2],
    dst: ViewMut<'_, f32, D>,
) -> Result<(), ImageError>
```

Limit Float32 intensities by applying the lower bound first and the upper bound last. A NaN in any operand propagates. Infinities are valid bounds. For reversed bounds every non-NaN sample becomes the upper bound. When choosing between signed zeros, −0 precedes +0.

- `[lo, hi]` — Inclusive lower and upper bounds. Use `[0., f32::INFINITY]` to remove negative values.
- `dst` — Matching Float32 output. Both views must be contiguous at the origin.

#### `View::stretch_into`

```rust
pub fn stretch_into<U: Scalar>(
    self,
    input: [f64; 2],
    output: [f64; 2],
    dst: ViewMut<'_, U, D>,
) -> Result<(), ImageError>
```

Stretch the contrast of an image and convert to the destination type in one pass. Values outside the input interval clip to the corresponding output endpoint. Work in Float64 if either sample type is UInt32, Int32 or Float64, otherwise Float32. Round integer outputs to nearest even and saturate. NaN becomes zero for integer output. Invalid intervals and layouts leave the destination untouched.

- `input` — Finite, increasing window in source units. The width and scale must remain finite at working precision, with a positive width.
- `output` — Finite endpoints. Reverse them to invert contrast.
- `dst` — Matching numeric output. Both views must be contiguous at the origin.

```rust
use chunkprocessing::{Shape, View, ViewMut};
let shape = Shape::new([3])?;
let src = View::new(&[0_u16, 2048, 4096], shape)?;
let mut pixels = [0_u8; 3];
src.stretch_into([0., 4096.], [0., 255.], ViewMut::new(&mut pixels, shape)?)?;
assert_eq!(pixels, [0, 128, 255]); // true
```

#### `View::new`

```rust
pub fn new(data: &'a [T], shape: Shape<D>) -> Result<Self, ImageError>
```

Borrow a dense array at the origin. Extra capacity beyond the logical extents is ignored.

**Arguments**

- `data` — Contiguous samples in row-major order. Supply at least the product of the extents. Unused trailing capacity is allowed.
- `shape` — Logical dimensions in pixels, X last. Exclude padding and unused capacity.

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

**Streaming and advanced methods** · [`ViewMut::strided`](#viewmutstrided)

#### `ViewMut::new`

```rust
pub fn new(data: &'a mut [T], shape: Shape<D>) -> Result<Self, ImageError>
```

Borrow a dense array at the origin. Extra capacity beyond the logical extents is ignored.

**Arguments**

- `data` — Contiguous samples in row-major order. Supply at least the product of the extents. Unused trailing capacity is allowed.
- `shape` — Logical dimensions in pixels, X last. Exclude padding and unused capacity.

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

- [BinaryPlaneWindow](#typesbinaryplanewindow) · [Halo](#typeshalo) · [PlaneWindow](#typesplanewindow) · [View::accumulate_binned_into](#viewaccumulate_binned_into)
- [View::accumulate_histogram_into](#viewaccumulate_histogram_into) · [View::extrema_into](#viewextrema_into) · [View::extrema_into (2D)](#viewextrema_into-2d) · [View::fast_extrema_into](#viewfast_extrema_into)
- [View::fast_extrema_into (2D)](#viewfast_extrema_into-2d) · [View::hessian_at_into](#viewhessian_at_into) · [View::hessian_at_into (2D)](#viewhessian_at_into-2d) · [View::marching_tetrahedra_into](#viewmarching_tetrahedra_into)
- [View::marching_tetrahedra_padded](#viewmarching_tetrahedra_padded) · [View::marching_tetrahedra_padded_into](#viewmarching_tetrahedra_padded_into) · [View::scale_extrema_into](#viewscale_extrema_into) · [View::scale_extrema_into (2D)](#viewscale_extrema_into-2d)
- [View::strided](#viewstrided) · [View::surface_caps_into](#viewsurface_caps_into) · [View::zero_lines_into](#viewzero_lines_into) · [View::zero_surface_into](#viewzero_surface_into)
- [ViewMut::strided](#viewmutstrided) · [Window](#typeswindow)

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
assert_eq!(mask, [1, 1]); // true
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
assert_eq!(src.range(), 40..42); // true
assert_eq!(src.plane(41), Some(planes[1])); // true
```

**Streaming and advanced methods** · [`PlaneWindow::extrema_plane_into`](#planewindowextrema_plane_into) · [`PlaneWindow::hessian_plane_at`](#planewindowhessian_plane_at) · [`PlaneWindow::hessian_plane_at_into`](#planewindowhessian_plane_at_into) · [`PlaneWindow::plane`](#planewindowplane)

##### `PlaneWindow::extrema_plane_into`

```rust
pub fn extrema_plane_into<D: From<CriticalPoint>>(
    self,
    z: usize,
    first_cell: usize,
    dst: &mut [D],
) -> Result<ExtremaBatch, ImageError>
```

Locate subpixel stationary points between two consecutive planes. No derivative fields or heap storage are required. Results are in global XYZ coordinates. Each cell belongs to exactly one layer.

- `self` — Full XY planes at z−1, z, z+1 and z+2, borrowed independently.
- `z` — Global lower plane of the cell layer, from 1 to depth−3 inclusive.
- `first_cell` — Zero or the previous continuation for this layer.
- `dst` — At least six `CriticalPoint` records. Discard a failed batch.

##### `PlaneWindow::hessian_plane_at`

```rust
pub fn hessian_plane_at(
    self,
    point: Point3<f64>,
) -> Result<SymmetricMatrix3<f64>, ImageError>
```

Evaluate a subpixel Hessian from the same four-plane support as the extrema detector.

- `self` — Borrow planes z−1 through z+2 for the lower cell index z.
- `point` — Global XYZ sample coordinates. Use floor(Z) as z, except at the last supported sample where the preceding cell owns the point.

##### `PlaneWindow::hessian_plane_at_into`

```rust
pub fn hessian_plane_at_into(
    self,
    point: Point3<f64>,
    dst: &mut [f64; 6],
) -> Result<(), ImageError>
```

Write an interpolated Hessian using the four planes of `Self::hessian_plane_at`.

- `point` — Global fractional XYZ position in the supported cell layer.
- `dst` — XX, XY, XZ, YY, YZ, ZZ. Unchanged on error.

##### `PlaneWindow::new`

```rust
pub fn new(
    shape: Shape<3>,
    first_z: usize,
    planes: &'a [&'a [T]],
) -> Result<Self, ImageError>
```

Borrow consecutive XY planes starting at global `first_z`.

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

#### `View::accumulate_binned_into`

```rust
pub fn accumulate_binned_into(
    self,
    edges: &[f64],
    bins: &mut [u64],
) -> Result<(), ImageError>
```

Add finite pixels to existing interval counts using the edges of `Self::binned_into`. Keep the same edges across tiles. Discard partial counts on overflow.

#### `View::accumulate_histogram_into`

```rust
pub fn accumulate_histogram_into(
    self,
    bins: &mut [u64],
) -> Result<(), ImageError>
```

Add this image to the dense counts described by `Self::histogram_into`. Use disjoint tiles to count each sample once. Discard partial counts if a counter overflows.

#### `View::extrema_into`

```rust
pub fn extrema_into<D: From<CriticalPoint>>(
    self,
    first_cell: usize,
    dst: &mut [D],
) -> Result<ExtremaBatch, ImageError>
```

Scan a full volume for subpixel stationary points using fixed output storage.

- `self` — Same contiguous scalar volume as `Self::extrema`.
- `first_cell` — Start at zero, then resume at `ExtremaBatch::next_cell`.
- `dst` — Space for at least six `CriticalPoint` records. Discard failed batches.

#### `View::extrema_into (2D)`

```rust
pub fn extrema_into<D: From<CriticalPoint2>>(
    self,
    first_cell: usize,
    dst: &mut [D],
) -> Result<ExtremaBatch, ImageError>
```

Write subpixel XY extrema and saddles in YX cell order without allocating. Start with `first_cell = 0` and resume at the returned `next_cell`. Reserve at least two records in `dst`. Discard partial output on error.

#### `View::fast_extrema_into`

```rust
pub fn fast_extrema_into(
    self,
    kind: CriticalKind,
    threshold: f64,
    first_cell: usize,
    dst: &mut [Point3<usize>],
) -> Result<ExtremaBatch, ImageError>
```

Write strict voxel peaks or troughs into a reusable coordinate buffer.

- `kind`, `threshold` — Same rules as `Self::fast_extrema`.
- `first_cell` — Zero or `ExtremaBatch::next_cell`, counting only interior voxels, X fastest.
- `dst` — At least one XYZ point. Only the returned prefix changes.

#### `View::fast_extrema_into (2D)`

```rust
pub fn fast_extrema_into(
    self,
    kind: CriticalKind,
    threshold: f64,
    first_cell: usize,
    dst: &mut [Point2<usize>],
) -> Result<ExtremaBatch, ImageError>
```

Write strict XY peaks or troughs in scan order, using the same threshold as fast_extrema. Start at zero, then pass the returned next cell. Reserve at least one point.

#### `View::hessian_at_into`

```rust
pub fn hessian_at_into(
    self,
    point: Point3<f64>,
    dst: &mut [f64; 6],
) -> Result<(), ImageError>
```

Write the interpolated Hessian at an XYZ point into six caller-owned entries. Use `Self::hessian_at` for the same values as a symmetric matrix.

- `point` — Fractional coordinates with a one-sample stencil margin.
- `dst` — XX, XY, XZ, YY, YZ, ZZ. Unchanged on error.

#### `View::hessian_at_into (2D)`

```rust
pub fn hessian_at_into(
    self,
    point: Point2<f64>,
    dst: &mut [f64; 3],
) -> Result<(), ImageError>
```

Store the interpolated Hessian at an interior XY position in XX, XY, YY order.

#### `View::marching_tetrahedra_into`

```rust
pub fn marching_tetrahedra_into(
    self,
    iso: f64,
    first_cell: usize,
    dst: &mut [Triangle<f64>],
) -> Result<MeshBatch, ImageError>
```

Extract complete cells of an open isosurface into a reusable triangle buffer.

- `iso` — Finite level as in `Self::marching_tetrahedra`.
- `first_cell` — Zero or `MeshBatch::next_cell` in this volume.
- `dst` — At least 12 triangles. Discard a failed batch.

#### `View::marching_tetrahedra_padded`

```rust
pub fn marching_tetrahedra_padded(
    self,
    iso: f64,
) -> Result<Vec<Triangle<f64>>, ImageError>
```

Extract an isosurface from a scalar volume as ordered triangles in XYZ voxel coordinates. Split each cell into six tetrahedra, interpolating the level on crossing edges. A one-sample zero exterior closes positive-level objects at all six faces. The returned list can be large. For fixed storage use `marching_tetrahedra_padded_plane_into`.

- `self` — Contiguous finite samples at the origin in ZYX array order.
- `iso` — Finite isovalue. Values at or above it are inside. Ties can produce degenerate triangles, which are retained.

```rust
use chunkprocessing::{Shape, View};
let src = View::new(&[1_u8], Shape::new([1, 1, 1])?)?;
let faces = src.marching_tetrahedra_padded(0.5)?;
assert_eq!(faces.len(), 24); // true
```

#### `View::marching_tetrahedra_padded_into`

```rust
pub fn marching_tetrahedra_padded_into(
    self,
    iso: f64,
    first_cell: usize,
    dst: &mut [Triangle<f64>],
) -> Result<MeshBatch, ImageError>
```

Extract a padded isosurface one batch at a time, including the virtual zero border.

- `iso` — Finite level as in `Self::marching_tetrahedra_padded`.
- `first_cell` — Zero or `MeshBatch::next_cell` for this padded volume.
- `dst` — At least 12 triangles. Discard a failed batch.

#### `View::scale_extrema_into`

```rust
pub fn scale_extrema_into(
    self,
    lower: Option<View<'_, f32, 3>>,
    upper: Option<View<'_, f32, 3>>,
    contrast: f64,
    first_cell: usize,
    dst: &mut [Point3<usize>],
) -> Result<ExtremaBatch, ImageError>
```

Write strict scale-space extrema at this scale into a reusable coordinate buffer.

- `lower`, `upper` — Matching adjacent volumes. Supply at least one.
- `contrast` — Finite nonnegative absolute threshold as in `Self::scale_extrema`.
- `first_cell` — Zero or `ExtremaBatch::next_cell` for this scale.
- `dst` — At least one XYZ point. Only the returned prefix changes.

#### `View::scale_extrema_into (2D)`

```rust
pub fn scale_extrema_into(
    self,
    lower: Option<View<'_, f32, 2>>,
    upper: Option<View<'_, f32, 2>>,
    contrast: f64,
    first_cell: usize,
    dst: &mut [Point2<usize>],
) -> Result<ExtremaBatch, ImageError>
```

Write XY extrema across adjacent scales with the same contrast test as scale_extrema. Start at zero, resume at the next cell and reserve at least one point.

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
// Row and its padding.
assert_eq!(&mask[12..17], &[1, 0, 0, 99, 99]); // true
// Gap between planes.
assert_eq!(&mask[8..12], &[99; 4]); // true
```

#### `View::surface_caps_into`

```rust
pub fn surface_caps_into(
    self,
    iso: f64,
    first_cell: usize,
    dst: &mut [Triangle<f64>],
) -> Result<MeshBatch, ImageError>
```

Generate display caps in the same order as `Self::surface_caps`, using a fixed buffer.

- `iso` — Same finite level as the open surface.
- `first_cell` — Zero or `MeshBatch::next_cell` for this scan of the boundary.
- `dst` — At least four triangles. Discard a failed batch.

#### `View::zero_lines_into`

```rust
pub fn zero_lines_into(
    self,
    first_cell: usize,
    dst: &mut [Line<Point2<f64>>],
) -> Result<MeshBatch, ImageError>
```

Trace complete cells of the zero contour into a reusable segment buffer.

- `first_cell` — Zero or `MeshBatch::next_cell` for this image, X fastest.
- `dst` — At least two XY segments. Discard a failed batch.

#### `View::zero_surface_into`

```rust
pub fn zero_surface_into(
    self,
    first_cell: usize,
    dst: &mut [Triangle<f64>],
) -> Result<MeshBatch, ImageError>
```

Trace the open zero surface into caller storage with the same rules as `Self::zero_surface`.

- `first_cell` — Zero or `MeshBatch::next_cell` in this volume.
- `dst` — At least 12 triangles. Discard a failed batch.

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
// Row and its padding.
assert_eq!(&mask[12..17], &[1, 0, 0, 99, 99]); // true
// Gap between planes.
assert_eq!(&mask[8..12], &[99; 4]); // true
```

#### `types::Window`

```rust
pub struct Window<'a, T, const D: usize> { /* private fields */ }
```

Borrowed rectangular coverage within a logical domain. A kernel may read across adjacent owners.

**Streaming and advanced methods** · [`Window::slabs`](#windowslabs)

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
assert_eq!(window.row_from([0, 1]), Some(&[20, 30][..])); // true
assert_eq!(window.row_from([0, 3]), Some(&[40, 50][..])); // true
assert_eq!(window.row_from([0, 5]), None); // true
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
assert_eq!(mask, [0, 1]); // true
```
