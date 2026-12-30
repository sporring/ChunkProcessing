# ChunkProcessing API guide

ChunkProcessing provides synchronous numerical kernels for scientific images.
The caller owns image storage, output buffers, scheduling and lifetimes.
Kernels operate on a logical region, so the same computation can work on a
complete image or on borrowed chunks with the required neighborhood.
For full-volume convolution, Gaussian and box filtering, and structure
tensors, Rust can [manage temporary storage or reuse yours](#reuse-rust-filters).

This guide introduces those ideas through image-processing operations and
compares their Rust, Python and .NET calls. Start with the
[maximum filter in three languages](#maximum-in-three-languages), then read
[memory and coordinate conventions](#memory-and-coordinate-conventions).
For streamed input see [whole volumes and Z windows](#whole-volumes-and-z-windows).

Choose a language for signatures, argument meanings, workspace sizes and
special cases. Each reference follows the source documentation for that interface.

- [Rust](reference/rust.md) groups functions, types, methods and examples by module.
- [Python](reference/python.md) covers arrays, returned plans, windows and storage modules.
- [.NET](reference/dotnet.md) lists C# declarations, overloads and storage types.
- [TIFF, Zarr and HDF5](#readers-and-writers), with their separate interfaces.

This guide describes **v0.2.0 in development**. For the released packages use
the [v0.1.0 API guide](https://github.com/sporring/ChunkProcessing/blob/v0.1.0/docs/API.md).
The tables group operations by purpose. A dash means that the binding has no
corresponding public call. Names on the same row can have different defaults,
precision or workspace requirements. Check the linked contract before use.

## Spatial indices and Cartesian components

**Use ZYX to locate a voxel and XYZ to describe a vector at that voxel.**
In a dense volume, X varies fastest. Each component of a gradient can
occupy its own volume with the same shape and indexing.

| What you need | Order |
|---|---|
| Volume shape | `[depth, height, width]` |
| Voxel index | `[z, y, x]` |
| Gradient at that voxel | `[dx[z, y, x], dy[z, y, x], dz[z, y, x]]` |
| Independent entries of a [symmetric matrix](#named-symmetric-matrices-in-rust) | `[xx, xy, xz, yy, yz, zz]` |

Some [derivative calls](#derivative-component-order) return one result
per array axis. To use these results in Cartesian operations, reorder the
component references. The pixels stay in place.

## Rust modules

Use `Shape::new([depth, height, width])?` to validate the logical dimensions
of a volume once. Reuse the resulting `Shape<3>` for views, windows, FFT
plans and scratch queries. For a plane use `Shape::new([height, width])?`.
A `Region` adds a global origin to a shape. Each axis includes the origin
and excludes the end, just like a Rust range `origin..end`. Adjacent regions
such as `0..8` and `8..16` share no samples. A view borrows the storage.
Strides, offsets and radii remain arrays. Pass a
view's `shape()` directly when another operation needs those dimensions.

Numerical operations share `ImageError`. Use `?` to return a validation
failure to the caller. For example, this function checks the layout,
constructs a ball and applies dilation with a single error type.

```rust
use chunkprocessing::{Ball, ImageError, Shape, View, ViewMut};

fn dilate(src: &[u8], shape: Shape<3>, radius: u32, dst: &mut [u8])
    -> Result<(), ImageError>
{
    let input = View::new(src, shape)?;
    let output = ViewMut::new(dst, shape)?;
    Ball::new(radius)?.dilate(input, &mut [], output)
}
```

The caller can match on `ImageError::Radius` for an unsupported radius or
`ImageError::Buffer` for a short buffer. See the [validation errors](../spec/windows.md#propagating-rust-validation-errors)
for the distinction between an invalid window and missing input coverage.

Start with `chunkprocessing::` and follow the [source tree](../crates/chunkprocessing/src).
For example, `convolution::convolve_into` and `convolve_into`
refer to the same function. The shorter imports are Rust re-exports and
add no dispatch, copies or allocations.

| Module | Operations |
|---|---|
| `types` | Borrowed views, windows, shapes, boundary rules (`Boundary`), pointwise operators, clamping, stretching, scalar conversions, binary images, `Vector3`, `SymmetricMatrix3` and complex samples. Common types such as `View` also live at the crate root. |
| `convolution` | Fixed kernels, axis passes, correlation, Gaussian smoothing and box filters |
| `derivatives` | Finite differences, Gaussian derivatives, gradients, Hessians, Laplacians, Sobel, structure tensor fields and their eigenpairs |
| `median` | Exact cubic median on active axes and scratch sizing |
| `morphology` | Extrema, structuring elements, footprint filters, connected components, bounding boxes and distance transforms |
| `resampling` | Resize, interpolation, spline coefficients and spatial transforms |
| `noise` | `RandomGenerator` for ordered draws |
| `color` | Split, join, scale and map RGB channels |
| `linear_algebra` | XYZ vector operations, outer products, PCA and symmetric eigensystems |
| `reductions` | Histograms, ordered equalization, scalar statistics and projections |
| `keypoints`, `registration` | Detector response fields, spatial and scale extrema, point matching and alignment |
| `fft` | Complex sample operations. Enable the `fft` feature for `fft::Plan` and dense transform functions. |

A detector response combines the components at each pixel. Selecting
strict maxima then needs neighbors in space or scale. These calls stay in
`keypoints` so their required planes and output indices are clear. A
histogram or sum can instead combine partial results across disjoint regions.

### Vector fields and complex samples

`types::Vector3<C>` names the array `[C; 3]` in XYZ order. The crate
root also exports `Vector3`. A single vector can use `Vector3<f32>`.
A field can borrow one slice per component. The same index in all
three slices identifies one voxel.

```rust
use chunkprocessing::{linear_algebra::magnitude_into, Vector3};

let field: Vector3<&[f32]> = [&[3., 0.], &[4., 0.], &[0., 2.]];
let mut lengths = [0.; 2];
magnitude_into(field, &mut lengths)?;
assert_eq!(lengths, [5., 2.]);
```

Passing `[x, y, z]` directly works too. Each kernel validates the component
lengths or view positions. No interleaving or allocation is required.

To adjust RGB colors, pass one 256-entry byte lookup table per channel in
red, green, blue order. The pixels stay interleaved. Rust borrows the tables
individually, so channels can share a curve.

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

In .NET, `Native.MapRgbInto` takes the three tables consecutively in one
768-byte span, in the same RGB order.

Use `types::Complex<T>` to store real and imaginary components together.
`Complex32` uses two Float32 fields, `re` and `im`, and `Complex64` uses
two Float64 fields. The `fft` module exports the same types. Use `Complex32`
for both spectral helpers and transforms so they can share one buffer.

For one sample use `Complex32::new(real, imaginary)` or
`Complex32::from_polar(magnitude, phase)`. For two Float64 channels,
use one of the following helpers to fill an existing `Complex32` buffer
in a single pass. All three slices must have the same length.

```rust
use chunkprocessing::types::{complex_from_cartesian_into, complex_from_polar_into, Complex32};

let mut samples = [Complex32::default(); 2];
complex_from_cartesian_into(&[3., 1.], &[4., -2.], &mut samples)?;
assert_eq!(samples[0], Complex32::new(3., 4.));

// Angles are in radians. Evaluate the polar conversion before rounding to Float32.
complex_from_polar_into(&[2., 1.], &[0., std::f64::consts::PI], &mut samples)?;
assert_eq!(samples[0], Complex32::new(2., 0.));
```

Both helpers work without the `fft` feature and allocate no temporary storage.

## Build from source

Use a current stable Rust toolchain from the repository root. The Rust
core runs directly. Python and .NET need the shared library from the
same checkout. Installed packages resolve their native libraries automatically.
For a source build, use the explicit setup below.
The command below builds the numerical library. For file I/O, follow
the [separate storage builds](#readers-and-writers).

```sh
cargo build --release --locked -p chunkprocessing-ffi
```

| System | Shared library in `target/release` |
|---|---|
| Linux | `libchunkprocessing_ffi.so` |
| macOS | `libchunkprocessing_ffi.dylib` |
| Windows | `chunkprocessing_ffi.dll` |

### Python

Use an environment with NumPy. In a POSIX shell set the path once before
starting Python. This example uses Linux. Substitute the filename above
on macOS.

```sh
export PYTHONPATH="$PWD/bindings/python"
export CHUNKPROCESSING_LIB="$PWD/target/release/libchunkprocessing_ffi.so"
python -m pydoc chunkprocessing
```

On Windows use PowerShell.

```powershell
$env:PYTHONPATH = "$PWD/bindings/python"
$env:CHUNKPROCESSING_LIB = "$PWD/target/release/chunkprocessing_ffi.dll"
python -m pydoc chunkprocessing
```

Use `import chunkprocessing as cp` and `help(cp.median_plan)`.
The [Python module](../bindings/python/chunkprocessing.py) documents the
arguments and results of all public functions. Use `python -m pydoc -w chunkprocessing`
for a local HTML copy. Module calls keep their first successful numerical
library. Restart the interpreter after replacing a binary in place.

#### Selecting a numerical library

Adapters can select a library before allocating an output or reading samples.
The returned backend has the same numerical methods and plan factories as
the module. Keep it for subsequent calls.

```python
import chunkprocessing as cp
import numpy as np

try:
    backend = cp.open_backend()
except cp.BackendUnavailableError:
    backend = None  # The host can choose its fallback here.

if backend is not None:
    volume = np.arange(60, dtype=np.uint16).reshape(3, 4, 5)
    result = np.empty_like(volume)
    backend.validate_sampling_source(volume)
    backend.maximum_into(volume, result)
```

An explicit `open_backend(path)` takes precedence over the current
`CHUNKPROCESSING_LIB`, then the wheel asset. A bad override raises an
availability error. A new selection cannot redirect existing objects or
plans. Keep execution outside the availability handler. Never retry a failed
write. `validate_sampling_source` checks the source metadata for point
sampling and returns the same array. It neither reads pixels nor certifies
the input for other filters.

Python `API_REVISION` describes the wrapper. For revision 5 features,
first require `getattr(cp, "API_REVISION", 0) >= 5`. Opening the backend
checks native ABI 3, a sufficient native revision and the full set of
required symbols once per cached selection. See the [revision 5 contract](../spec/python.md#selecting-a-numerical-backend)
and [dtype tables](../spec/scalar-types.md) for supported combinations.

### .NET

Reference [ChunkProcessing.csproj](../bindings/dotnet/ChunkProcessing.csproj)
from a .NET 10 project. For a local C# console example, create a project
outside the checkout and substitute its path for `path/to/App.csproj`.

```sh
dotnet add path/to/App.csproj reference bindings/dotnet/ChunkProcessing.csproj
dotnet build path/to/App.csproj -c Release
```

Copy the shared library beside the application's executable in
`bin/Release/net10.0`. Replace `Program.cs` with the C# example below and
run `dotnet run --project path/to/App.csproj -c Release`.
The assembly's XML documentation supplies member help to C# and F#
editors. The [F# tests](../bindings/dotnet/scalar.fsx) show additional span calls.
`Native.ApiRevision` identifies the managed numerical contract.
`Native.IsAvailable` caches the checks for loading, ABI 3, minimum
native API revision 5 and all managed numerical imports. Read
`Native.UnavailableReason` on failure. Always pair
the wrapper with its native build. Check the [binding contract](../spec/bindings.md)
before integrating a new build.

### Rust

Add `chunkprocessing = { path = "/path/to/ChunkProcessing/crates/chunkprocessing" }`
under `[dependencies]` in your application's Cargo.toml. The safe Rust
crate uses `num-complex` for shared complex storage. Enable `features = ["fft"]`
for Fourier transforms. The shared library enables these automatically.
From this checkout run
`cargo doc --locked --no-deps -p chunkprocessing --features fft --open` for the full
rustdoc reference. The [crate root](../crates/chunkprocessing/src/lib.rs)
lists the modules and re-exports.

`View` borrows a single buffer for reading and `ViewMut` borrows one
exclusively for writing. A [`Window`](../spec/windows.md) lets a kernel
read across several views. Each view retains its own origin in the logical image.

Use `View::new` or `ViewMut::new` for dense storage. If one buffer has
gaps between rows, planes or volumes, use `strided` with a step in
elements for each axis. For example, a ZYX shape of `[2, 2, 3]` with
strides `[12, 5, 1]` has rows starting at offsets 0 and 5 in the first
plane and 12 and 17 in the second. X must be contiguous. Each outer step
must cover the inner axes including their gaps. For independently
allocated planes, use `Window::slabs`.

`window.row_from([z, y, x])` borrows consecutive samples starting at
that coordinate and ending at the current view's right edge. If the row
continues in another view, advance X by the returned length and call
again. A coordinate outside the window's coverage returns `None`.

For paired operations the short Rust name takes a complete view. The
windowed form lives alongside it. Insert `_windowed` before `_into`,
as in `convolve_windowed_into`. For fixed, separable, Gaussian and box
kernels, use `convolve` on a view or `convolve_windowed` on a window.
For a structure tensor, use `apply` or `apply_windowed`.
The windowed method takes caller-owned scratch. See [paired operations](#paired-operations)
for the complete list.

### Reuse Rust filters

Whole-image calls manage scratch automatically. For example,
`median::median_into(src, radius, dst)` uses the preferred selection buffer.
For explicit control, insert `_with_workspace` before `_into`, as in
`median::median_with_workspace_into(src, radius, work, dst)`. You still supply the destination. For repeated calls, you can
allocate or rent workspace once and pass it to the same numerical kernel.
Prepared windowed calls take workspace so the streaming host can
control peak memory.

| Prepared filter | Automatic workspace | Caller workspace |
|---|---|---|
| Fixed, separable, Gaussian or box kernel | `kernel.convolve(src, dst)` | `kernel.convolve_with_workspace(src, work, dst)` |
| Structure tensor or dense differential operator | `filter.apply(src, components)` | `filter.apply_with_workspace(src, work, components)` |
| Rectangle, ball or sparse footprint | `filter.dilate(src, dst)` | `filter.apply_with_workspace(src, Operation::Dilation, work, dst)` |
| Spline interpolation | `spline.resample_into(src, mapping, dst)` | `spline.resample_with_workspace_into(src, mapping, work, dst)` |

For example, the following calls produce the same result. The second
keeps the workspace available for the next image of the same shape.

```rust
use chunkprocessing::{Kernel, Shape, View, ViewMut};

let shape = Shape::new([1, 1, 3])?;
let src = View::new(&[1u16, 3, 5], shape)?;
let kernel = Kernel::separable([&[0.5f32], &[2.], &[1.]])?;
let mut out = [0; 3];
kernel.convolve(src, ViewMut::new(&mut out, shape)?)?;
assert_eq!(out, [0, 4, 4]); // Each pass rounds to the sample type.

let mut work = vec![0; kernel.required_workspace(shape)?];
kernel.convolve_with_workspace(src, &mut work, ViewMut::new(&mut out, shape)?)?;
```

The [Rust argument order](../spec/operations/argument-order.md) puts
the source first and destination last for out-of-place kernels. Place any
operation parameters after the source and scratch immediately before the
destination. A named method selects a particular operation. Use `apply`
when the operation comes from a pipeline or the plan already specifies it.

| Prepared filter | Named call | Dynamic or planned call |
|---|---|---|
| Byte or packed binary plane | `line.erode(src, z, dst)`, `line.dilate(src, z, dst)` | `line.apply(src, op, z, dst)` |
| Rectangle, ball or sparse footprint | `filter.minimum(src, dst)` | `filter.apply(src, op, dst)` |
| [Dense differential operator](#dense-differential-operators-in-rust) | | `operator.apply(src, components)` |
| Dense equalizer | | `plan.apply(src, dst)` |

A `Rectangle` describes the **footprint**. The views describe the
**image**. For example, the following footprint spans two adjacent
samples along X on a four-sample image. At each position, maximum looks
right and dilation looks left.

```rust
use chunkprocessing::{Shape, morphology::Rectangle, Boundary, View, ViewMut};

let rect = Rectangle {
    size: [1, 1, 2], anchor: [0; 3], boundary: Boundary::Nearest, cval: 0u16,
};
let dims = Shape::new([1, 1, 4])?;
let src = View::new(&[2, 7, 1, 5], dims)?;
let mut dst = [0; 4];
rect.maximum(src, ViewMut::new(&mut dst, dims)?)?;
assert_eq!(dst, [7, 7, 5, 5]);
rect.dilate(src, ViewMut::new(&mut dst, dims)?)?;
assert_eq!(dst, [2, 7, 7, 5]);
```

All supported rectangle operations use the same scratch length. For a
sparse `Neighborhood`, query `required_workspace(op, src.shape())` for each
operation. Both require equal, contiguous input and output shapes.
Sparse median uses one machine-word row offset per vote. Compound morphology
tracks one key per flat cache slot or two words per non-flat slot.
Up to 128 entries fit in a local table (at most 2 KiB on 64-bit targets).
Above that size the kernel allocates one table per call. This metadata is
separate from the pixel scratch returned by the workspace query.
Use `rank(src, op, dst)` for supported mixed-type results. See
[footprint methods](../spec/operations/array-filters.md#rust-and-private-abi)
for the full list and [structured morphology](../spec/operations/wide-morphology.md)
for non-flat heights.

### Ball morphology in Rust

Choose the geometry once. A ball is independent of the sample type.
The dense methods share the rectangle calling convention.

```rust
use chunkprocessing::{Shape, Ball, View, ViewMut};

let ball = Ball::new(1)?;
let mut pixels = [0u16; 27];
pixels[13] = 1;
let shape = Shape::new([3; 3])?;
let src = View::new(&pixels, shape)?;
let mut out = [0; 27];
ball.dilate(src, ViewMut::new(&mut out, shape)?)?;
assert_eq!(out.iter().sum::<u16>(), 7);
```

At radius one the exact ball covers seven voxels. Select the faster
directional algorithm with `let approx = ball.approximate();`. The
zonohedral approximation covers eight with a half-grid anchor. Use
`approx.required_workspace(...)` and `approx.passes(...)` for that algorithm.
Both support radii 0–32 and zero exterior. Use `ball.xy()` for independent slices.
A single exact dilation or erosion uses no scratch. A resident multi-pass
operation needs one temporary volume. Supply it with `apply_with_workspace` to reuse storage.

For packed masks, give the views the full ZYX shape in pixels. The ball
defines the neighborhood and can be reused across image sizes. This example
dilates pixel 63 into pixels 62 and 64. Pixel 64 occupies the low bit of
the second `u64`.

```rust
use chunkprocessing::{Ball, BinaryFilter, BinaryView, BinaryViewMut, Shape};
let shape = Shape::new([1, 1, 65])?;
let packed_mask = [1u64 << 63, 0];
let src = BinaryView::packed(&packed_mask, shape)?;
let mut result = [0; 2];
let dst = BinaryViewMut::packed(&mut result, shape)?;
let ball = Ball::new(1)?;
let filter = BinaryFilter::Dilate;
ball.apply_packed(src, filter, dst)?;
assert_eq!(result, [3 << 62, 1]);
```

To stream masks, iterate `for (op, pass) in ball.passes(filter)`.
Borrow the planes in `pass.input_range(op, depth, z)?` and call
`pass.apply(src, op, z, dst)` for either storage format. Use the same
representation for input and output. A pass never converts the mask.

| Storage | Borrowed input planes | Writable YX plane |
|---|---|---|
| One byte per pixel, values 0 or 1 | `BinaryPlaneWindow::bytes(shape, first_z, planes)?` | `BinaryViewMut::bytes(out, plane)?` |
| One bit per pixel, low bit first | `BinaryPlaneWindow::packed(shape, first_z, planes)?` | `BinaryViewMut::packed(out, plane)?` |

Both shapes count pixels. Each packed row occupies `ceil(width / 64)`
values of type `u64`. Keep unused high bits zero. For an existing table
of owners such as `Vec<Vec<u8>>`, use `BinaryPlaneWindow::from_byte_owners`
or its packed counterpart `from_packed_owners` to borrow it directly.

Forward the input when there are no passes. The host can reuse planes as
soon as their last consumer finishes. See the [ball contract](../spec/operations/binary-morphology.md)
for support and pass order. The dedicated .NET and Python ball calls
select the approximation.

### Borrow full XY planes in Rust

Use a [plane window](../spec/windows.md#full-xy-plane-windows) to borrow
consecutive slices for binary morphology, fixed or axis convolution, median,
gradient, Hessian and Laplacian. Pass the global `Shape<3>` in ZYX order,
the global index of the first slice and the slice table. The first index and
the requested output `z` use `usize`. Extents use `u64`. Only the borrowed
planes need to fit in memory. Both `BinaryPlaneWindow` and `PlaneWindow` expose
the full volume dimensions through `shape()`.

```rust
use chunkprocessing::{Ball, BinaryPlaneWindow, BinaryViewMut, Shape};

let planes: [&[u8]; 3] = [&[0, 0], &[1, 0], &[0, 1]];
let src = BinaryPlaneWindow::bytes(Shape::new([100, 1, 2])?, 40, &planes)?;
let plane = Shape::new([1, 2])?;
let line = Ball::new(1)?.approximate().decompose().nth(2).ok_or("missing Z pass")?; // +Z
let mut dst = [0; 2];
for z in [40, 41] {
    line.dilate(src, z, BinaryViewMut::bytes(&mut dst, plane)?)?;
    // Consume this output before reusing dst.
}
assert_eq!(dst, [1, 1]);
```

This pass reads Z and Z + 1. The input covers `40..43`, so a request for
output 42 would fail before writing. Query `line.input_range(BinaryOp::Dilate, depth, z)`
for the minimum planes to retain. Reuse an existing wider window when
those buffers are already live. For a numerical table such as `Vec<Vec<f32>>`,
use `PlaneWindow::from_owners(shape, first_z, &owners)` to borrow it
directly. Each constructor checks plane lengths once. The caller
supplies consecutive planes in ascending order. Slice addresses alone
cannot identify a reordered table. The .NET and private C calls still
take the exact clipped interval with global indices on each plane.

For fixed convolution, lend the kernel as a contiguous `View` with its own
odd ZYX dimensions. For example, three Z taps can be shared across calls.

```rust
use chunkprocessing::{convolve_plane_into, PlaneWindow, Shape, View};

let shape = Shape::new([100, 1, 2])?;
let planes: [&[f32]; 3] = [&[1., 2.], &[3., 4.], &[5., 6.]];
let src = PlaneWindow::new(shape, 40, &planes)?;
let taps = [0.25, 0.5, 0.25];
let kernel = View::new(&taps, Shape::new([3, 1, 1])?)?;
let mut dst = [0.; 2];
convolve_plane_into(src, 41, kernel, &mut dst)?;
assert_eq!(dst, [3., 4.]);
```

For an axis pass confined to one XY plane, use
`convolve_xy_plane_into(src, axis, taps, boundary, dst)` with matching
`View<f32, 2>` and `ViewMut<f32, 2>`. Choose any [physical boundary rule](../spec/operations/boundary.md)
for this pass and the explicit XY derivative stencils. For example,
`Boundary::Nearest` repeats the nearest edge sample. These derivative
stencils use zero beyond the supplied Z domain. Registration's
`slice_shift(fixed, moving, radius, fraction)` similarly infers the common
shape from two input views. These calls require contiguous planes at the
origin and ignore unused capacity. Strict keypoint selectors take the
common `Shape<2>` once for all the response planes.

## Maximum in three languages

For each output voxel take the greatest value in the centered 3 × 3 × 3
neighborhood. Reflect at physical boundaries. These examples use 105
UInt16 samples, 210 bytes each for input and output and no image scratch.
A single bright voxel produces a bright cube of 27 voxels.

### Python with NumPy

```python
import numpy as np
import chunkprocessing as cp

src = np.zeros((3, 5, 7), dtype=np.uint16)
src[1, 2, 3] = 100
dst = np.empty_like(src)
assert cp.maximum_into(src, dst) is dst
assert np.count_nonzero(dst) == 27
```

### Rust with borrowed views

For a complete image, pass a `View` directly to `maximum_into`. For partial
outputs from a complete contiguous buffer, reuse `Window::whole` with
`maximum_windowed_into`. Use `Window::singleton(domain, view)` to borrow
one view, including a strided view or a subregion at a global offset.
A one-view slab list or a valid one-cell grid uses the same representation.
When streaming, rebuild the window as its owners change and
release buffers at last use. Each output must have its required halo.

```rust
use chunkprocessing::{Shape, maximum_into, ImageError, View, ViewMut};

fn main() -> Result<(), ImageError> {
    let shape = Shape::new([3, 5, 7])?;
    let mut src = [0u16; 105];
    src[(5 + 2) * 7 + 3] = 100;
    let mut dst = [0u16; 105];
    maximum_into(View::new(&src, shape)?, [true; 3],
                 ViewMut::new(&mut dst, shape)?)?;
    assert_eq!(dst.iter().filter(|&&v| v != 0).count(), 27);
    Ok(())
}
```

### C# with spans

```csharp
using System;
using System.Linq;
using ChunkProcessing;

var shape = new Shape3(3, 5, 7);
var src = new ushort[105];
src[(5 + 2) * 7 + 3] = 100;
var dst = new ushort[src.Length];
Native.MaximumInto(shape, src, dst);
if (dst.Count(v => v != 0) != 27) throw new Exception("Unexpected maximum");
```

For F# the same .NET method accepts explicit spans over managed arrays.

```fsharp
open System
open ChunkProcessing

let src = Array.zeroCreate<uint16> 105
let dst = Array.zeroCreate<uint16> src.Length
src[(5 + 2) * 7 + 3] <- 100us
Native.MaximumInto(Shape3(3UL, 5UL, 7UL), ReadOnlySpan<uint16>(src), dst.AsSpan())
if (dst |> Array.filter ((<>) 0us) |> Array.length) <> 27 then
    failwith "Unexpected maximum"
```

### Common calls at a glance

These call patterns use the same UInt16 volume as above. In Rust, import
the crate's re-exports, set `v = View::new(&src, shape)?` and create
a fresh `view = ViewMut::new(&mut dst, shape)?` for each output.
Propagate errors with `?` in a compatible function. In .NET, `shape` is a
`Shape3`. Use a separate Boolean or byte destination for `mask`.

| Task | Python | C# | Rust |
|---|---|---|---|
| Threshold at 5 | `cp.threshold_into(src, 5, mask)` | `Native.ThresholdInto(src, 5, mask)` | `v.compare_into(5, Comparison::Greater, ViewMut::new(&mut mask, shape)?)` |
| Reflected minimum | `cp.minimum_into(src, dst)` | `Native.MinimumInto(shape, src, dst)` | `minimum_into(v, [true; 3], view)` |
| Radius-one median | `cp.median_into(src, 1, dst, scratch=work)` | `Native.MedianInto(shape, src, 1, dst, work)` | `median::median_into(v, 1, view)` |
| Linear resize | `cp.resize_into(src, resized)` | `Native.ResizeInto(shape, src, target, resized)` | `resampling::resize_into(v, resampling::Interpolation::Linear, resized_view)` |
| Correlation | `cp.correlate_into(src, weights, dst)` | `Native.CorrelateInto(shape, src, kernelShape, weights, dst)` | `correlate_into(v, kernel_view, view)` |
| Gaussian with zero exterior | `cp.gaussian_into(src, 1.0, dst, scratch=work)` | `Native.GaussianZyxInto(shape, src, sigma, dst, work)` | `Gaussian::new([1.0; 3])?.convolve(v, view)` |

For the 3 × 5 × 7 example, use 27 UInt16 scratch elements for the median
and 70 for three active Gaussian axes. Set the .NET sigma triple to
`new double[] { 1, 1, 1 }`. The Rust call above allocates temporary coefficients and scratch.
For repeated calls prepare `Gaussian::new([1.0; 3])?`
once and call `plan.convolve_with_workspace(v, &mut work, view)?`.
For resize, `target` describes the output shape. For correlation,
`kernel_view` describes the same odd-shaped Float32 weights as the
NumPy kernel or the flat .NET span with shape `kernelShape`.
[Threshold equality](#intensity-masks-and-components) differs between the bindings.

## Memory and coordinate conventions

- Shapes follow array order, usually `[z, y, x]` or `[y, x]` with X contiguous.
  See [spatial indices and Cartesian components](#spatial-indices-and-cartesian-components).
- An `_into` or `Into` call writes the supplied destination synchronously.
  Keep inputs immutable and destinations and scratch exclusive and disjoint
  for the entire call. Use only active spans from larger rentals. Reuse
  storage after the call returns and after the last consumer has finished.
- Python expects plain aligned, native-endian, C-contiguous ndarrays.
  [Sampling inputs](../spec/operations/qim3d-buffers.md#sampling-views)
  also support positive strides into same-type contiguous NumPy owners.
  Read-only sources are fine. Pass flat scratch of the specified dtype.
  Omission can allocate temporary workspace. Buffer lengths count elements
  unless explicitly named bytes. Multiply by item size to budget bytes.
- The common numeric types are signed and unsigned 8-, 16- and 32-bit
  integers and 32- and 64-bit floats. Check [type coverage](../spec/scalar-types.md)
  for each operation. Boolean masks use NumPy bool or byte values 0 and 1.
- Rust returns `Result` for checked operations. Python reports invalid
  arguments with `ValueError` and a missing matched build with `RuntimeError`.
  .NET reports invalid buffers with `ArgumentException` and unavailable
  native calls with `PlatformNotSupportedException`. Discard output and
  partial accumulators on execution failure.

### 64-bit integer images

Use the existing methods with Rust `i64` or `u64`, NumPy `int64` or
`uint64`, and .NET `long` or `ulong`. Pixels and levels must have the
same signedness. The supported operations are listed below.

| Purpose | Rust | Python | .NET |
|---|---|---|---|
| Threshold | `View::compare_into`, `Window::compare_into` | `threshold_into` with integer level | `ThresholdInto` |
| Compare pairs | `View::compare_into` | Use NumPy | `CompareInto` |
| Select an extremum | `minimum_into`, `maximum_into` | `minimum_into`, `maximum_into` | `MinimumInto`, `MaximumInto`, `MinimumPlaneInto`, `MaximumPlaneInto` |
| Median | `median::median_into`, `median_with_boundary_into`, `median_plane_into` | `median_into` | `MedianInto`, `MedianPlaneInto` |
| Classify nonzero samples | `morphology::label_into`, `morphology::edt_into` | `label_into`, `edt_into` | — |
| Sample coordinates | `resampling::resample_into`, `resample_strided_into` | `sample_into` | — |
| Equalize sorted keys | `HistogramView::equalize_keys_into` | — | `EqualizeKeysInto` |

The [new window calls](#paired-operations) also support Int64 and UInt64
threshold, extrema, median and Python labeling. Coordinate sampling and
EDT retain their existing layouts.

Keep levels and keys as integers even when their values are close.
For example, the following two UInt64 samples would coincide in Float64.

```python
import numpy as np
import chunkprocessing as cp

src = np.array([[2**53, 2**53 + 1]], np.uint64)
mask = cp.threshold_into(src, 2**53, np.empty(src.shape, bool))
assert mask.tolist() == [[False, True]]
coords = np.array([[0.0], [0.5]])
out = cp.sample_into(src, coords, 1, "constant", 0, np.empty(1, np.uint64))
assert int(out[0]) == 2**53 + 1
```

For sampling use order 0 for identifiers or order 1 for intensities.
Use constant zero or nearest exterior, zero fill and no prefilter.
Linear interpolation rounds half ties away from zero. Sparse replay
rounds to nearest even. See the [precision and workspace rules](../spec/operations/integer64.md).
Other operations retain their documented type restrictions.

### Streaming without a halo copy

For a radius-one maximum at global Z=17, supply planes 16, 17 and 18,
even if 17 ends a storage chunk. Emit only plane 17. To continue, retain
17 and 18 and acquire 19. At physical Z=0 only planes 0 and 1 are needed.
The caller owns retention, parallel work, cancellation and I/O.

Rust can express this with `Window::slabs` and a destination positioned
with `ViewMut::at`. The following three independent planes contain
one sample each. The largest value comes from a different owner.

```rust
use chunkprocessing::{maximum_windowed_into, ImageError, Shape, View, ViewMut, Window};

fn main() -> Result<(), ImageError> {
    let (a, b, c) = ([2u16], [3u16], [9u16]);
    let plane = Shape::new([1; 3])?;
    let planes = [
        View::new(&a, plane)?.at([16, 0, 0])?,
        View::new(&b, plane)?.at([17, 0, 0])?,
        View::new(&c, plane)?.at([18, 0, 0])?,
    ];
    let src = Window::slabs(Shape::new([40, 1, 1])?, 0, &planes)?;
    let mut dst = [0u16];
    maximum_windowed_into(src, [true; 3], ViewMut::new(&mut dst, plane)?.at([17, 0, 0])?)?;
    assert_eq!(dst, [9]);
    Ok(())
}
```

For the same maximum in .NET, use `Native.MaximumPlaneInto(depth, height, width, z, planes, dst)`.
Each `Plane(Z, Storage, ByteLength)` names a global Z and the active prefix
of a byte array. In development builds, use
`Plane(Z, Storage, ByteOffset, ByteLength)` for a plane inside a larger
rental. Several planes can share storage. Offsets and active lengths
count bytes and must respect sample alignment. Keep the rentals alive.
The wrapper pins each array for the call.

For single-axis convolution streamed along Z, use
`convolution::required_z_planes(depth, z, axis, taps.len())?` to find which
planes to borrow for `convolve_axis_plane_into`. The returned range excludes
its upper endpoint. A five-tap Z pass at plane 10 of 20 needs `8..13`.
An X or Y pass at the same position needs only `10..11`. In .NET,
`Native.AxisInputRange` returns the first plane and the number of planes.

For workspace sizing in .NET, use `MedianRequirementsFor`,
`PlaneWorkspaceBytes` and `DistanceScratchFor` where applicable.
[Window contracts](../spec/windows.md) cover uneven slabs, multidimensional
grids and missing coverage. Python accepts consecutive full-XY slabs with `cp.window`.

For slice-wise binary morphology in development builds, choose
`Native.BinaryPlanXY(BinaryFilter.Erode, 1u)` or Rust
`Ball::new(1)?.approximate().xy().passes(BinaryFilter::Erode)`. The projected signed lines read
only the selected plane and use zero exterior in X and Y. The existing
XYZ plan also uses zero exterior in Z, even for a single plane.
See the [XY example](../spec/operations/binary-morphology.md#explicit-xy-projection-development-sources).

## Whole volumes and Z windows

These examples need the [development build](#build-from-source). One call
writes the entire destination, which can span several planes. The caller
chooses the output interval. Rust validates the required support.
A one-view list uses `Window::singleton`, including when its global
origin is nonzero. No path concatenates input pixels.

Resizing four to seven planes gives 0, 5, 10, 15, 20, 25, 30. To write
planes 2 through 4 we can borrow just the middle two input planes.
Their input starts at Z = 1 and the output starts at Z = 2.

```python
import numpy as np
import chunkprocessing as cp

src = np.array([0, 10, 20, 30], dtype=np.uint16).reshape(4, 1, 1)
dst = np.empty((7, 1, 1), dtype=src.dtype)
cp.resize_into(src, dst)

middle = np.array([10, 20], dtype=np.uint16).reshape(2, 1, 1)
window = cp.window(src.shape, [middle], first_z=1)
part = np.empty((3, 1, 1), dtype=src.dtype)
window.resize_into(dst.shape, 2, part)
np.testing.assert_array_equal(part, dst[2:5])
```

```csharp
using System;
using ChunkProcessing;

var shape = new Shape3(4, 1, 1);
var target = new Shape3(7, 1, 1);
ushort[] src = [0, 10, 20, 30];
ushort[] dst = new ushort[7];
Native.ResizeInto(shape, src, target, dst);

Plane[] slabs = [new Plane(1, new byte[] { 10, 0, 20, 0 }, 4)];
ushort[] part = new ushort[3];
Native.ResizeWindowInto<ushort>(shape, slabs, target, 2, part);
if (!part.AsSpan().SequenceEqual(dst.AsSpan(2, 3))) throw new Exception();
```

```rust
use chunkprocessing::{resampling::{self, Interpolation}, ImageError, Shape, View, ViewMut, Window};

fn main() -> Result<(), ImageError> {
    let src = View::new(&[0u16, 10, 20, 30], Shape::new([4, 1, 1])?)?;
    let mut dst = [0; 7];
    let target = Shape::new([7, 1, 1])?;
    resampling::resize_into(src, Interpolation::Linear, ViewMut::new(&mut dst, target)?)?;

    let middle = [View::new(&[10u16, 20], Shape::new([2, 1, 1])?)?.at([1, 0, 0])?];
    let w = Window::slabs(src.shape(), 0, &middle)?;
    let mut part = [0; 3];
    resampling::resize_windowed_into(w, target, Interpolation::Linear,
                          ViewMut::new(&mut part, Shape::new([3, 1, 1])?)?.at([2, 0, 0])?)?;
    assert_eq!(part, dst[2..5]);
    Ok(())
}
```

### Paired operations

The [Rust contract](../spec/operations/volume.md) gives complete-view
signatures and scratch types. Use the same module for the windowed
counterpart, such as `median::median_windowed_into(window, radius, work, dst)`
or `resampling::resize_windowed_into(window, target_shape, mode, dst)`.
For scalar thresholds, call `compare_into` on either the view or the window.
Python replaces the leading array of a module call with
a window receiver and a global destination Z. In .NET insert `Window`
before `Into` and replace the input span with the slab list and global Z.
Resize places the logical target shape before Z in both bindings.
.NET crop and affine take the output shape after Z. Python infers it.
Labeling and edits take the whole domain and omit Z.

| Rust volume call | Python module or window method | .NET volume method |
|---|---|---|
| `View::compare_into` | `threshold_into` | `ThresholdInto` |
| `minimum_into`, `maximum_into` | `minimum_into`, `maximum_into` | `MinimumInto`, `MaximumInto` |
| `median::median_into`, `median::median_with_boundary_into` | `median_into` | `MedianInto` |
| `convolve_into`, `convolve_axis_into` | `convolve_into`, `convolve_axis_into` | `ConvolveInto<T,K>`, `ConvolveAxisInto<T,K>` |
| `correlate_into` | `correlate_into` | `CorrelateInto` |
| `gaussian_into` | `gaussian_zyx_into` | `GaussianZyxInto` |
| `derivatives::partial_into`, `derivatives::sobel_into` | `derivative_into`, `sobel3_into` | `DerivativeInto`, `SobelMagnitudeInto` |
| `derivatives::gradient_into`, `derivatives::hessian_into`, `derivatives::laplacian_into` | `gradient3_into`, `hessian3_into`, `laplacian_into` | `GradientInto`, `HessianInto`, `LaplacianInto` |
| `structure_tensor_into` | `structure_tensor_into` | `StructureTensorInto` |
| `resampling::crop_into`, `resampling::resize_into`, `resampling::affine_into` | `crop_into`, `resize_into`, `affine_into` | `CropInto<T>`, `ResizeInto`, `AffineInto` |
| `morphology::connected_components_into`, `morphology::label_into` | `label_into` | `ConnectedComponentsInto` for six-connected bytes |
| `morphology::edit_into`, `morphology::signed_distance_into` | `edit_into`, `signed_distance_into` | `EditInto`, `SignedDistanceInto` |

- Each slab is a contiguous, positive-depth ZYX block with the complete XY
  shape. Python accepts a list or tuple of arrays and retains references
  until the window is released. It borrows fresh addresses per call.
  .NET takes `ReadOnlySpan<Plane>`. Each descriptor's Z is global and
  its offset and length are bytes. Owners must be in order and abut.
  The caller keeps all buffers alive and writable loans exclusive.
- In .NET pass `workspace` with at least
  `Native.WindowWorkspaceBytes(slabs.Length)` aligned bytes. Omit it
  when the query returns zero. This storage is separate from numerical
  scratch. Python allocates metadata proportional to the number of owners.
  One slab can hold many planes. Keep the existing plane APIs for
  independently writable output planes.
- See the [binding contract](../spec/bindings.md#whole-volumes-and-z-windows)
  and [supported types](../spec/operations/volume.md). Python uses strict threshold, .NET inclusive.
  Pass ZYX axis indices in Python and `Axis.X`, `Axis.Y` or `Axis.Z`
  in .NET. Axis weights are a vector. Fixed weights use ZYX order.
- Direct Float32 stencils operate on the supplied data without smoothing.
  Use XYZ output order for gradients and XX, XY, XZ, YY, YZ, ZZ for
  symmetric fields. The optional replicated boundary applies to XY only.
  For tensor smoothing supply two (sigma, radius) pairs. Query
  `cp.structure_tensor_workspace_len(shape, z, depth, sigma, rho)` or
  `Native.StructureTensorWorkspaceLength` for Float32 elements.
- For signed distance use `cp.signed_distance_workspace(shape, depth, radius)`
  for two Float64 counts. In .NET use `DistanceScratchFor` and supply
  `FieldLength` and `LineBytes / 8` doubles. The latter is a safe upper
  bound that includes descriptor space for the separate plane API.
  For edits supply N UInt32 labels, ceil(N/2)+1 UInt32 parents and
  the same count of UInt64 sizes. Set a nonzero fill byte to fill holes.
- [Python tests](../bindings/python/test_windows.py) and the
  [F# checks](../bindings/dotnet/labels.fsx) show complete calls,
  guards, failures and scratch reuse.

## Filters

Rust names are relative to `chunkprocessing`. Python names follow `cp.`.
.NET methods are on `Native` unless qualified. Links give the mathematical
and memory contracts. See [morphology](#morphology) for extrema,
footprint ranks and binary operations.

| Computation | Rust | Python | .NET |
|---|---|---|---|
| [Odd median](#median-filter) on nonsingleton axes | `median::median_into`, `median_with_boundary_into`, `median_output_into`, `median_plane_into` | `median_into` | `MedianInto`, `MedianPlaneInto` |
| [Convolution and correlation](../spec/operations/convolution-3d.md#orientation) with zero exterior by default | `convolve_into`, `correlate_into` | `convolve_into`, `correlate_into` | `ConvolveInto`, `CorrelateInto` |
| [Fixed and axis plane calls](../spec/operations/axis-pass.md) | `convolve_plane_into`, `convolve_axis_plane_into`, `convolve_xy_plane_into` | — | `ConvolvePlaneInto`, `ConvolveAxisPlaneInto` |
| [Separable Gaussian](../spec/operations/gaussian-3d.md) | `gaussian_into` or `Gaussian::new` then `convolve`, `GaussianPass` for one axis | `gaussian_into`, alias `gaussian_zyx_into` | `GaussianZyxInto` or `PlanGaussianAxis` and axis calls |
| [Sampled Gaussian derivatives](../spec/operations/array-round-two.md) | `derivatives::GaussianPartial::convolve` | `gaussian_derivative_into` | — |
| [Sobel magnitude](../spec/operations/array-analysis.md) | `derivatives::sobel_wide_into` or `sobel_magnitude_into`, `derivatives::sobel_into` for normalized response | `sobel_magnitude_into`, `sobel3_into` | `SobelMagnitudeInto`, `SobelMagnitudePlaneInto` |

**Convolution or correlation?** For a weight at offset `d` from the kernel
center, convolution reads the sample at `p − d` and correlation reads
`p + d`. Both omit samples outside the image. For example, with input
`[10, 20, 30]` and weights `[1, 2, 3]`, convolution gives `[40, 100, 120]`
and correlation gives `[80, 140, 80]`. A symmetric smoothing kernel gives
the same output either way. An antisymmetric difference kernel changes sign.

The library reverses coefficient indices for convolution. Supply the kernel
as defined and keep borrowed planes in ascending Z order. If your weights
already describe a stencil in sampling order, use correlation.

**Fixed or separable convolution.** Use `Kernel::new(weights)?` to borrow
a 3D array of weights. For separable convolution, pass three 1D kernels to
`Kernel::separable([kx, ky, kz])?` in X, Y, Z execution order. Each kernel
can have a different odd length. Call `kernel.convolve(src, dst)`
for a complete image or `kernel.convolve_windowed(window, work, dst)` for a
region of a larger image.
The fixed form needs no scratch. The separable form uses one XY plane
plus the smaller of the image depth and the Z kernel length in planes.
Query `kernel.required_workspace(shape)?` in sample elements.
Each pass stores in the image type, so integer results can differ from
one fixed kernel with a single conversion. See the [contract](../spec/operations/convolution-3d.md#prepared-fixed-and-separable-kernels).

**Choosing convolution precision.** In Rust, the [generic calls](../spec/operations/convolution-3d.md#rust-calls)
use the same precision for a window, one output plane or one axis. Supply
Float32 weights for integer and Float32 images and Float64 weights for
Float64 images. UInt32, Int32 and Float64 use Float64 sums. All other
supported samples use Float32 sums. Specify a sample type on Rust literals
when necessary, for example `[1f32, 2., 3.]`. The .NET fixed and axis plane bindings cover 8- and 16-bit integers,
Int32 and Float32. Standard correlation follows the same rules in all three
interfaces. In Rust, choose `correlate_wide_into` or
`correlate_wide_windowed_into` to accumulate in Float64 for any scalar type.

The word *wide* describes a particular arithmetic choice in each operation.
For correlation it widens the floating sum. For integer Sobel it preserves
signed derivatives and sums their squares in UInt128. For [non-flat
morphology](../spec/operations/wide-morphology.md), it preserves values
outside the image type’s range between passes. See the streaming and
advanced sections of the [Rust reference](reference/rust.md) for each contract.

**Matching integer derivatives.** For signed and unsigned 8-, 16- and
32-bit images, reuse the workspace returned by the
[byte query](../spec/operations/qim3d-buffers.md#matching-integer-derivatives).
Signed Float64 partials survive all passes. At the final store the result
rounds to nearest even and saturates to the pixel range. A falling slope
therefore becomes zero in an unsigned destination. Use a floating destination
to keep both signs. In Rust, call `filter.convolve_integer(src, dst)` on a
[`GaussianPartial`](reference/rust.md#derivativesgaussianpartial). For pooling,
use `filter.required_integer_workspace(shape)?` Float64 elements with
`filter.convolve_integer_with_workspace(src, work, dst)`. The Python
query returns bytes, so divide by eight when allocating a Float64 array.

```python
import numpy as np
import chunkprocessing as cp

src = np.arange(63, dtype=np.int16).reshape(7, 9)
options = {"order": (0, 1), "radius": 2}
n = cp.gaussian_derivative_workspace_bytes(src.shape, src.dtype, 1, **options)
work = np.empty(n // 8, np.float64)
out = cp.gaussian_derivative_into(src, 1, np.empty_like(src), scratch=work, **options)
```

**Exceptional floating values.** Use `policy="propagate"` with
`minimum_into`, `maximum_into`, `median_into`, `median_plan` and flat
`grey_plan` to propagate active NaNs. The default retains total ordering.
The same option on `gaussian_into` excludes zero weights and distinguishes
opposing infinities. See [policy and limits](../spec/operations/qim3d-buffers.md#exceptional-floats).

For [non-flat morphology](../spec/operations/wide-morphology.md) use
`arithmetic="wide"` for signed intermediates and one final saturation.
For integer Sobel choose `directional="wide"` to avoid default wrapping.

### Choosing a convolution kernel

Use the structure you know about the filter. All four constructors below
produce a filter with `.convolve(src, dst)?`. For a caller-owned buffer use
`.convolve_with_workspace(src, work, dst)?`. For borrowed chunks use
`.convolve_windowed(window, work, dst)?`.

| If you have | Rust constructor | Computation |
|---|---|---|
| A 3D array of weights | `Kernel::new(weights)?` | One sum per output, one final conversion |
| A 1D kernel for each axis | `Kernel::separable([kx, ky, kz])?` | Three passes in XYZ order |
| Standard deviations in samples | `Gaussian::new([sz, sy, sx])?` | Smoothing along each active axis, ZYX by default |
| Radii for a uniform mean | `convolution::Box::new([rz, ry, rx])?` | Three uniform passes in XYZ order |

The explicit module name distinguishes `convolution::Box` from Rust’s
heap pointer. A box of radius one along X averages three samples. With
zero exterior, the first value for `[3, 6, 9]` is `(0 + 3 + 6) / 3 = 3`.
The denominator stays fixed at the edge.

ChunkProcessing uses separability when the constructor supplies it.
It never attempts to factor an arbitrary 3D kernel. General separable
kernels can have asymmetric taps. A Gaussian or a box has symmetric
weights, so the implementation can exploit that symmetry when the
arithmetic permits it.

### Gaussian smoothing

Axis-aligned Gaussian filters always use separate
one-dimensional passes. `Gaussian::new([sz, sy, sx])?` uses four-sigma
support, zero exterior, ZYX passes, Float64 accumulation and truncating
integer stores after each pass. It needs at most two scratch planes.
Sigma is in samples. Zero skips the corresponding axis. Set a physical
boundary without changing support, order, precision, rounding or scratch.

```rust
use chunkprocessing::{Shape, Boundary, Gaussian, View, ViewMut};
let shape = Shape::new([1, 1, 3])?;
let src = View::new(&[1f32, 2., 3.], shape)?;
let g = Gaussian::new([0., 0., 1.])?.boundary(Boundary::Reflect);
let mut dst = [0.; 3];
g.convolve(src, ViewMut::new(&mut dst, shape)?)?;
```

For independently owned inputs, use `g.convolve_windowed(window, &mut work, dst)?`.
Supply the full XY extent and enough neighbouring planes for the requested
Z range. The filter uses the same taps across owner boundaries. Size scratch
with `g.required_workspace(src.shape())?`, in elements of the image type.

**Advanced numerical settings.** For most images, start with `Gaussian::new`.
Use `Gaussian::with_options(sigma, radii, numerics)?` to set the radii,
pass order, precision and integer rounding. Both numerical presets use zero outside
the image by default. For example, to reproduce StackProcessing's compact
XYZ passes with Float32 arithmetic, nearest-even stores and zero exterior, use

```rust
use chunkprocessing::{Gaussian, GaussianNumerics};
let g = Gaussian::with_options([1.; 3], None, GaussianNumerics::COMPACT_F32)?;
```

To change only integer conversion, use
`GaussianNumerics { rounding: Rounding::NearestEven, ..Default::default() }`. See the [independent settings and workspace formulas](../spec/operations/gaussian-3d.md#rust-calls).

**Physical boundaries.** On a resident volume,
`plan.boundary(Boundary::Periodic)` reads the last slice before the first.
A window using global coordinates must cover the whole axis if it wraps.
Internal seams always use real neighbors.

**Streaming.** The caller supplies the wrapped neighbors along the streaming
axis. For example, to filter the first two planes of a 100-plane volume
with Z radius one, borrow planes `[99, 0, 1, 2]` in that order. Give them
local Z coordinates 0 through 3 in a four-plane window and request two
outputs starting at local Z 1. This changes only the descriptors. The
kernel still handles the physical XY edges. See the [streaming rules](../spec/operations/boundary.md#periodic-boundaries-in-a-stream)
for repeated planes and singleton axes.

| Rust | Python | .NET | Outside the image |
|---|---|---|---|
| `Boundary::Constant(0.)` | `boundary="zero"` | `Boundary.Zero` | Supply zero. |
| `Boundary::Reflect` | `boundary="reflect"` | `Boundary.Reflect` | Reflect and repeat the edge sample. |
| `Boundary::Mirror` | `boundary="mirror"` | `Boundary.Mirror` | Reflect without repeating the edge sample. |
| `Boundary::Nearest` | `boundary="nearest"` | `Boundary.Nearest` | Extend the closest edge sample. |
| `Boundary::Periodic` | `boundary="periodic"` | `Boundary.Periodic` | Continue from the other end. |
| `Boundary::Constant(value)` | `boundary="constant"` | `Boundary.Constant` | Supply the chosen value (`cval` in Python and .NET). |

Choose a [boundary rule](../spec/operations/boundary.md) when a filter
needs data beyond the physical image. Zero is the default in all three
languages. To retain reflected Gaussian edges, use
`g.boundary(Boundary::Reflect)`, `cp.gaussian_into(src, 1., dst, boundary="reflect")`
or pass `Boundary.Reflect` to `Native.GaussianZyxInto`.

For example, these calls convolve with an exterior intensity of 10.

| Interface | Call |
|---|---|
| Rust | `Kernel::new(weights)?.boundary(Boundary::Constant(10.)).convolve(src, dst)?` |
| Python | `cp.convolve_into(src, weights, dst, boundary="constant", cval=10)` |
| .NET | `Native.ConvolveInto(shape, src, kernelShape, weights, dst, Boundary.Constant, 10)` |

For correlation, use `correlate`, `correlate_into` or `CorrelateInto` with
the same boundary arguments. A fixed kernel extends the original image.
A separable kernel extends the input to each pass, so a nonzero constant
can give different edge results when the factors do not sum to one.
Rust kernels and Gaussian filters accept `.boundaries([z, y, x])` even
when X runs first. Python Gaussian smoothing supports [per-axis controls
and floating destinations](../spec/operations/dense-spatial.md#filter-axes).

For StackProcessing's compact XYZ passes, use
`Native.PlanGaussianAxis` and the [axis calls](../spec/operations/axis-pass.md).

### Median filter

For each output voxel, take the middle sample of **one joint neighborhood**
of radius `r`. The filter uses the input type for ranking. A 5³ filter
ranks all 125 samples together. A logical `1 × H × W` image uses a 5 × 5
neighborhood at the same radius. A single voxel keeps its value. Radius
zero is identity.

The default exterior is zero, and each exterior zero counts as a vote.
For half-sample reflection (repeat the edge), choose `Boundary::Reflect`
with `median_with_boundary_into`, `boundary="reflect"` in Python or
`boundary: Boundary.Reflect` with .NET `MedianInto`. With radius one on the line
`[9, 2, 5]` the first median is 2 with zeros and 9 with reflection.
Floating samples use total order by default. Python's `policy="propagate"`
returns a NaN if any vote is NaN.

#### Choose scratch per worker

The minimum is `(2r+1)^k` **input elements**, where `k` counts logical
axes longer than one. The preferred length can enable a faster implementation
for packed UInt8 and UInt16 volumes and full XY planes. The values below
assume three active axes.

| Side | Minimum elements | Preferred UInt8 elements | Preferred UInt16 elements | Algorithm at preferred length |
|---|---:|---:|---:|---|
| 3³ | 27 | 27 | 27 | Lane-wise selection network |
| 5³ | 125 | 16,384 (16 KiB) | 32,768 (64 KiB) | Rolling histogram |
| 7³ | 343 | 16,384 (16 KiB) | 65,536 (128 KiB) | Rolling histogram |

For 5³ and 7³, passing the minimum keeps selection. Passing at least
the preferred length allows the kernel to overwrite that prefix. Slice
a pooled buffer to the intended length. Reuse scratch between calls,
keep it disjoint from input and output and give concurrent calls separate
buffers. No clearing is required. Other radii, types and singleton shapes
use the minimum. Partial XY output and fragmented planes use selection.

#### Apply a 5³ median

These examples filter the same UInt16 volume in ZYX order. The center
sees 0 through 124, so its median is 62. The zero exterior dominates at
the corner. Rust uses the preferred length by default. Python allocates
the minimum if you omit `scratch`. The Python example requests the preferred
length to enable the same optimized path as Rust.

**Python**

```python
import numpy as np
import chunkprocessing as cp

src = np.arange(125, dtype=np.uint16).reshape(5, 5, 5)
dst = np.empty_like(src)
n = cp.median_preferred_scratch_len(src.shape, src.dtype, 2)
work = np.empty(n, dtype=src.dtype)
cp.median_into(src, 2, dst, scratch=work)
assert dst[2, 2, 2] == 62 and dst[0, 0, 0] == 0
```

**Rust**

```rust
use chunkprocessing::{Shape, median, View, ViewMut};

let src: Vec<u16> = (0..125).collect();
let shape = Shape::new([5, 5, 5])?;
let input = View::new(&src, shape)?;
let mut dst = [0u16; 125];
let output = ViewMut::new(&mut dst, shape)?;
median::median_into(input, 2, output)?;
assert_eq!((dst[62], dst[0]), (62, 0));
```

**C#**

```csharp
using System;
using ChunkProcessing;

var shape = new Shape3(5, 5, 5);
var src = new ushort[125];
for (ushort i = 0; i < src.Length; i++) src[i] = i;
var dst = new ushort[src.Length];
var work = new ushort[Native.MedianPreferredScratchLength<ushort>(shape, 2)];
Native.MedianInto(shape, src, 2, dst, work);
if (dst[62] != 62 || dst[0] != 0) throw new InvalidOperationException();
```

#### Stream one output plane

Use the global shape even for one output plane. At radius two, an
interior plane reads five independently borrowed XY planes. At Z = 0
it reads planes 0, 1 and 2, with two planes of exterior zero votes.
In Rust, pass a [plane window](#borrow-full-xy-planes-in-rust) covering
this interval to `median::median_plane_into(src, z, radius, scratch, dst)`.
Use a contiguous `ViewMut<T, 2>` at the origin of the output plane.
The separate Z coordinate selects the global plane.
Pass exactly the clipped interval in ascending Z to `Native.MedianPlaneInto`. Both use zero exterior. A storage seam
inside the volume always requires the actual neighboring samples.

Rust gives the minimum via `median::median_scratch_len_for`. In .NET
`Native.MedianRequirementsFor(shape, z, radius)` returns the first Z,
plane count and minimum elements. The preferred queries above also
apply to plane calls. Histogram state ends with each output plane.
See the [median contract](../spec/operations/median.md).

#### Python footprints and even sizes

Use `median_plan` for YX images, even widths, selected axes or an explicit
footprint. It defaults to zero exterior, counts every active footprint entry
even along singleton axes and selects the upper middle vote for even
counts. Use the plan's own workspace query.

```python
import numpy as np
import chunkprocessing as cp

src = np.arange(35, dtype=np.uint16).reshape(5, 7)
plan = cp.median_plan(src.dtype, size=3, boundary="reflect")
work = np.empty(plan.workspace(src.shape), dtype=plan.workspace_dtype)
dst = np.empty_like(src)
plan.apply_into(src, dst, work)
assert dst[2, 3] == 17
```

## Resampling

Import resize, crop, affine transforms, coordinate maps and splines from
`chunkprocessing::resampling`. Use `resize_into` for endpoint alignment
and `resample_into` for an explicit `Mapping`, boundary rule and fill value.

**Resize a volume.** Use `resampling::resize_into(src, Interpolation::Linear, dst)`
for endpoint-aligned trilinear interpolation. The same rule is bilinear
on XY images with depth one. Choose `Interpolation::Nearest` for labels.
Use `resize_windowed_into` for a region of the global output.
[Plane-pair resize](../crates/chunkprocessing/src/resampling/resize.rs)
instead takes explicit XY spacing and a Z fraction between two inputs.

**Borrow a channel.** Pass `rgb[..., 1]` directly to `sample_into` or
a sampling plan's `apply_into`. Use dense coordinates, scratch and output.
Keep the entire reachable source span, including other channels, live
and immutable. A stepped crop, transpose or Fortran source works when
positive pitches and its owning NumPy allocation can be verified. Reverse
slices, broadcast strides and strided destinations are unsupported.


| Computation | Rust | Python | .NET |
|---|---|---|---|
| [Endpoint resize](../spec/operations/geometry.md) | `resampling::resize_into`, `resampling::resize_windowed_into` | `resize_into` | `ResizeInto`, `ResizeWindowInto` |
| [Crop and inverse affine](../spec/operations/geometry.md) | `resampling::crop_into`, `resampling::affine_into` | `crop_into`, `affine_into` | `CropInto`, `AffineInto` |
| [Spacing and Euler transforms](../spec/operations/stack-planes.md) | `resampling::resample_2d_into`, `resize_pair_into`, `euler_2d_into` | — | `Resample2DInto`, `ResizePairInto`, `Euler2DInto` |
| [Coordinate interpolation](../spec/operations/dense-spatial.md) and [prefiltered splines](../spec/operations/qim3d-extensions.md#prefiltered-splines) | `resampling::resample_into`, `resampling::Spline` | `zoom_plan`, `affine_plan`, `rotate_plan`, `sample_into`, `shear_plan` | — |

For interpolation plans, allocate `plan.output_shape` and pass
`plan.workspace()` Float64 entries to `plan.apply_into(src, dst, work)`
when prefiltering. Orders 2–5 need one coefficient field. Use the
[coordinate and rounding rules](../spec/operations/qim3d-extensions.md)
when choosing between resize and zoom.

## Morphology

Use `chunkprocessing::morphology` for operations on structuring elements,
connected components and distances. For local operations choose a
[rectangle or sparse neighborhood](#reuse-rust-filters) or a
[ball](#ball-morphology-in-rust). The fixed cubic median remains in
[`median`](#median-filter). For objects that cross slab boundaries,
use the plane scan and equivalence calls below.

| Computation | Rust | Python | .NET |
|---|---|---|---|
| [Radius-one extrema](../spec/windows.md) | `maximum_into`, `minimum_into` with axis flags | `maximum_into`, `minimum_into` on ZYX | `MaximumInto`, `MinimumInto`, UInt16 `MaximumPlaneInto` |
| [Footprint ranks and grayscale morphology](../spec/operations/array-filters.md) | `morphology::Neighborhood`, `morphology::Rectangle` | `median_plan`, `grey_plan` | — |
| [Binary line passes](../spec/operations/binary-morphology.md) | `Ball::passes`, `Ball::xy`, `Ball::branches` | — | `BinaryPlan`, `BinaryPlanXY`, `BinaryPass.ApplyInto`, `BinaryPass.ApplyPackedInto` |
| [Connected components](../spec/operations/array-round-two.md#objects) | `morphology::connected_components_into`, `morphology::label_workspace_len`, `morphology::label_into`, `morphology::boxes_into`, `morphology::boxes_rank_into` | `label_workspace_len`, `label_into`, `boxes_into` | `ConnectedComponentsInto`, `ConnectedComponentsWindowInto` |
| [Object edits](../spec/operations/objects.md) | `morphology::edit_into`, `morphology::edit_windowed_into` | `edit_into` | `EditInto` |
| [Six-connected plane scans](../spec/operations/slab-labels.md) | `morphology::slab_parent_len`, `label_plane_into`, `merge_label_faces`, `compact_labels`, `remap_labels` | — | `LabelParentLength`, `TryLabelPlaneInto`, `MergeLabelFaces`, `CompactLabels`, `RemapLabels` |
| [Unsigned distance to zero](../spec/operations/dense-spatial.md) | `morphology::edt_into` | `edt_into` | — |
| [Banded signed distance](../spec/operations/stack-planes.md) | `morphology::signed_distance_into`, `morphology::signed_distance_windowed_into`, `morphology::signed_distance_planes_into` | `signed_distance_into` | `SignedDistanceInto`, `SignedDistanceSlabInto` |

**Unsigned Euclidean distance in Rust** uses `morphology::edt_into(src, dst)`.
Use contiguous zero-origin views of equal ZYX shape. The source defines
the axes. The destination doubles as the squared-distance field during
the three passes. The temporary line holds one `[f64; 3]` per position on
the longest axis. To reuse it, call `edt_with_workspace_into(src, line, dst)`.

```rust
use chunkprocessing::{Shape, morphology, View, ViewMut};
let dims = Shape::new([1, 2, 3])?;
let mask = View::new(&[0u8, 1, 1, 1, 1, 1], dims)?;
let mut distances = [0.; 6];
morphology::edt_into(mask, ViewMut::new(&mut distances, dims)?)?;
assert_eq!(distances[5], 5f64.sqrt());
```

For bounding boxes use `morphology::boxes_into(labels, starts, stops, present)`
with a contiguous, zero-origin label view. The three output tables have
one row per requested label. For YX tables use `boxes_rank_into` with
label extents `[height, width, 1]`. Python callers keep
`cp.edt_into(mask, distances, work=None)` and `cp.boxes_into`.

**Six-connected plane scans (development build).** Borrow one nonzero
byte mask and the previous provisional label plane. Use independently
allocated UInt32 or UInt64 outputs with matching parent storage. Scan in
Z order, compact each piece, then join adjacent faces in order. A late
bridge can change any earlier ID. Remap through the final table only after
the last join. See the [F# example](../bindings/dotnet/labels.fsx) and
[capacity and replay rules](../spec/operations/slab-labels.md).
Each worker needs at most 1 + ceil(piece pixels / 2) parent entries.
The separate global table needs one plus the sum of piece counts.

**Dense labeling** needs the full domain. Connectivity 1/2 selects 4/8 neighbors
in YX and 1/2/3 selects 6/18/26 in ZYX. Label zero is background.
`label_into` returns the count. Box row `i` describes label `i+1`
with an inclusive start and exclusive stop.

```python
import numpy as np
import chunkprocessing as cp

mask = np.eye(3, dtype=bool)
labels = np.empty(mask.shape, np.int32)
parents = np.empty(cp.label_workspace_len(mask.shape, 2), np.uint32)
n = cp.label_into(mask, 2, labels, parents)
starts = np.empty((n, 2), np.intp)
stops = np.empty_like(starts)
present = np.empty(n, bool)
cp.boxes_into(labels, n, starts, stops, present)
assert n == 1 and tuple(stops[0]) == (3, 3)
```

## Measurements and features

| Computation | Rust | Python | .NET |
|---|---|---|---|
| [Statistics, projections and covariance](../spec/operations/typed-spans.md) | `reductions::Statistics::of`, `accumulate_projection`, `Moments3` | — | `StatisticsOf`, `Merge`, `AccumulateProjection`, `UpdateCovariance3`, `Covariance3Into` |
| [Histogram counts](../spec/operations/typed-spans.md) | `reductions::histogram_into`, `accumulate_histogram_into`, `binned_into`, `accumulate_binned_into`, `merge_counts_into` | — | `HistogramInto`, `AccumulateHistogramInto`, `AccumulateBinnedInto`, `MergeCounts` |
| [Histogram queries](#histogram-queries) | `reductions::HistogramView` methods `otsu_threshold`, `moments_threshold`, `quantile` | — | `HistogramView` with `Native.OtsuThreshold`, `Native.MomentsThreshold`, `Native.Quantile` |
| [Gradients and Hessians](../spec/operations/array-analysis.md) | `derivatives::Operator`, `derivatives` plane stencils | `gradient_into`, `hessian_into`, [direct stencils](#paired-operations) | `GradientInto`, `HessianInto`, `GradientPlaneInto`, `HessianPlaneInto`, `LaplacianPlaneInto` |
| [Symmetric 3×3 matrices](../spec/operations/batched-eigen.md) | `linear_algebra::symmetric_eigenvalues3_into`, `symmetric_eigenvector3_into`, `symmetric_eigensystem3_into` | Same three function names | `SymmetricEigenvalues3Into`, `SymmetricEigenvector3Into`, `SymmetricEigensystem3Into` |
| [Structure tensor](../spec/operations/keypoints.md) | `structure_tensor_into`, `StructureTensor`, `derivatives::Operator` | `structure_tensor_into`, `tensor_plan` | `StructureTensorInto`, `PlanTensorKeypoints`, `OuterProduct3Into` and axis passes |
| [Interest points](../spec/operations/keypoints.md#hessian-log-and-dog) | `keypoints` | — | `PlanKeypointGaussian`, `TensorResponse3Into`, `HessianResponse3Into`, `StrictMaximaPlaneInto`, `StrictScaleExtremaPlaneInto` |

### Derivative component order

| Calls | Gradient | Hessian |
|---|---|---|
| Rust `derivatives::Operator`, Python `gradient_into` and `hessian_into` | Z, Y, X | ZZ, ZY, ZX, YY, YX, XX |
| Rust direct gradient and Hessian stencils, Python `gradient3_into` and `hessian3_into` | X, Y, Z | XX, XY, XZ, YY, YZ, ZZ |
| .NET `GradientInto`, `HessianInto` and their plane variants | X, Y, Z | XX, XY, XZ, YY, YZ, ZZ |

For a single axis, use [`derivatives::partial_into`](reference/rust.md#derivativespartial_into)
on a volume or [`derivatives::partial_windowed_into`](reference/rust.md#derivativespartial_windowed_into)
on a window. Pass axis 0 for Z, 1 for Y or 2 for X, followed by the
derivative order from 1 through 6. Both calls use zero exterior. The first
derivative is `(next − previous) / 2`, so a unit rise along X gives +1
in the interior. Python `derivative_into`, `gradient3_into` and .NET
`DerivativeInto` and `GradientInto` use the same sign, including window
and plane variants.

For a reusable stencil or a different boundary, construct a
[`Partial`](reference/rust.md#derivativespartial). Choose
[`GaussianPartial`](reference/rust.md#derivativesgaussianpartial) to measure
the derivative at a smoothing scale. Both examples below differentiate
along X. The Gaussian also smooths along Z and Y.

```rust
use chunkprocessing::{convolution::Axis, derivatives::{GaussianPartial, Partial},
    Boundary, Shape, View, ViewMut};

let shape = Shape::new([1, 1, 5])?;
let src = View::new(&[0_f32, 1., 2., 3., 4.], shape)?;
let mut dst = [0_f32; 5];
let dx = Partial::new(Axis::X, 1)?.boundary(Boundary::Nearest);
dx.convolve(src, ViewMut::new(&mut dst, shape)?)?;
assert_eq!(dst, [0.5, 1., 1., 1., 0.5]);

let smooth_dx = GaussianPartial::new([1.; 3], [0, 0, 1])?.boundary(Boundary::Reflect);
smooth_dx.convolve(src, ViewMut::new(&mut dst, shape)?)?;
```

`Partial` borrows fixed coefficients. Its `convolve_windowed(src, dst)`
needs no scratch. `GaussianPartial` operates on a packed volume. Scales,
orders, optional radii and per-axis boundary rules always follow ZYX.
An order of zero smooths that axis and a scale of zero skips it.
For example, `GaussianPartial::new([1.; 3], [0, 1, 1])?` computes a mixed
XY derivative. The same `convolve` call handles both examples.

For floating results, `filter.required_workspace(shape)?` gives the preferred
number of destination elements. A single first partial in ZYX order uses
one XY plane per intermediate result, up to two planes. Other derivatives
use one longest line. To cap the temporary storage, supply one longest line
to `filter.convolve_with_workspace(src, work, dst)`. The filter uses the
plane kernel when it fits. Each active axis also allocates its coefficients.
For a 32 × 128 × 128 Float32 volume with all three axes active, the two
planes occupy 128 KiB and one line occupies 512 bytes.

Python keeps both public calls. For a matching floating first partial,
`cp.gaussian_into(src, 1., dst, order=(0, 0, 1))` uses plane storage.
`cp.gaussian_derivative_into(src, 1., dst, order=(0, 0, 1))` accepts a
single line and also supports mixed derivatives.

For .NET plane calls, supply planes in Z order and keep them alive across
output groups.

### Dense differential operators in Rust

Use [`derivatives::Operator`](reference/rust.md#derivativesoperator) to measure
how intensity varies across a contiguous Float32 or Float64 volume. Set
`sigma` in voxel units to choose the scale at which to differentiate.
For a gradient or Hessian, set `rho` to zero. For local orientation,
`rho` controls how far to average gradient products before finding the
structure tensor's eigenvalues and directions.

```rust
use chunkprocessing::{derivatives::{Kind, Method, Operator}, Shape, View};

let shape = Shape::new([1, 1, 5])?;
let src = View::new(&[0.0f32, 1.0, 2.0, 3.0, 4.0], shape)?;
let operator = Operator::new(Kind::Gradient, Method::Centered4, 1.0, 0.0)?;
let [mut dz, mut dy, mut dx] = [[0.0; 5]; 3];
operator.apply(src, &mut [&mut dz, &mut dy, &mut dx])?;
assert_eq!(dz, [0.0; 5]);
assert_eq!(dy, [0.0; 5]);
assert!(dx[2] > 0.0);
```

The ramp varies only along X, so only the third output contains a nonzero
derivative. Each component has the same sample type and length as the input.

| Result | Output slices in order |
|---|---|
| `Kind::Gradient` | 3 derivatives in Z, Y, X order |
| `Kind::Hessian` | 6 derivatives in ZZ, ZY, ZX, YY, YX, XX order |
| `Kind::Largest` | 3 descending eigenvalues, then X, Y, Z of the direction of greatest variation |
| `Kind::Middle` | 3 descending eigenvalues, then X, Y, Z of the intermediate direction |
| `Kind::Smallest` | 3 descending eigenvalues, then X, Y, Z of the direction of least variation |
| `Kind::Full` | 3 descending eigenvalues, then one X, Y, Z triple for each eigenvalue in order |

Each slice holds one complete volume. All four tensor choices use the
same scratch. Selecting one direction saves six output volumes.

### Choosing a structure tensor direction

For a surface normal, start with the direction of greatest intensity
variation. For a fiber axis, look for the direction of least variation.
A direction becomes unreliable when its eigenvalue is close to another.
At `rho = 0`, a single gradient outer product has rank at most one,
so it cannot identify a unique direction of least variation in 3D.

Python's [`tensor_plan`](reference/python.md#cptensor_plan) selects the
largest direction by default. Choose `vectors="middle"`, `"smallest"` or
`"full"` for the other Rust choices. For a floating ZYX array `image`,
the following computes one XYZ direction and all three eigenvalues.

```python
plan = cp.tensor_plan(image.dtype, sigma=1.0, rho=2.0)
values = np.empty((3, *image.shape), dtype=image.dtype)
normal = np.empty_like(values)
plan.apply_into(image, values, normal)
```

With `vectors="full"`, supply a vector destination of shape
`(3, 3, Z, Y, X)`. The first index selects the eigenvalue, largest first.
The second selects X, Y or Z. To store full results in ascending order,
pass `values[::-1]` and `vectors[::-1]` as destinations. For one direction
reverse only the values. Each ZYX array stays contiguous.

### Structure tensors in Rust

Use `derivatives::StructureTensor` to compute the matrix entries themselves.
It forms a field of gradient outer products. The result
at each voxel is a symmetric 3 × 3 matrix. Supply the six output components
as a `SymmetricMatrix3` of independently borrowed, equally positioned
`ViewMut<f32, 3>` values covering full XY planes.

```rust
use chunkprocessing::derivatives::structure_tensor_into;

// Smooth the image before differentiation, then integrate the products.
let sigma = Some((1.0, 3));
let rho = Some((2.0, 6));
structure_tensor_into(src, sigma, rho, dst)?;
```

Each pair specifies a standard deviation and radius in samples. Use
`None` to skip either smoothing step. The one-call function allocates
coefficients and temporary scratch.

#### Reusing a structure tensor filter for streaming

Prepare [`StructureTensor`](reference/rust.md#derivativesstructuretensor)
once to reuse its coefficients across slabs or whole volumes. The full-volume call
requires at least three Float32 volumes of scratch for the gradients.
For repeated full-volume calls, you can reuse this storage.

```rust
use chunkprocessing::derivatives::StructureTensor;

let filter = StructureTensor::new(sigma, rho)?;
let n = filter.required_workspace(src.shape(), dst.xx.region())?;
let mut work = vec![0.0; n];
filter.apply_with_workspace(src, &mut work, dst)?;
```

To limit memory, process output slabs with `filter.apply_windowed(window, &mut work, dst)?`.
Check the required length when the output region changes. Scratch includes
three gradient buffers and, when needed, the smoothed input, one reusable
product buffer and Gaussian workspace. The [support and workspace
contract](../spec/operations/cpu-extension.md#tensors-and-pca) describes
how to bound storage by emitting a few planes at a time.

### Named symmetric matrices in Rust

Use [`SymmetricMatrix3<C>`](../spec/operations/cpu-extension.md#named-symmetric-matrices)
to store the six independent entries of a symmetric 3 × 3 matrix.
`C` is the type of each component. For one real matrix, each component
is a single number, here an `f64`.

```rust
use chunkprocessing::SymmetricMatrix3;

let matrix = SymmetricMatrix3::<f64> {
    xx: 4., xy: 1., xz: 2.,
            yy: 5., yz: 3.,
                    zz: 6.,
};
assert_eq!(matrix.into_array(), [4., 1., 2., 5., 3., 6.]);
```

For a field of matrices, each component holds one value per voxel.
Here `C` is an array of two samples, `[f32; 2]`.
In this two-voxel example, index 0 holds the matrix above and index 1
holds the identity matrix. The kernel borrows all six buffers directly
and writes one score per voxel.

```rust
use chunkprocessing::{keypoints::{tensor_response3_into, TensorResponse}, SymmetricMatrix3};

let t: SymmetricMatrix3<[f32; 2]> = SymmetricMatrix3 {
    xx: [4., 1.], yy: [5., 1.], zz: [6., 1.],
    xy: [1., 0.], xz: [2., 0.], yz: [3., 0.],
};
let input: SymmetricMatrix3<&[f32]> = t.as_slices();
let mut scores = [0.; 2];
tensor_response3_into(input, TensorResponse::Forstner, &mut scores)?;
assert_eq!(scores, [70. / 15., 1. / 3.]);
```

A Rust slice `&[T]` borrows a contiguous sequence of samples of type `T`
and carries its length. Here `T` is `f32`. The call to `t.as_slices()`
borrows each array separately, so `input.xy` refers to the same samples
as `t.xy`. The kernel can also accept six independently allocated
`Vec<f32>` buffers through the same call. For output, `t.as_mut_slices()`
lets a kernel write directly into the six buffers of a mutable field.

| Rust component storage | Used by |
|---|---|
| `SymmetricMatrix3<&[f32]>` | `tensor_response3_into`, `hessian_response3_into` and the three batched eigensolvers |
| `SymmetricMatrix3<&mut [f32]>` | `linear_algebra::outer_product3_into`, `derivatives::hessian_plane_into` and its explicit boundary variant |
| `SymmetricMatrix3<ViewMut<f32, 3>>` | `structure_tensor_into` and `StructureTensor::apply` with six matching output regions |
| `SymmetricMatrix3<f64>` | `linear_algebra::eigen3` for one matrix |

If you already have an array of six components, use
`SymmetricMatrix3::from_array(entries)`. Both `from_array` and `into_array`
use the upper triangle in row order, `[xx, xy, xz, yy, yz, zz]`.
For borrowed components, only the slice descriptors move.

### Batched symmetric matrices

Rust takes a [named matrix](#named-symmetric-matrices-in-rust). Python and
.NET take six Float32 arrays or spans in XX, XY, XZ, YY, YZ, ZZ order.
Python's `hessian3_into` already uses this order. For Float32 output from
`hessian_into`, unpack the six arrays and pass them in Cartesian order.

```python
zz, zy, zx, yy, yx, xx = hessian
cp.symmetric_eigenvalues3_into((xx, yx, zx, yy, zy, zz), values)
```

By symmetry, ZX supplies XZ, YX supplies XY and ZY supplies YZ.
Only the references change order. Eigenvalues descend algebraically.
Use three disjoint outputs for values or one direction. The full call
writes twelve components in order, three values followed by three XYZ
vectors. No scratch or interleaving is required.

For example, the smallest eigenvalue of diag(−4, 2, 1) is −4 and its
direction is X. Here the leading output axis indexes components.

```python
import numpy as np
import chunkprocessing as cp

a = np.zeros((6, 2, 3, 5), np.float32)
a[0], a[3], a[5] = -4, 2, 1
xyz = np.empty((3, 2, 3, 5), np.float32)
cp.symmetric_eigenvector3_into(a, 2, xyz)
assert np.all(xyz[0] == 1) and np.all(xyz[1:] == 0)
```

Arithmetic uses Float64 internally. Nonfinite input produces NaNs only at
that voxel. The largest absolute vector component is positive, with ties
resolved X, Y, Z. For repeated roots compare the subspace spanned by the
corresponding vectors. See the [numerical policy](../spec/operations/batched-eigen.md#numerical-policy).

## Intensity, masks and components

| Computation | Rust | Python | .NET |
|---|---|---|---|
| [Apply a threshold](../spec/operations/threshold.md) | `View::compare_into`, `Window::compare_into` | `threshold_into` | `ThresholdInto` |
| [Numeric conversion](../spec/operations/typed-spans.md) | `View` or `BinaryView` methods `cast_into`, `saturating_cast_into` | NumPy | `CastInto` |
| [Pointwise operations](../spec/operations/typed-spans.md) | `View::arithmetic_into`, `View::unary_into`, `View::clamp_into`, `View::range_into`, `View::mask_into` | — | `ArithmeticInto`, `CompareInto`, `UnaryInto`, `ShiftScaleInto`, `ClampInto`, `ClampExtendedInto`, `RangeInto` |
| [Stretch and convert](../spec/operations/typed-spans.md#fused-intensity-stretch) | `View::stretch_into`, `BinaryView::stretch_into` | `stretch_into` | `StretchInto` |
| [Cross two XYZ fields](../spec/operations/typed-spans.md#two-field-xyz-cross-product) | `linear_algebra::cross_fields_into` | `cross3_into` | `Cross3Into` |
| [Mask logic](../spec/bindings.md) | `View::bitwise_into`, `BinaryView::logic_into`, `BinaryView::not_into` | — | `LogicInto`, `NotInto` |
| [Histogram equalization](../spec/operations/equalization-noise.md) | `reductions::HistogramView` | — | `PrepareEqualization`, `EqualizeDenseInto`, `EqualizePreparedDenseInto`, `EqualizeKeysInto`, `EqualizeBinsInto` |
| [Noise generation](#noise-generation) | `noise::RandomGenerator` and `noise` functions | — | `AddNormalInto`, `AddPoissonInto`, `SaltAndPepperInto` |
| [RGB and XYZ components](../spec/operations/cpu-extension.md) | `color`, `linear_algebra` | — | `SplitRgbInto`, `JoinRgbInto`, `MapRgbInto`, `MagnitudeInto`, `SquaredMagnitudeInto`, `Project3Into` |
| [Floating-point eligibility](../spec/operations/qim3d-extensions.md#floating-eligibility) | `resampling::float_bounds` | `float_bounds` | — |

**Converting samples.** Use `src.cast_into(dst)` when the destination
implements Rust's `From` conversion. Use `src.saturating_cast_into(dst)`
for narrowing, such as Float32 to UInt8. Integer destinations round to
nearest with ties to even, clamp to the destination range and map NaN to
zero. Both methods require contiguous views of matching shape at the origin.
Use `types::SaturatingFrom<T>` as the destination bound for generic saturating casts.

The source view determines what a byte means. A numeric byte keeps its
intensity when widened. A mask byte represents foreground whenever it is
nonzero.

```rust
use chunkprocessing::{BinaryView, Shape, View, ViewMut};

let shape = Shape::new([3])?;
let data = [2_u8, 0, 255];
let mut dst = [0_f32; 3];
View::new(&data, shape)?.cast_into(ViewMut::new(&mut dst, shape)?)?;
assert_eq!(dst, [2., 0., 255.]);

let mask = BinaryView::bytes(&data, shape)?;
mask.cast_into(ViewMut::new(&mut dst, shape)?)?;
assert_eq!(dst, [1., 0., 1.]);
```

On a `BinaryView`, both casts write the same zeros and ones. Packed
masks are read directly. To change only the mask storage, use
`mask.copy_into(dst)`. To select pixels from a numeric image, use
`src.compare_into(level, comparison, dst)`.

**Pointwise operations.** Import `Arithmetic`, `Comparison`, `Logic`,
`Operand` and `Unary` from [`chunkprocessing::types`](reference/rust.md#types).
Start with the input view and supply the destination last. Arithmetic accepts either a matching Float32 view
or a scalar. To put the scalar on the left, use `Operand::Scalar`.
The example divides 12 by each sample, then keeps only results in [2, 4].

```rust
use chunkprocessing::types::{Arithmetic, BinaryView, BinaryViewMut, Operand, Shape, View, ViewMut};

let shape = Shape::new([2, 2])?;
let src = View::new(&[2_f32, 3., 4., 6.], shape)?;
let mut values = [0.; 4];
Operand::Scalar(12.).arithmetic_into(src, Arithmetic::Divide, ViewMut::new(&mut values, shape)?)?;
let quotients = View::new(&values, shape)?;
let mut mask = [0; 4];
quotients.range_into([2., 4.], BinaryViewMut::bytes(&mut mask, shape)?)?;
let mut dst = [0.; 4];
quotients.mask_into(BinaryView::bytes(&mask, shape)?, 0., ViewMut::new(&mut dst, shape)?)?;
assert_eq!(dst, [0., 4., 3., 2.]);
```

For the opposite operand order, write `src.arithmetic_into(12., Arithmetic::Divide, dst)`.
For a single-input transform, use `src.unary_into(Unary::Square, dst)`.
These methods use contiguous images of the same shape at the origin.
Both `range_into` and `mask_into` also work with packed masks. No operation
needs an expanded scalar or an unpacked copy of a packed mask.

**Clamping.** Use `src.clamp_into([lo, hi], dst)` to limit Float32 samples
without rescaling them. For example, `[0., f32::INFINITY]` sets negative
intensities to zero. The lower bound applies first and the upper bound
last. Reversing the bounds gives the upper bound for every non-NaN sample.
NaN in any operand propagates. When choosing bounds, −0 precedes +0.
In .NET, `Native.ClampExtendedInto` accepts this full range of arguments.
`Native.ClampInto` checks for ordered finite bounds first.

**Intensity stretch.** To adjust contrast and convert samples in one pass,
supply an increasing input window and the desired output endpoints.
The destination determines the output type. Both types must implement
`types::Scalar`. Use the same call on a mask to assign intensities to
background and foreground. The mask contributes logical values 0 and 1
even when the source bytes contain other values.

```rust
use chunkprocessing::{BinaryView, Shape, View, ViewMut};

let shape = Shape::new([3])?;
let src = View::new(&[0_u16, 2048, 4096], shape)?;
let mut pixels = [0_u8; 3];
src.stretch_into([0., 4096.], [0., 255.], ViewMut::new(&mut pixels, shape)?)?;
assert_eq!(pixels, [0, 128, 255]);

let mask = BinaryView::bytes(&[0, 2, 255], shape)?;
mask.stretch_into([0., 1.], [255., 0.], ViewMut::new(&mut pixels, shape)?)?;
assert_eq!(pixels, [255, 0, 0]);
```

For the UInt16 example, use the Python call
`cp.stretch_into(src, 0, 4096, 0, 255, out)`. In .NET call
`Native.StretchInto(src, 0, 4096, 0, 255, dst)`. Both bindings accept all
64 pairings of signed and unsigned 8/16/32-bit integers and Float32/64.
Arithmetic uses Float64 for UInt32, Int32 or Float64 on either side and
Float32 otherwise. Quantize once at the final integer store. See the
[range and fusion rules](../spec/operations/typed-spans.md#fusion-conditions)
before replacing a stretch followed by a cast.

**Two vector fields.** Pass XYZ triples to
`linear_algebra::cross_fields_into(a, b, dst)` or `cp.cross3_into(a, b, out)`.
Use `Native.Cross3Into(ax, ay, az, bx, by, bz, cx, cy, cz)` in .NET.
Each component can be a separate buffer. Use matching Float32 or Float64
components. A × B rounds both products before subtraction. Use the existing
Rust `cross_into` for one field and a constant reference vector.
Both new bindings borrow the inputs and require disjoint caller-owned
outputs. Neither kernel needs scratch.

**Threshold equality matters.** For input `[4, 5, 6]` and level 5,
`cp.threshold_into(src, 5, out)` produces `[False, False, True]`.
`Native.ThresholdInto(src, 5, dst)` produces `[0, 1, 1]`.
In Rust choose `Comparison::Greater` for the Python result or
`Comparison::GreaterOrEqual` for .NET.

Rust uses the same `Comparison` for scalar thresholds and pairwise
comparisons. Import it from `chunkprocessing` or `chunkprocessing::types`.
The six choices are `Equal`, `NotEqual`, `Less`, `LessOrEqual`, `Greater`
and `GreaterOrEqual`. With a NaN on either side only `NotEqual` is true.
For example, `src.compare_into(5, Comparison::Less, dst)` selects samples
below 5. Use `src.compare_into(other, Comparison::Less, dst)` to compare
each sample with the corresponding value in another image.

Rust also exposes [registration](../spec/operations/registration.md),
PCA through `linear_algebra::Pca` and contiguous transforms through
`fft::Plan` with the `fft` feature. See the [complete operation index](../spec/README.md)
for additional Rust-only computations and experimental limits.

### Noise generation

Create one generator outside the loop. Each successful active call consumes
one draw per sample, including unchanged salt-and-pepper pixels. A generator
requires no image-sized storage, scratch buffer or per-call allocation.

```rust
use chunkprocessing::noise::{add_poisson_into, RandomGenerator};

let mut rng = RandomGenerator::new();
for (src, dst) in pixels.chunks(1024).zip(output.chunks_mut(1024)) {
    add_poisson_into(src, 3.0, &mut rng, dst)?;
}
```

```csharp
var rng = new RandomGenerator();
Native.AddPoissonInto(src, 3.0, rng, dst);
Native.AddNormalInto(src, 0.0, 1.0, rng, dst);
Native.SaltAndPepperInto(src, 0.01, 0.0, 255.0, rng, dst);
```

The C# calls illustrate three alternatives, each writing the destination.
Poisson adds counts with a constant rate. For reproducible experiments
use `RandomGenerator::seeded(42)` or `new RandomGenerator(42UL)`. On a given
build, keep the same parameters and sample order. Consecutive span sizes
may vary. Empty, identity and failed calls leave the generator unchanged.
Nonpositive deviation, rate or replacement probability gives an identity.

Give each worker its own generator. Changing the worker assignment can
change individual draws. For a fixed spatial realization under out-of-order
scheduling, use [indexed replay](../spec/operations/equalization-noise.md#caller-owned-random-generator).
When a halo reuses an earlier sample, retain the noisy sample if it must
remain identical. Generating noise again consumes a fresh draw.

### Dense equalization with a custom output range

For a custom Rust output interval, build a dense histogram for the pixel
type, then ask it for an equalizer. This example maps unsigned bytes into
the range 0–100.

```rust
use chunkprocessing::reductions::HistogramView;

let mut counts = [0; 256];
counts[7] = 2;
let h = HistogramView::dense::<u8>(&counts)?;
let mut plan = h.equalizer([0., 100.])?;
let mut dst = [0u8; 2];
plan.apply(&[7], &mut dst[..1])?;
plan.apply(&[7], &mut dst[1..])?;
assert_eq!(dst, [25, 75]);
```

The plan borrows the counts and owns its prefix and ranks. Call
`plan.reset()` before a new sweep. For caller-owned state see
[prepared histogram equalization](#prepared-histogram-equalization).

### Histogram queries

In the development build, borrow the final counts after merging partial
histograms. With consecutive or uniformly spaced bins, the view computes
coordinates during traversal. A 65,536-bin histogram saves 512 KiB if
the caller would otherwise construct a Float64 key array.

```rust
use chunkprocessing::reductions::HistogramView;

let h = HistogramView::integer(-1, &[3, 0, 3])?;
assert_eq!(h.otsu_threshold()?, 0.0);
assert_eq!(h.moments_threshold()?, 0.0);
assert_eq!(h.quantile(0.5)?, -1.0);
```

Each threshold query returns a single level. Apply the level separately to
as many chunks as needed. For the distribution itself, Rust offers
[histogram moments](../spec/operations/reductions.md#histogram-moments-rust-development-api).

```rust
use chunkprocessing::reductions::{HistogramView, mean, var, std, skew, kurt};

let h = HistogramView::integer(0, &[3, 0, 1])?;
let mu = mean!(h)?;
assert_eq!(mu, 0.5);
assert_eq!(h.moment(2, 0.0)?, 1.0);  // raw second moment
assert_eq!(h.moment(2, mu)?, 0.75);  // about the supplied center
assert_eq!(var!(h)?, h.central_moment(2)?);
assert_eq!(std!(h)?, 0.75_f64.sqrt());
assert!((skew!(h)? - 2. / 3_f64.sqrt()).abs() < 1e-12);
assert!((kurt!(h)? - 7. / 3.).abs() < 1e-12);
```

Counts are population weights. `var!` divides by total count, whereas
the streaming `Statistics` estimator uses the sample denominator.
`kurt!` is Pearson kurtosis (3 for a normal distribution). Skewness and
kurtosis are undefined for a constant image and return `ImageError::Kernel`.
Queries use constant space and never expand counts into samples.

For existing Float64 keys and counts, construct
`HistogramView::explicit(keys, counts)?` once and reuse it across queries. Use `HistogramView::uniform(first, step, counts)?`
when the representative of bin i is exactly `first + i * step`.
The view checks the total once. Its `prepare_equalization(prefix, rank)`
method also reuses that check. The replay mapping remains caller-selected.

```csharp
ReadOnlySpan<ulong> counts = [3, 0, 3];
var h = HistogramView.Integer(-1, counts);
double level = Native.OtsuThreshold(h);
double median = Native.Quantile(h, 0.5);
```

The .NET factories `Integer`, `Uniform` and `Explicit` borrow spans.
Each native call revalidates the backing data. Thresholds and quantiles ignore empty
bins, reject zero total mass and return the sole occupied coordinate for
a constant image. Otsu returns the midpoint at the first optimal split.
The histogram median is the lower middle observation. Direct selection
and local median filtering require no histogram view. See the
[numerical limits](../spec/operations/reductions.md#borrowed-histogram-estimators).

### Equalizing with edges or sparse keys

The [histogram view](reference/rust.md#reductionshistogramview) borrows both
the coordinates and the counts. Choose the method according to what the
coordinates mean. With left edges 0 and 10, the sample 5 belongs to the
first bin. With sparse keys 0 and 10, the same sample interpolates between
the two mapped midpoints without advancing either rank.

```rust
use chunkprocessing::reductions::HistogramView;

let h = HistogramView::explicit(&[0., 10.], &[2, 2])?;
let (mut prefix, mut rank) = ([0; 3], [0; 2]);
h.prepare_equalization(&mut prefix, &mut rank)?;
let src = [0., 5., 0.];
let mut dst = [0.; 3];
h.equalize_bins_into(&src, &prefix, &mut rank, &mut dst)?;
assert_eq!(dst, [1.25, 3.75, 1.25]);

rank.fill(0); // Start a separate sweep.
h.equalize_keys_into(&src, &prefix, &mut rank, &mut dst)?;
assert_eq!(dst, [1.25, 5., 3.75]);
```

For left edges, supply explicit Float64 coordinates or generate them with
`HistogramView::integer` or `HistogramView::uniform`. For sparse replay,
supply explicit keys of the same type as the samples. Int64 and UInt64
keys retain their full precision. Keep ranks across consecutive spans in
logical order.

### Prepared histogram equalization

For signed or unsigned 8-bit and 16-bit samples, build the dense histogram
in the first sweep. Prepare it once, then use the same rank array across
consecutive spans in the second sweep. Split a run of equal samples across
two calls and each occurrence still gets its own rank.

```csharp
using System;
using ChunkProcessing;

var counts = new ulong[65536];
counts[7] = 2;
var prefix = new ulong[counts.Length + 1];
var rank = new ulong[counts.Length];
Native.PrepareEqualization(counts, prefix, rank);
ushort[] src = { 7, 7 };
var dst = new ushort[2];
Native.EqualizePreparedDenseInto(src.AsSpan(0, 1), prefix, rank, dst.AsSpan(0, 1));
Native.EqualizePreparedDenseInto(src.AsSpan(1), prefix, rank, dst.AsSpan(1));
// dst is [16384, 49151]. The rank for 7 has wrapped to zero.
```

In Rust, the prepared call takes the cumulative counts directly. It is an
associated function so you can release the original counts before replay.

```rust
use chunkprocessing::reductions::HistogramView;

let mut prefix = vec![0; 65537];
let mut rank = vec![0; 65536];
{
    let mut counts = vec![0; 65536];
    counts[7] = 2;
    HistogramView::dense::<u16>(&counts)?.prepare_equalization(&mut prefix, &mut rank)?;
}
let mut dst = [0u16; 2];
HistogramView::equalize_prepared_dense_into(&[7, 7], &prefix, &mut rank, &mut dst)?;
assert_eq!(dst, [16384, 49151]);
```

Keep the prefix immutable and start each new enumeration with zeroed ranks. Each call checks only the visited bins
and takes O(samples) time. For a full validation on every span, keep counts
and use `h.equalize_dense_into(src, prefix, rank, dst)` or .NET
`Native.EqualizeDenseInto`. After a replay error discard the output and
ranks and restart from a valid model. See [prepared replay](../spec/operations/equalization-noise.md#prepared-dense-replay-issue-3).

### Packed binary images

Available in the development sources with matching native and managed or
Python builds. The published 0.1.0 packages predate these calls. Ordinary
NumPy bool and UInt8 APIs are unchanged. Keep a chain packed to save
conversions. A single short filter can be faster on bytes.

In Rust, pass the same `Shape<D>` to `BinaryView::bytes(data, shape)`
and `BinaryViewMut::packed(&mut packed_mask, shape)` to pack a mask with `copy_into`.
Rust infers `D` from the shape. A shape of `[1, 64, 128]` gives a 3D mask
with one plane, while `[64, 128]` gives a 2D mask.
Use `BinaryView::canonical` to require 0 or 1. Otherwise any nonzero byte
is foreground. Both views keep all 1–4 axes, and `shape()` returns the
logical dimensions. Equal buffer lengths alone cannot establish that two
masks align.

Start with the left input and put the destination last.
`a.compare_into(5, Comparison::Equal, dst)` tests every pixel against 5.
`a.compare_into(b, Comparison::Equal, dst)` tests corresponding pixels in two images.
For masks, `a.logic_into(b, Logic::And, dst)` combines foreground values.
For example, `BinaryView::logic_into` treats the bytes 2 and 1 as two
foreground pixels, so AND produces 1. On a `View<u8, D>`,
`a.bitwise_into(b, Logic::And, dst)` combines the individual bits and gives 0.
Likewise, `BinaryView::not_into` maps 1 to 0 and `View::bitwise_not_into`
maps 1 to 254. Difference means A AND NOT B in each representation.
For .NET byte spans, `LogicInto` uses bitwise AND, OR and XOR.
Difference and `NotInto` use foreground values. Import both `Comparison` and `Logic` from
`chunkprocessing::types`.

Choose the destination to match the storage you have.

| Source | Right operand | Destination |
|---|---|---|
| `View` at the origin, optionally strided | Scalar | `ViewMut<u8, D>` of the same shape, optionally strided |
| Contiguous `View` at the origin | Scalar or matching contiguous view | Contiguous byte `ViewMut<u8, D>` or byte or packed `BinaryViewMut<D>` |
| `Window` covering the output region | Scalar | `ViewMut<u8, D>` at the requested global coordinates |

All three use `src.compare_into(rhs, comparison, dst)`. Rust selects the
implementation from the argument types. Numerical views may have unused
trailing capacity.

Each packed row starts at bit zero of a fresh `u64`. A row of 65 pixels
needs two `u64` elements. The 63 unused high bits of the second element
must be zero on input. Slice binary buffers to their exact active lengths. Keep all destinations disjoint from
inputs and each other. [Binary image contract](../spec/operations/binary-images.md)

| Operation | Rust | Python | .NET Native |
|---|---|---|---|
| Encode or decode | `BinaryView::copy_into` | `pack_mask_into`, `unpack_mask_into` | `PackMaskInto`, `UnpackMaskInto` |
| UInt16 threshold | `src.compare_into(level, op, dst)` | `threshold_packed_into` (>) | `ThresholdPackedInto` (≥) |
| UInt16 comparisons | `src.compare_into(other, op, dst)` | `compare_packed_into` | `ComparePackedInto` |
| AND, OR, XOR, difference | `BinaryView::logic_into` | `packed_logic_into` | `LogicPackedInto` |
| Complement | `BinaryView::not_into` | `packed_not_into` | `NotPackedInto` |
| Foreground count | `BinaryView::count` | `packed_count` | `CountPacked` |
| ZYX directional morphology | `Ball::apply_packed` | `packed_zonohedral_into` | `PackedZonohedralInto` |
| One streamed plane | `BallPass::apply` | — | `BinaryPass.ApplyInto`, `BinaryPass.ApplyPackedInto` |

For example, count pixels with value at least 128. Python uses a strict
threshold, so the equivalent UInt16 level is 127.

```rust
use chunkprocessing::{BinaryView, BinaryViewMut, Comparison, Shape, View};
let shape = Shape::new([3])?;
let src = View::new(&[127u16, 128, 255], shape)?;
let mut packed_mask = [0u64];
let dst = BinaryViewMut::packed(&mut packed_mask, shape)?;
src.compare_into(128, Comparison::GreaterOrEqual, dst)?;
assert_eq!(BinaryView::packed(&packed_mask, shape)?.count(), 2);
```

```python
import numpy as np
import chunkprocessing as cp

src = np.array([127, 128, 255], dtype=np.uint16)
mask = cp.PackedMask.empty(src.shape)
cp.threshold_packed_into(src, 127, mask)
assert cp.packed_count(mask) == 2
```

```csharp
using ChunkProcessing;
ushort[] src = [127, 128, 255];
Span<ulong> packedMask = stackalloc ulong[1];
Native.ThresholdPackedInto(src, 128, 3, packedMask);
Console.WriteLine(Native.CountPacked(packedMask, 3)); // 2
```

Python can also borrow caller storage with `cp.PackedMask(packed_mask, width)`.
The shape property counts pixels and `mask.words` returns the original
array. Packing accepts Boolean arrays, including noncanonical true bytes.
.NET rejects mask bytes outside 0 and 1. Both unpack to 0/1.

For a resident ZYX volume, supply a separate packed work volume for
nonzero radii. Reuse it across successive filters. Each call checks
the high padding bits of every partial input row once, even when reusing
the same storage. Destination and scratch may be uninitialized. The directional
approximation has zero exterior after each pass. Use `grey_plan` for
arbitrary footprints or reflected boundaries.

```python
# src is a dense ZYX UInt16 volume.
a, b, work = (cp.PackedMask.empty(src.shape) for _ in range(3))
cp.threshold_packed_into(src, 127, a)
cp.packed_zonohedral_into(a, "open", 3, b, scratch=work)
cp.packed_zonohedral_into(b, "close", 5, a, scratch=work)
foreground = cp.packed_count(a)
```

For streaming, lend the clipped planes
required by each pass. No full work volume is needed. The caller retains
each intermediate through its last use. Each streamed call validates
the padding of its required inputs independently.

## Fourier transforms

The [Fourier transforms](../spec/operations/fft-plans.md) use unshifted
frequencies and ZYX shapes. Forward is unscaled,
inverse divides by the transformed sample count. Use Float32 for real data
and Rust `Complex32` (NumPy `complex64`) for spectra. A real plan stores only W/2 + 1 bins along X
(integer division). Keep the original spatial width for the inverse.

To build a complex input from two channels, see
[complex samples](#vector-fields-and-complex-samples).
Use `fft::component_into` to extract one component, `fft::conjugate_into`
to conjugate pairs and `fft::shift_into` to center frequencies.

**Rust transforms with the `fft` feature.** For one transform, pass dense views. The functions prepare the
transform, allocate temporary workspace and release both on return.
The output always belongs to the caller.

```rust
use chunkprocessing::{Shape, fft, View, ViewMut};

let x = [1.0; 30];
let mut f = [fft::Complex32::default(); 18];
let mut y = [0.0; 30];
let spatial = Shape::new([2, 3, 5])?;
let spectrum = Shape::new([2, 3, 3])?;
fft::forward_real_into(View::new(&x, spatial)?, ViewMut::new(&mut f, spectrum)?)?;
fft::inverse_real_destructive_into(ViewMut::new(&mut f, spectrum)?, ViewMut::new(&mut y, spatial)?)?;
```

The destructive inverse reuses `f` for intermediate values and writes the
reconstructed image to `y`. You still own both buffers. To keep the
spectrum, use `fft::inverse_real_into` with an immutable input view.

Choose a transform based on the input format and whether you need the
original data again. Use depth one for an XY transform.

| Rust operation | Forward | Inverse |
|---|---|---|
| Real image and packed spectrum, keep input | `forward_real_into` | `inverse_real_into` |
| Real image and packed spectrum, allow input overwrite | `forward_real_destructive_into` | `inverse_real_destructive_into` |
| Complex volume, keep input | `forward_into` | `inverse_into` |
| Complex volume, replace input with result | `forward_in_place` | `inverse_in_place` |

For a disposable real image, pass a mutable source view to
`fft::forward_real_destructive_into`. Each X row goes directly to the FFT.
This saves one reusable row of `4 * W` bytes and avoids copying every
sample. Both destructive calls write to a **separate destination**.
The original input contents are unspecified after execution.

**Reusable Rust plans.** The same names work on `fft::Plan` with flat
slices and caller-owned scratch. For example, to reuse a real image
buffer after its last read and reconstruct into it later, use

```rust
use chunkprocessing::{fft::{Complex32, Plan}, Shape};

let plan = Plan::real(Shape::new([2, 3, 5])?)?;
let mut image = [1.0; 30];
let mut spectrum = [Complex32::default(); 18];
let len = plan.forward_work_len().max(plan.inverse_work_len());
let mut work = vec![Complex32::default(); len];
plan.forward_real_destructive_into(&mut image, &mut work, &mut spectrum)?;
plan.inverse_real_destructive_into(&mut spectrum, &mut work, &mut image)?;
```

The two queries count `Complex32` elements. The preserving real forward
`plan.forward_real_into(src, row, work, dst)` also needs a row of W Float32
samples. The preserving inverse `plan.inverse_real_into(src, spectrum, work, dst)`
needs a writable `spectrum` of at least `src.len()` complex values,
or `8 * D * H * (W / 2 + 1)` bytes. A complex plan takes
`(src, work, dst)` for a separate result or `(data, work)` for in-place calls.

The internal FFT engine selects the implementation
when planning. On macOS arm64 it specializes 256- and 512-point strided
passes by default. RustFFT handles other lengths and platforms.
The same call supports either backend. Numerical comparisons across
builds should use the [FFT tolerances](../spec/operations/fft-plans.md#layout-and-mathematics).

**Memory layout.** Each complex sample occupies eight bytes, two native-endian
Float32 values in the order `real, imaginary`. X varies fastest. The same
bytes back all three interfaces. Rust `Complex32` names the precision of
each component. NumPy `complex64` names the size of the pair. In F# use
`Chunk<float32>` or a span of `single`. F# `float` and
`System.Numerics.Complex` use double precision and have incompatible layouts.

| For a row of C complex samples | Representation |
|---|---|
| Rust | C values of `fft::Complex32` |
| NumPy | C values of `np.complex64` |
| StackProcessing | 2C values of `float32` in the active chunk span |
| .NET Z pass | H × C complex columns per plane, 8 × H × C active bytes per plane |

For example, real widths 4 and 5 both produce C = 3. NumPy sees shape
`(D, H, 3)`. Each F# plane has storage size `(6UL, H, 1UL)`. Preserve
`LogicalSize` and `HermitianPackedComplex64Interleaved(0, W)`. Axis 0 in
StackProcessing's XYZ metadata corresponds to NumPy axis −1. Full complex
uses C = W. Pass the original width to the inverse in both cases.

To inspect a C-contiguous NumPy spectrum without copying, use
`pairs = f.view(np.float32).reshape(*f.shape, 2)`. Then
`pairs[z, y, x, 1]` is the imaginary part, corresponding to the F#
plane's float at `2 * (y * C + x) + 1`. Keep the original complex array
for FFT calls. A set of separately allocated planes shares this sample
layout but cannot be viewed as a single contiguous NumPy volume.

For repeated transforms, prepare a plan once and reuse it.

| Computation | Rust with `fft` | Python | .NET |
|---|---|---|---|
| Real XYZ | `fft::Plan::real(shape)` | `cp.fft_plan((d,h,w))` | `FftPlan.RealXYZ(shape)` |
| Complex XYZ | `fft::Plan::complex(shape)` | `cp.fft_plan((d,h,w), real=False)` | `FftPlan.ComplexXYZ(shape)` |
| One XY plane | Use depth one | Use depth one | `FftPlan.RealXY(h,w)` or `ComplexXY(h,w)` |
| Complex Z in place | `fft::Plan::complex_1d(d)` | — | `FftPlan.ComplexZ(d)` |

Python plans support `forward_into` and `inverse_into`. Preallocate a
flat Float32 workspace using `plan.workspace_len()` or let the call
allocate it. A preserving real inverse uses one additional packed
spectrum. Complex plans also offer `forward_in_place` and `inverse_in_place`
on one writable array. For real data, save memory by giving up the packed
spectrum after its last use.

```python
import numpy as np
import chunkprocessing as cp

x = np.arange(30, dtype=np.float32).reshape(2, 3, 5)
with cp.fft_plan(x.shape) as plan:
    d, h, w = x.shape
    f = np.empty((d, h, w // 2 + 1), np.complex64)
    work = np.empty(max(plan.workspace_len(),
                        plan.workspace_len(True, consume=True)), np.float32)
    plan.forward_into(x, f, work)
    restored = plan.inverse_consume(f, np.empty_like(x), work)
np.testing.assert_allclose(restored, x, atol=1e-5)
```

For a reusable spectrum, call `inverse_into` and size the inverse
workspace with `plan.workspace_len(True)`. Supply a Hermitian-compatible
spectrum to either real inverse. For a full complex transform, use
`cp.fft_plan(x.shape, real=False)` on a complex64 volume.

Python and .NET workspace lengths count **Float32** elements and include
the extra row for a real forward transform. Both bindings preserve the
real input. The destructive forward is available in Rust.

For a batch of independent signals, create `fft::Plan::complex_1d(length)`
and call `plan.forward_1d_in_place(&mut blocks, batch_size, &mut work)`
or `plan.inverse_1d_in_place(&mut blocks, batch_size, &mut work)`.
The logical shape is `[length, batch_size]`. Each block holds one or more
complete groups of `batch_size` adjacent samples, one per signal.
For a Z pass, use `length = D` and `batch_size = H * C`. The same plan
can process a shorter final batch. Every signal must still be complete.

In .NET a complex sample occupies two adjacent floats, real first.
For a real XY plane, call `xy.ForwardInto(input, packed, scratch)`
with exactly `2 * h * (w / 2 + 1)` output floats. Write directly to
each final unpublished plane. Release the real input after its last use.
With StackProcessing's F# helpers use the active spans directly.

```fsharp
xy.ForwardInto(Chunk.span<float32> input, Chunk.span<float32> packed, scratchXY)
let descriptor = Plane(uint64 localZ, packed.Bytes, packed.ByteLength)
```

Keep the chunk alive until its last use. The descriptor uses a zero-based
Z within this transform, independent of the global chunk index.
For an exclusive array of those planes use the following Z pass.

```csharp
using var z = FftPlan.ComplexZ(depth);
int columns = checked(height * (width / 2 + 1));
var scratch = new float[Math.Max(z.ForwardScratchLength, z.InverseScratchLength)];
var table = new byte[Native.PlaneWorkspaceBytes(planes.Length)];
z.ForwardZInPlace(planes, columns, scratch, table);
// Use the spectrum here. The inverse overwrites the same planes.
z.InverseZInPlace(planes, columns, scratch, table);
```

Finish with `xy.InverseConsume(packed, output, scratchXY)` for each
exclusive plane. A real XY plan needs `ForwardScratchLength` for forward,
`ConsumeScratchLength` for destructive inverse or `InverseScratchLength`
for preserving inverse. For full complex data use `ComplexXY`, `width * height` columns
and `ForwardInPlace` or `InverseInPlace`. Size scratch for each plan
or reuse the largest rental for sequential calls. A Z call requires the
entire transformed depth. When memory is limited, supply fewer columns
at a time using a full-depth dense tile. The host owns any temporary
storage.

## Readers and writers

Pick the format by its unit of transfer. TIFF uses physical page indices,
Zarr block calls use chunk-grid indices and HDF5 uses logical sample
coordinates. All indices start at zero. Pass native-endian, packed data
with the last axis fastest. Lend only the active bytes or elements of a
pooled buffer. Keep it alive until the synchronous call returns.

Each format has an independent Cargo workspace. Installed packages
resolve their own native libraries. For source builds, follow the format
link for prerequisites, filenames and verification commands. Set the
Python library variable to an absolute path or place the matching .NET
native library beside `ChunkProcessing.dll`.

| Build and examples | Rust crate and Python module | Python library variable | .NET handles in `ChunkProcessing` |
|---|---|---|---|
| [TIFF and BigTIFF](../tiff/README.md) | `chunkprocessing_tiff` | `CHUNKPROCESSING_TIFF_LIB` | `TiffReader`, `TiffWriter` |
| [Local Zarr v3](../zarr/README.md) | `chunkprocessing_zarr` | `CHUNKPROCESSING_ZARR_LIB` | `ZarrArray` |
| [HDF5](../hdf5/README.md) | `chunkprocessing_hdf5` | `CHUNKPROCESSING_HDF5_LIB` | `Hdf5Reader`, `Hdf5Writer` |

For Rust, add the desired crates as path dependencies. For example, from
an application directory beside this checkout use the following entries.

```toml
[dependencies]
chunkprocessing-tiff = { path = "../ChunkProcessing/tiff" }
chunkprocessing-zarr = { path = "../ChunkProcessing/zarr" }
chunkprocessing-hdf5 = { path = "../ChunkProcessing/hdf5" }
```

TIFF also requires the [pinned geotiff-rust checkout](../tiff/README.md#source-and-build).
The Rust snippets in the three guides can share this entry point. Keep
each example in its own scope because the crates use some of the same type
names. The error bounds allow `?` to propagate HDF5 and Zarr errors.

```rust
fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    // Insert a format example here.
    Ok(())
}
```

### Completion, failure and memory

- **TIFF and HDF5** stage new files by default. Finish explicitly in Rust or .NET.
  In Python a normal writer context exit finishes and an exception aborts.
  Closing or disposing an unfinished writer attempts to remove the stage.
  Staged publication requires local hard-link support. All file modes refuse
  to replace an existing file. TIFF also offers direct-exclusive output
  for a caller-owned private directory.
- **Zarr** replaces each key individually in an existing array. Earlier keys
  remain visible after a later failure. The host creates metadata, handles
  incomplete datasets and decides when to expose a new store.
- **All formats** require stable metadata and coordinated access. Discard
  a destination after a failed transfer. Finishing a file or replacing a key
  provides no directory sync guarantee. The caller schedules workers and
  budgets live buffers, metadata, codec scratch and caches per active handle.
  Size limits below apply to individual transfers or storage blocks.

## TIFF and BigTIFF

[Build the optional format library](../tiff/README.md) with the pinned
geotiff-rust checkout. It is independent of the numerical ABI.

| Task | Rust crate chunkprocessing_tiff | Python module chunkprocessing_tiff | .NET namespace ChunkProcessing |
| --- | --- | --- | --- |
| Open and inspect | Reader::open, page_count, page_info, description | TiffReader, page_count, page_info | TiffReader, PageCount, PageInfo, Description |
| Decode one physical IFD | read_page_into | read_page_into | ReadPageInto |
| Stream file output | Writer::create, write_page | TiffWriter, write_page | TiffWriter, WritePage |
| Create directly in a private directory | `Writer::create_direct` | `TiffWriter(path, direct=True)` | `TiffWriter.CreateDirect(path, options)` |
| Finalize or abort | finish, abort, Drop | finish, abort, context manager | Finish, Abort, Dispose |
| Whole images or stack | Loop over borrowed pages | read_tiff, write_tiff, read_stack, write_stack | Loop over active subspans |

Start with `page_info(index)` or `PageInfo(index)`. Check status zero
before allocating and reading. The default read limits are 1 GiB per page
and 64 MiB per stored or decoded block. Tiled reads require explicit
opt-in and can use a second decoded page. Python's scalar helpers use YX
or ZYX. Use explicit page calls for RGB8 or paired floats. The default publishes one file at a time.

**Direct-exclusive TIFF output** creates the requested file immediately.
Use it only in a private work directory. On any failure, including creation
or abort, the host owns partial files. Finish every writer, join workers
and verify the series before publishing the directory once. Python `write_tiff` and
`write_stack` also forward `direct=True`. Neither publishes a directory.


Use explicit supported layouts and native-endian, tightly packed samples.
See the [TIFF specification](../spec/operations/tiff.md) for memory ownership and compatibility.

Portable Deflate is the default. The optional [libdeflate
build](../tiff/README.md#selecting-a-deflate-build) has the same
entry points, level numbering and pixel semantics. Compressed sizes
and workspace requirements differ.

## HDF5 regions

Open a dataset by name. Pass zero-based origin and extent in dataset
order. Buffers hold native scalar values with the last axis fastest.
The Python extent is the shape of the supplied array. Ranks 1–5 support
signed and unsigned 8/16/32/64-bit integers and Float32/64. A region can
cross multiple chunks. The default decoded limit is 64 MiB per chunk. For a full
dataset pass a zero origin and the dataset shape. A writer can patch regions
until finish. Existing files are read-only. Unwritten values are zero.

| Operation | Rust | Python | .NET |
|---|---|---|---|
| Open | `Reader::open` | `Hdf5Reader` | `Hdf5Reader` |
| Read | `read_into(origin, count, dst)` | `read_into(origin, dst)` | `ReadInto<T>(origin, count, dst)` |
| New file | `Writer::create::<T>` | `Hdf5Writer` | `Hdf5Writer.Create<T>` |
| Write | `write(origin, count, src)` | `write(origin, src)` | `Write<T>(origin, count, src)` |
| Publish | `finish()` | `finish()` or successful context exit | `Finish()` |
| Discard unfinished file | Drop | `close()` | `Dispose()` |

See [source build and examples](../hdf5/README.md), [supported types,
filters and ownership](../spec/operations/hdf5.md).

## Local Zarr v3

Open an existing array directory once. Each block call transfers one complete
storage block in native byte order, including padding. Pass zero-based
chunk indices in metadata order. Volume calls accept the logical shape
and internally handle partial edges with at most one reusable chunk for
gather/scatter. The caller owns all image buffers.

| Operation | Rust | Python | .NET |
|---|---|---|---|
| Open | `ZarrArray::open(path, access, limit)` | `ZarrArray(path, access="read")` | `new ZarrArray(path)` |
| Read | `read_chunk_into(index, dst)` | `read_chunk_into(index, dst)` | `ReadChunkInto(indices, destination)` |
| Replace | `write_chunk(index, src)` | `write_chunk(index, src)` | `WriteChunk(indices, source)` |
| Read volume | `read_into(dst)` | `read_into(dst)` | Host traverses blocks |
| Write volume | `write(src, skip_fill)` | `write(src, *, skip_fill=False)` | Host traverses blocks |
| Release | Drop | Context manager or `close()` | `using` or `Dispose()` |

Default access is read-only. For writes use Rust `Access::Close`, Python
`access="close"` or .NET `ZarrAccess.Close`. Use `SyncAll`, `"sync"` or
`ZarrAccess.SyncAll` to sync each staged file before renaming it. Missing
keys read as the declared fill. Whole-array writes with `skip_fill=True`
can omit absent keys whose pixels match the fill bit for bit. Existing
keys are replaced, including when writing fill over prior data.

The default decoded chunk limit is 64 MiB. Keep the block interface for
host-scheduled parallelism and cancellation
between keys. Whole-array calls traverse keys serially.

See [build and examples](../zarr/README.md) and [layout and durability](../spec/operations/zarr.md).
The optional library is independent of the computational bindings.
