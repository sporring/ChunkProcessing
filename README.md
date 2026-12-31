# ChunkProcessing

ChunkProcessing is a low-level Rust library for scientific image processing,
with Python and .NET bindings. Use it when you need control over where
pixels live, how much temporary memory an operation needs and when a
buffer can be reused.

The v0.2.0 development API processes both 2D images and 3D volumes.
An image uses YX storage and a volume uses ZYX storage, with X contiguous.
Many operations accept either rank, while some specialized operations
and streaming interfaces have specific dimensional requirements. A
single-plane volume remains a 3D image and can therefore have different
boundary behavior from a 2D image. See [2D images](docs/API.md#two-dimensional-images)
for examples in all three languages.

[User guides](docs/README.md) · [API guide](docs/API.md) · [Readers and writers](docs/API.md#readers-and-writers) · [Python](docs/API.md#python) · [.NET](docs/API.md#net) · [Rust](docs/API.md#rust)

> An algorithm operates on a logical image region independently of its physical partitioning. The caller determines storage, lifetime, scheduling and execution granularity. ChunkProcessing determines numerical computation and required input support.

**Published release [v0.1.0](https://github.com/sporring/ChunkProcessing/tree/v0.1.0)** ·
[Installation](#installation) · [v0.1.0 API guide](https://github.com/sporring/ChunkProcessing/blob/v0.1.0/docs/API.md)

**Next release v0.2.0 (in preparation)** · [Build from source](docs/API.md#build-from-source) ·
[Release history](RELEASES.md) · [Detailed changes](CHANGELOG.md) · [2D images](docs/API.md#two-dimensional-images)

The examples below use v0.1.0 unless marked as development features.
For v0.2.0 development, build the bindings and native library from the
same checkout. Local candidate builds use `0.2.0`; this version is not yet published.
Python and .NET require numerical API revision 11. Both use [ABI 3](spec/bindings.md#numerical-compatibility).

## Installation

The Python and .NET packages include precompiled Rust libraries for
macOS (Apple Silicon and Intel), Windows x64 and Linux x64 (glibc 2.35
or later). You can use them without installing Rust.

[Version 0.1.0](https://github.com/sporring/ChunkProcessing/releases/tag/v0.1.0)
passed [installation checks on all four platforms](https://github.com/sporring/ChunkProcessing/actions/runs/51168803403).
Rust users can [build from source](docs/API.md#build-from-source).

### Python via PyPI

In a virtual environment with Python 3.12 or newer, install the
[numerical library](https://pypi.org/project/chunkprocessing/) including
FFT support. Pip installs NumPy 2 or newer as a dependency.

```sh
python -m pip install "chunkprocessing==0.1.0"
```

For file I/O, include any combination of the `tiff`, `zarr` and `hdf5`
extras. This command installs the numerical library and all three formats.

```sh
python -m pip install "chunkprocessing[tiff,zarr,hdf5]==0.1.0"
```

Import each format separately as `chunkprocessing_tiff`,
`chunkprocessing_zarr` or `chunkprocessing_hdf5`.

### C# and F# via NuGet

Install the [numerical package](https://www.nuget.org/packages/ChunkProcessing/)
from the directory containing your .NET 10 project.

```sh
dotnet package add ChunkProcessing --version 0.1.0
```

The package includes the managed API and native libraries. NuGet selects
the native library for your platform. See the [C# and F# examples](docs/API.md#maximum-in-three-languages).

For file I/O, add the packages you need. Each one also pulls in the
matching numerical package.

```sh
dotnet package add ChunkProcessing.Tiff --version 0.1.0
dotnet package add ChunkProcessing.Zarr --version 0.1.0
dotnet package add ChunkProcessing.Hdf5 --version 0.1.0
```

## A first example

Apply a 3 × 3 × 3 maximum to a NumPy volume. A bright voxel influences
both neighboring planes. The result goes straight into the array you supply.

```python
import numpy as np
import chunkprocessing as cp

volume = np.zeros((3, 5, 7), dtype=np.uint16)  # Z, Y, X
volume[1, 2, 3] = 100
result = np.empty_like(volume)

cp.maximum_into(volume, result)
assert result[0, 2, 3] == 100  # True
assert np.count_nonzero(result) == 27  # True
```

You can reuse `result` for the next volume. See [the same operation in
Rust and C#](docs/API.md#maximum-in-three-languages) and [local setup](docs/API.md#build-from-source).

## Reading and writing images

The optional [storage libraries](docs/API.md#readers-and-writers) share
Rust implementations with Python and .NET. Install only the formats you
need using the [matching packages](docs/README.md#optional-storage-packages).
The caller owns the buffers, scheduling and dataset interpretation.

| Format and setup | Unit of work | Output |
|---|---|---|
| [TIFF and BigTIFF](tiff/README.md) | One physical page, with Python helpers for scalar volumes and stacks | Append pages, then finish. [Direct creation](tiff/README.md#private-series-output) for private series |
| [Local Zarr v3](zarr/README.md) | One padded storage chunk, or a resident logical array in Rust and Python | Replace individual keys in an existing array |
| [HDF5](hdf5/README.md) | A packed region of a named dataset, including regions spanning storage chunks | Write regions of one dataset in a new file, then finish |

## Choosing an interface

| Interface | What you provide | Typical use |
|---|---|---|
| Rust | Slices, views and borrowed windows over dense data, slabs or a grid of chunks | Compute a region using real neighbors across chunk boundaries |
| Python | Contiguous NumPy arrays or explicit Z windows in development builds | Process resident images and volumes without implicit layout conversions |
| .NET | Typed spans or independently allocated planes with active byte lengths | Integrate kernels into pooled, streaming F# or C# pipelines |

### Complete images and windows in v0.2.0 development

Use the short call for a complete image. When the input spans several
allocations or you need only part of the output, supply a window.
Both paths use the same numerical kernel.

| Interface | Complete input and output | Borrowed window |
|---|---|---|
| Rust | `maximum_into(view, axes, dst)` | `maximum_windowed_into(window, axes, dst)` |
| Python | `cp.maximum_into(src, dst)` | `window.maximum_into(z, dst)` |
| .NET | `Native.MaximumInto(shape, src, dst)` | `Native.MaximumWindowInto<T>(shape, slabs, z, dst)` |

In Rust, pass the source first, then parameters and the destination.
For example, `median::median_into(src, radius, dst)` manages its own scratch.
To reuse storage, call `median::median_with_workspace_into(src, radius, work, dst)`
or `median::median_windowed_into(window, radius, work, dst)`. See the
[v0.2.0 signatures](spec/operations/argument-order.md) for multi-output calls.

For [Gaussian smoothing](docs/API.md#gaussian-smoothing), prepare `let g = Gaussian::new([sz, sy, sx])?;`
and call `g.convolve(view, dst)` or `g.convolve_windowed(window, work, dst)`.
The default uses zero beyond the physical image edges and runs one pass per
active axis, using at most two scratch planes. To change only the exterior,
use `let g = g.boundary(Boundary::Reflect);` for all axes or
`let g = g.boundaries([z, y, x]);` for separate rules.

For a uniform mean, use `convolution::Box::new([rz, ry, rx])?`.
Gaussian and box filters are separable. Both use the same `convolve`,
`convolve_with_workspace` and `convolve_windowed` methods as a custom kernel.

For your own weights, use `Kernel::new(weights)?` or supply three 1D kernels
in XYZ execution order with `Kernel::separable([kx, ky, kz])?`.
Call `kernel.convolve(view, dst)` or `kernel.correlate(view, dst)`.
For a different exterior, use e.g. `kernel.boundary(Boundary::Constant(10.))`.
The [boundary rules](spec/operations/boundary.md) apply equally to borrowed windows.
For example, call `kernel.convolve_windowed(window, work, dst)` on a streamed region.

These full-volume calls manage temporary storage automatically. Fixed kernels
need none. To reuse storage, query `kernel.required_workspace(shape)?` in
sample elements and call `kernel.convolve_with_workspace(view, work, dst)`.
See [reusing Rust filters](docs/API.md#reuse-rust-filters).

For a radius-one maximum in a deep stack, the interior output plane needs
only three input planes. The host can keep those planes alive, lend them
to the kernel and retire the oldest when no longer needed. No combined
halo image is required. Rust [plane calls](docs/API.md#borrow-full-xy-planes-in-rust)
can reuse a checked `PlaneWindow` for numerical images or a
`BinaryPlaneWindow` for byte and packed masks across successive outputs.
Filtering each piece as a separate image creates artificial boundaries.

Memory requirements vary by operation. Thresholding a contiguous chunk
needs only input and output, regardless of how many planes it spans.
The [median filter](docs/API.md#median-filter) lets you choose
between minimum workspace and optional rolling histograms for 5³ and 7³
UInt8 and UInt16 neighborhoods. Both give identical results.
[Six-connected labeling](spec/operations/slab-labels.md)
in the Rust and .NET development builds can process separate planes.
The caller retains global equivalences and replays labels after the final
join. In development builds, Python labeling accepts either one array
or a list of Z slabs covering the entire image. Spline interpolation
needs a coefficient field. The [API guide](docs/API.md) describes the
storage contract and which entry points support streaming.

## What you can compute

The [Rust module map](docs/API.md#rust-modules) follows the source
directories. Use `convolution` for Gaussian smoothing and `derivatives` for
Gaussian derivatives and structure tensors. Use `color` for RGB channels,
`linear_algebra` for PCA and symmetric eigensystems, and `statistics` for
histograms, threshold estimation and ordered histogram replay. Clamp and stretch intensities directly on `View`.
Use `geometry` to locate keypoints, [extract surfaces](docs/API.md#extracting-surfaces),
[draw geometry](docs/API.md#drawing-geometry) and
[measure lengths, areas and volumes](docs/API.md#measuring-geometry-and-masks). Rust points and triangles use [named coordinates](docs/API.md#spatial-indices-and-cartesian-components).
Use `point.xyz()` for calculations and `point.zyx()` for volume indexing. Python and .NET keep their own call names.

The [shared types](docs/API.md#vector-fields-and-complex-samples) describe
the storage. For example, `Vector3<&[f32]>` borrows the X, Y and Z
components of a vector image from three independent buffers.
Call `field.magnitude_into(dst)` to measure each vector or
`field.project_into(basis, dst)` to multiply by the rows of a `Matrix3`.

- [Filters](docs/API.md#filters) include median, convolution, Gaussian smoothing and derivatives.
- [Morphology](docs/API.md#morphology) includes extrema, [exact and zonohedral ball operations](docs/API.md#ball-morphology-in-rust), connected components, bounding boxes and distance transforms. Import them from `chunkprocessing::morphology` in the Rust development API.
- [Fourier transforms](docs/API.md#fourier-transforms) include real and complex transforms in all three languages. Rust and .NET also support separate XY and Z passes across independently allocated planes. In Rust, use `types::complex_from_cartesian_into` or `types::complex_from_polar_into` to build complex samples. Enable the `fft` feature for `fft::forward_into` and `fft::inverse_into`.
- [Resampling](docs/API.md#resampling) includes resizing, coordinate interpolation and affine transformations.
- [Measurements and features](docs/API.md#measurements-and-features) include statistics, [histogram moments and thresholds](docs/API.md#histogram-queries), structure tensors and keypoint responses. Rust [borrows the six independent matrix entries](docs/API.md#named-symmetric-matrices-in-rust) separately. For [symmetric 3×3 matrices](docs/API.md#batched-symmetric-matrices), request eigenvalues, one direction or the full eigensystem.
- [Packed binary images](docs/API.md#packed-binary-images) in the development sources support thresholding, comparisons, logic, morphology and foreground counts. Keep masks packed between operations or continue using byte masks.
- [Intensity, masks and components](docs/API.md#intensity-masks-and-components) include thresholding, noise and vector operations. Rust and .NET can [prepare a dense histogram once](docs/API.md#prepared-histogram-equalization) and equalize successive spans in order.

## Compatibility

Use matching versions of the bindings and native libraries. For local builds,
follow the [source instructions](docs/API.md#build-from-source).

The [private C ABI](spec/bindings.md) connects both bindings to Rust.
See the [change log](CHANGELOG.md), [contribution guide](CONTRIBUTING.md)
and [software citation](CITATION.cff).

## Development

The [Rust source guide](CONTRIBUTING.md#finding-a-rust-implementation)
groups implementations by operation, including the complete-image and
windowed entry points.

Run `cargo test --workspace --locked` for Rust conformance tests.
See [binding checks](bindings/README.md), [reference checks](reference/README.md)
and [documentation checks](CONTRIBUTING.md#maintaining-the-reference) for the other suites.

[Developer notes](notes/README.md) · [Benchmarks](benchmarks/README.md) · [Design](DESIGN.md) · [Operation specifications](spec/README.md) · [Numerical policy](spec/numerics.md) · [CPU portability](notes/CPU.md) · [Roadmap](notes/ROADMAP.md)

[Mozilla Public License 2.0](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
