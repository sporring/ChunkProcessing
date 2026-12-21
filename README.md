# ChunkProcessing

ChunkProcessing is a low-level Rust library for scientific image processing,
with Python and .NET bindings. Use it when you need control over where
pixels live, how much temporary memory an operation needs and when a
buffer can be reused.

[API guide](docs/API.md) · [Python](docs/API.md#python) · [.NET](docs/API.md#net) · [Rust](docs/API.md#rust) · [Benchmarks](benchmarks/README.md)

> An algorithm operates on a logical image region independently of its physical partitioning. The caller determines storage, lifetime, scheduling and execution granularity. ChunkProcessing determines numerical computation and required input support.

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
assert result[0, 2, 3] == 100
assert np.count_nonzero(result) == 27
```

You can reuse `result` for the next volume. See [the same operation in
Rust and C#](docs/API.md#maximum-in-three-languages) and [local setup](docs/API.md#build-from-source).

## Choosing an interface

[HDF5](hdf5/README.md) supports logical region reads and staged new-file
writes without linking libhdf5. Supply a contiguous buffer for the selected
region. See the [h5py comparison](benchmarks/hdf5/README.md) for compressed
and uncompressed datasets.

[Local Zarr v3](zarr/README.md) is available as an optional Rust library
with Python and .NET bindings. Read or replace complete storage blocks
in existing raw, Zstd or Blosc arrays. Rust and Python also accept
[whole dense arrays](benchmarks/zarr/VOLUME.md) with at most one decoded
chunk of traversal scratch. The host owns the hierarchy and
scheduling. See [the pipeline measurements](benchmarks/zarr/README.md)
for memory costs and write durability choices.

[TIFF and BigTIFF](tiff/README.md) are available through a separate
opt-in Rust library with Python and .NET bindings. Read directly into a
caller-owned page or write successive borrowed pages. The [format guide](docs/API.md#tiff-and-bigtiff)
covers build requirements and limitations. The [optional libdeflate
backend](benchmarks/tiff/DEFLATE.md) uses the same interfaces.

| Interface | What you provide | Typical use |
|---|---|---|
| Rust | Slices, views and borrowed windows over dense data, slabs or a grid of chunks | Compute a region using real neighbors across chunk boundaries |
| Python | Whole, contiguous NumPy arrays and optional reusable scratch | Process resident images and volumes without implicit layout conversions |
| .NET | Typed spans or independently allocated planes with active byte lengths | Integrate kernels into pooled, streaming F# or C# pipelines |

For a radius-one maximum in a deep stack, the interior output plane needs
only three input planes. The host can keep those planes alive, lend them
to the kernel and retire the oldest when no longer needed. No combined
halo image is required. Calling a whole-volume filter separately on each
piece would instead create artificial image boundaries.

Memory requirements vary by operation. A threshold needs only input and
output. A median needs scratch for its neighborhood. Connected-component
labeling needs global state, and spline interpolation needs a coefficient
field. The [API guide](docs/API.md) describes the storage contract and
which entry points support streaming.

## What you can compute

- [Filters and morphology](docs/API.md#filters-and-morphology) include extrema, median, convolution, Gaussian smoothing and derivatives.
- [Geometry and objects](docs/API.md#geometry-and-objects) include resampling, labeling, bounding boxes and distance transforms.
- [Measurements and features](docs/API.md#measurements-and-features) include statistics, histograms, structure tensors and keypoint responses. For [symmetric 3×3 matrices](docs/API.md#batched-symmetric-matrices), request eigenvalues, one direction or the full eigensystem.
- [Intensity, masks and components](docs/API.md#intensity-masks-and-components) include thresholding, noise and vector operations. Rust and .NET can [prepare a dense histogram once](docs/API.md#prepared-histogram-equalization) and equalize successive spans in order.
- [Fourier transforms](docs/API.md#fourier-transforms) support real and complex volumes in all three languages. Rust and .NET also support separate XY and Z passes, with in-place Z across independently allocated planes.

## Release status

Pre-release. Python wheels on **PyPI** and .NET packages on **NuGet**
are planned. Use matching local builds of the bindings and native library
today. The public API can still change. The [private C ABI](spec/bindings.md)
connects the two bindings to Rust.

## Development

Run `cargo test --workspace --locked` for Rust conformance tests.
See [binding checks](bindings/README.md), [reference checks](reference/README.md)
and [documentation checks](docs/API.md#maintaining-the-reference) for the other suites.

[Design](DESIGN.md) · [Operation specifications](spec/README.md) · [Numerical policy](spec/numerics.md) · [CPU portability](docs/CPU.md) · [Roadmap](docs/ROADMAP.md)

[Mozilla Public License 2.0](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
