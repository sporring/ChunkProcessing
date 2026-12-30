# ChunkProcessing 0.1.0 preview

This preview describes the original v0.1.0 candidate. For the published
packages see [installation](../README.md#installation). For v0.2.0
development see the [API guide](../docs/API.md).

ChunkProcessing is an open-source Rust library for scientific image processing
with Python and .NET bindings. It grew out of two ways of working with
tomography data. In qim3d, a scientist might have a complete volume in a
NumPy array. In StackProcessing, the same computation might need to run on
a stack of slices much larger than RAM.

Consider a 3 × 3 × 3 maximum filter on a 1024³ UInt16 volume. The input
occupies 2 GiB. To compute one interior output plane, the filter needs
three input planes and one destination plane. Together these hold **8 MiB
of pixels**. Rust and .NET callers can lend the filter three independently
allocated planes, then reuse the oldest one as the window advances. The
filter reads across the plane boundaries without assembling a padded image.
The host controls how many windows are active at once.

The same filter is available as a single call on a resident NumPy volume.
In both cases the caller supplies the destination. The library runs
synchronously and leaves scheduling to the application.

## Try the preview

Use the [candidate package guide](PACKAGING.md) to obtain or build a feed
for your platform. The examples below use a POSIX shell with `feed` set
to the absolute path of the extracted package directory. They require no
Rust toolchain when using prebuilt packages.

### Python

In a fresh Python 3.12 environment with NumPy 2 installed, run

```sh
python -m pip install --no-index --find-links "$feed" chunkprocessing==0.1.0
```

Place one bright voxel in the middle plane. The result should contain a
3 × 3 square in each of the three planes.

```python
import chunkprocessing as cp
import numpy as np

volume = np.zeros((3, 5, 7), dtype=np.uint16)  # Z, Y, X
volume[1, 2, 3] = 100
result = np.empty_like(volume)
cp.maximum_into(volume, result)
assert np.count_nonzero(result, axis=(1, 2)).tolist() == [9, 9, 9]  # True
```

### .NET

With the .NET 10 SDK, create a console application and add the package.

```sh
dotnet new console -n MaximumDemo --framework net10.0 --no-restore
cd MaximumDemo
dotnet add package ChunkProcessing --version 0.1.0 --source "$feed"
```

Replace `Program.cs` with the following code and run `dotnet run --no-restore`.

```csharp
using ChunkProcessing;

var volume = new ushort[3 * 5 * 7];
volume[(1 * 5 + 2) * 7 + 3] = 100;
var result = new ushort[volume.Length];
Native.MaximumInto(new Shape3(3, 5, 7), volume, result);
for (int z = 0; z < 3; z++)
    Console.WriteLine(result.AsSpan(z * 35, 35).Count((ushort)100));
```

The program prints 9 three times. See the [API guide](../docs/API.md) for F#,
Rust, borrowed planes and reusable workspaces.

## Scope and limits

The preview includes median filtering, convolution, Gaussian derivatives,
morphology, resampling, connected components, distance transforms, tensor
analysis and Fourier transforms. TIFF and BigTIFF, local Zarr v3 and HDF5
are separate optional packages.

Memory requirements depend on the operation. The 8 MiB example counts
pixel buffers only. Connected components can require global state, and
spline prefiltering can require a full coefficient field. Python generally
expects contiguous resident arrays. Selected sampling operations also
accept positive-stride source views.

We welcome reports of numerical differences, unexpected allocations and
performance on different processors. Please include the package revision,
CPU, operating system, image shape, dtype and a small reproducer.

[Release scope](RELEASE.md) · [Verification record](PACKAGING.md#verification-record) · [Benchmarks](../benchmarks/README.md) · [MPL-2.0](../LICENSE)
