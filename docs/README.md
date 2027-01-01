# Using ChunkProcessing

**Installed from PyPI or NuGet?** The [API guide](API.md) and language
references describe v0.2.0. The [installation instructions](../README.md#installation)
include a [first Python example](../README.md#a-first-example). For older
packages, see the [v0.1.0 API guide](https://github.com/sporring/ChunkProcessing/blob/v0.1.0/docs/API.md).

**Working from source?** The [API guide](API.md) describes v0.2.0. Start
with [building from source](API.md#build-from-source). Use matching versions
of the bindings and native libraries.

## Language references

- [Rust](reference/rust.md) groups operations and argument details by module, including optional FFTs.
- [Python](reference/python.md) covers array operations, plan methods, windows and optional storage.
- [.NET](reference/dotnet.md) groups C# declarations by type and explains the supported overloads.

The language references describe v0.2.0. The operation
specifications linked by the API guide give additional numerical contracts.

## Choosing a call

| I want to… | Read |
|---|---|
| Compare Rust, Python and .NET calls | [The same maximum filter in three languages](API.md#maximum-in-three-languages) |
| Reuse an output buffer or size scratch space | [Memory and coordinate conventions](API.md#memory-and-coordinate-conventions) |
| Process a stack without copying neighboring planes | [Whole volumes and Z windows](API.md#whole-volumes-and-z-windows) |
| Filter or resize an image | [Filters](API.md#filters) and [resampling](API.md#resampling) |
| Work with masks, labels and distances | [Packed binary images](API.md#packed-binary-images) and [morphology](API.md#morphology) |
| Measure features or change intensities | [Measurements and features](API.md#measurements-and-features) and [intensity operations](API.md#intensity-masks-and-components) |
| Transform a volume or a stack of planes | [Fourier transforms](API.md#fourier-transforms) |
| Read or write TIFF, Zarr or HDF5 | [Readers and writers](API.md#readers-and-writers) |

## Optional storage packages

Install just the formats you need. Each Python module can be used
independently. Each NuGet add-on requires the matching numerical package.

| Format | PyPI distribution | Python import | NuGet package |
|---|---|---|---|
| TIFF and BigTIFF | `chunkprocessing-tiff` | `chunkprocessing_tiff` | `ChunkProcessing.Tiff` |
| Local Zarr v3 | `chunkprocessing-zarr` | `chunkprocessing_zarr` | `ChunkProcessing.Zarr` |
| HDF5 | `chunkprocessing-hdf5` | `chunkprocessing_hdf5` | `ChunkProcessing.Hdf5` |

See the [release history](../RELEASES.md) for an overview and the
[change log](../CHANGELOG.md) for detailed changes.
