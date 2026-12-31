# Release history

## 0.2.0 — in preparation

- Adds direct 2D image processing alongside 3D volumes and borrowed windows.
- Expands geometry, numerical filters, packed binary operations, FFTs and
  Python and .NET coverage, with caller-owned destinations and workspace.
- Updates CPU-specific implementations while retaining portable fallbacks.
- Provides separate numerical, TIFF, Zarr and HDF5 Python and NuGet packages.

The 0.2.0 packages are candidates and have not yet been published. See the
[change log](CHANGELOG.md) for detailed API and numerical changes.

## 0.1.0 — published

The initial release provided the Rust scientific image-processing core,
Python and .NET bindings, FFTs, borrowed windows and optional TIFF, Zarr and
HDF5 packages for macOS, Linux and Windows.
