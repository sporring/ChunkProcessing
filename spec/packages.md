# Candidate package contract

The numerical component is ChunkProcessing 0.1.0, including FFT. The
optional TIFF, Zarr and HDF5 components use their own locked workspaces.
A single native build of each component per host supplies Python and .NET.
No upload to a package registry or automatic adoption by consumers.

| Native host | Runtime identifier | Wheel platform |
|---|---|---|
| macOS Apple Silicon | osx-arm64 | macosx_11_0_arm64 |
| macOS Intel | osx-x64 | macosx_11_0_x86_64 |
| Windows x64 | win-x64 | win_amd64 |
| Linux x64 | linux-x64 | linux_x86_64 |

Use native runners. Reject mismatched host and target, unexpected exports,
missing assets and incomplete aggregation. Require macOS deployment target
11.0, relocatable install names and verified ad-hoc signatures. Build on
Ubuntu 22.04 for the local Linux wheel. No manylinux or musl claim.
Use the portable Deflate TIFF build and the pinned geotiff-rust checkout
specified in the TIFF guide.

## Python

Use py3-none platform wheels with Python >=3.12 and NumPy >=2.
Import names are chunkprocessing, chunkprocessing_tiff,
chunkprocessing_zarr and chunkprocessing_hdf5. Each wheel operates
independently. The numerical wheel offers tiff, zarr and hdf5 extras
that select the corresponding exact-version distributions.
Keep the functions, exceptions and ownership rules of the source modules.

Resolve the packaged native file relative to the installed module on first
use. An explicit CHUNKPROCESSING_LIB or CHUNKPROCESSING_{TIFF,ZARR,HDF5}_LIB
takes precedence even if invalid. Keep source-based development working.
Reject unavailable or incompatible assets before writes. Do not search the
working directory, install global bindings or _native modules, or mutate the
environment. Expose [matched numerical backends](python.md#selecting-a-numerical-backend)
in both source and installed forms. Keep the private adapter available
as chunkprocessing._native for existing instrumentation. Verify override
changes after a successful bundled call, including failure before mutation.

## .NET

Use PackageReference to ChunkProcessing, ChunkProcessing.Tiff,
ChunkProcessing.Zarr and ChunkProcessing.Hdf5. One package per component
covers all four RIDs. Only the numerical package ships the managed assembly
and XML under lib/net10.0. Preserve public types and assembly identity.
Each add-on depends on the exact core version and carries just its own
native files under runtimes/<rid>/native plus documentation and notices.
Normal source builds keep packing disabled. Rely on normal runtime
resolution. Missing or incompatible core must leave Native.IsAvailable false.

## Evidence required before final artifact upload

Build wheels independently, verify their checksums and commit identity,
assemble a complete feed and compare corresponding native bytes and notices.
Include MPL-2.0, relevant license texts, a working source ZIP, revision and
SHA-256 checksums. Bundle the API guide and operation specifications in the
source ZIP. Exercise installed imports without a shim for the source tree.
On every target verify the assembled feed before making
the final download available. Cover the core alone, each optional format
and all formats together. Exercise maximum, FFT, invalid overrides,
unchanged guards, F# tests, build and relocated publish output, storage
round trips and independent format interoperability. Do not require consumer
checkouts. Record local validation separately from actual GitHub runs.
