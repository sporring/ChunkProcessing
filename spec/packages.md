# Candidate package contract

The development line targets ChunkProcessing 0.2.0, including FFT.
Use `0.2.0-dev.1` in Cargo and NuGet and `0.2.0.dev1` for Python modules,
wheel metadata, filenames and extras. The package builder derives the
Python spelling from the Cargo prerelease. Stable versions are identical.
All four components share the version. Keep the .NET assembly identity
independent of the file and package versions. The [numerical compatibility
contract](bindings.md#numerical-compatibility) governs native selection. The
optional TIFF, Zarr and HDF5 components use their own locked workspaces.
A single native build of each component per host supplies Python and .NET.
Building, testing or tagging a candidate never publishes to a registry.

| Native host | Runtime identifier | Wheel platform |
|---|---|---|
| macOS Apple Silicon | osx-arm64 | macosx_11_0_arm64 |
| macOS Intel | osx-x64 | macosx_11_0_x86_64 |
| Windows x64 | win-x64 | win_amd64 |
| Linux x64 | linux-x64 | manylinux_2_35_x86_64 |

Use native runners. Reject mismatched host and target, unexpected exports,
missing assets and incomplete aggregation. Require macOS deployment target
11.0, relocatable install names and verified ad-hoc signatures. Build on
Ubuntu 22.04 for the Linux build. Stage plain linux_x86_64 wheels privately.
Require auditwheel analysis and repair against the glibc 2.35 x86-64 policy
for every component. Check the final filename, WHEEL tag, library bytes
and contents. Reject unreviewed bundled libraries or modified native payloads
because NuGet deploys a single native file per component. Test installation
from the repaired wheels. No musl or older glibc claim.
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
SHA-256 checksums. Bundle the user guides and operation specifications in
the source ZIP. Keep developer notes, benchmark drivers and measurements
in the repository, outside the release archives. Each included Cargo
manifest must resolve its targets without the benchmark checkout.
Exercise installed imports without a shim for the source tree.

For both per-runner artifacts and the assembled feed, write `SHA256SUMS`
in case-sensitive ASCII filename order, independent of host path rules.
Include `REVISION` and every payload, excluding the manifest itself. Each
line contains the lowercase hex digest, two spaces, the exact filename and
LF. Require byte-for-byte agreement when verifying on another platform.

On every target verify the assembled feed before making
the final download available. Cover the core alone, each optional format
and all formats together. Exercise maximum, FFT, invalid overrides,
unchanged guards, F# tests, build and relocated publish output, storage
round trips and independent format interoperability. Do not require consumer
checkouts. Record local validation separately from actual GitHub runs.

## Manual registry promotion

Only a manual dispatch from main can select one registry and a successful
Candidate packages run for that same full commit. Check the originating
repository, workflow, branch, revision, run result, final artifact, manifest
and exact file set. Reject raw Linux wheels, mismatched native assets and
stale versions. The final feed contains sixteen wheels, four NuGet packages,
the source ZIP, REVISION and SHA256SUMS. Never rebuild for publication.

Default to verification only. Require an explicit registry and version
confirmation for a live request. Use a distinct GitHub environment for
each PyPI pending publisher. Stage the core wheels under `pypi/` and
the add-ons under `pypi-tiff/`, `pypi-zarr/` and `pypi-hdf5/`. Each
publish job uploads only its own four verified wheels. Keep the four
NuGet packages together in one `nuget` job. Re-running a job cannot
repeat a publication. Give only selected publishing jobs OIDC access.
Keep the corresponding source publicly available with the release.
No registry credentials are required for validation.

The first PyPI release must work with three pending publisher slots.
Allow scopes `core` (four wheels), `storage` (twelve wheels) and `all`
(sixteen wheels). Check the complete candidate in every case. Derive
the upload jobs from the selected environments and omit every unselected
file. A partial release requires its scope in the typed confirmation.
Keep the existing confirmation for `all`. NuGet accepts only `all`.
