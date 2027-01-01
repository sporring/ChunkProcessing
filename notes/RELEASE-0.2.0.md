# v0.2.0 release record

Version 0.2.0 was published to PyPI, NuGet and GitHub from verified commit
`e3570b9a4da572d00999134f320beba04925045a`. The benchmark savepoint is `084a587`;
its Rust measurements used the numerically identical source revision
`276b549`. The cross-platform table and its provenance are in
`benchmarks/layout/planar`.

On the M1, the candidate passed 563 workspace tests, 12 packaging tests,
and the generated API reference checks. All four Python wheels and four
single-host NuGet packages were built locally and their feed checksums
validated. The installed Python candidate passed 164 tests and 165 subtests,
plus the core installation and TIFF, Zarr and HDF5 round-trip probes. An
installed .NET application passed numerical, FFT and all three storage
round trips. The Python test environment used an existing NumPy installation.
The local feed under `target/release-v020-refreshed` identifies its source as
`local-working-tree` and is not a cross-platform release artifact.

The Rust-conformance and candidate-package workflows passed for that commit.
The candidate workflow verified the assembled feed on macOS ARM64, macOS
x64, Windows x64 and Linux x64. qim3d and StackProcessing reported no issues
with the exact candidate. Local builds are evidence only for their own host.
See `PACKAGING.md` for the package workflow.

After publication, clean Python 3.14 and .NET 10 installations on macOS
ARM64 passed the numerical and TIFF, Zarr and HDF5 round-trip probes. PyPI
installed NumPy 2.6.0. Installed Python files and all four NuGet packages'
runtime assets matched the verified candidate. The GitHub `v0.2.0` tag
points to the tested commit, and its attached archive matches the candidate
digest.

Intel Mac and Windows performance still need measurements on the current
numerical code. The ITK 3D benchmark excludes its legacy erosion control,
whose boundary behavior is not equivalent.
