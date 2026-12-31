# v0.2.0 release preparation

The versioned working tree is a release candidate, not a published release.
PyPI and NuGet still provide v0.1.0. The benchmark savepoint is `084a587`;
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

Before publishing, commit the candidate changes and run the candidate-package
and Rust-conformance workflows on that exact commit. Verify the assembled feed
on macOS ARM64, macOS x64, Windows x64 and Linux x64, including installed
Python and .NET consumer tests and the three storage packages. Local builds
are evidence only for their own host. Run the separate manual publication
workflow only after reviewing the verified artifacts. See `PACKAGING.md`.

Intel Mac and Windows performance still need measurements on the current
numerical code. The ITK 3D benchmark excludes its legacy erosion control,
whose boundary behavior is not equivalent.
