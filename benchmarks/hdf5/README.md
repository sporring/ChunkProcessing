# HDF5 region measurements

Apple M1, macOS 26.7.4 arm64, Rust 1.100.1 release, Python 3.12.16,
NumPy 2.5.5, h5py 3.16.0 with HDF5 2.0.0, rust-hdf5 0.8.7. Compare the
public ChunkProcessing Python module against h5py read_direct and
write_direct. One process per backend, direction and case. A first pass
and three warm passes open new handles. No cache purge or fsync. Medians
include open, all transfers, finalization and close. Exclude fixture
generation, source staging into a reusable buffer, digest calculation
and independent verification. Rust stages new files and publishes with
a hard link. h5py creates its fresh output directly.

## Results

Entries show h5py / Rust. Times are milliseconds per volume. Peak RSS is
the process high-water mark in MiB across all four passes. See [measurements](m1.csv)
for first pass, open/close, all warm samples, throughput, input or output
file size and process baseline after imports. Python import costs and
allocator retention differ across adapters.

| Case | Read ms | Write ms | Read peak | Write peak |
|---|---:|---:|---:|---:|
| Real fly scan, gzip | 38.79 / 23.57 | 198.49 / 184.03 | 60.7 / 40.4 | 58.0 / 46.1 |
| Contiguous | 7.63 / 7.66 | 16.91 / 13.91 | 55.5 / 47.0 | 55.1 / 47.4 |
| Chunked raw | 21.84 / 12.56 | 31.86 / 25.26 | 65.8 / 47.2 | 65.7 / 55.3 |
| Chunked gzip, aligned | 294.07 / 186.30 | 1439.08 / 1286.61 | 68.0 / 51.9 | 66.4 / 63.8 |
| Same gzip, unaligned | 290.96 / 226.09 | 1447.93 / 1281.92 | 66.1 / 53.3 | 65.9 / 75.3 |

The real qim3d example contains 150×256×256 UInt8 samples. The other
cases are fully populated 64 MiB **synthetic** tomography-like inputs.
Use the first 128 fly slices tiled twice along each spatial axis, shifted
eight bits, with seeded noise in the low four bits. Chunk shape 4×128×128,
shuffle and gzip level 4 for compressed data. Transfer eight planes per
call except the unaligned case with seven and a final short region.
The aligned Rust case read at 344 MiB/s and wrote at 50 MiB/s. It wrote
34,082,756 bytes versus 34,052,685 bytes for h5py. For sustained work
favor whole storage chunks. Unaligned writes peaked higher with Rust.
Retain h5py for unsupported cases and check larger representative
acquisitions before changing consumer defaults.

Every read pass hashes the actual destination against the independent
input. h5py reopens and checks the full logical data and metadata of
every written file. No timing is reported for a failed case. The separate
[allocator regression](../../hdf5/tests/allocation.rs) reads and writes
a 16 MiB region. Largest individual Rust requests for contiguous,
chunked raw and gzip reads were 64, 65,536 and 131,072 bytes. Writes
including finish requested at most 608, 131,072 and 131,072 bytes
respectively. This bounds individual requests in that test only.
It does not measure total live storage or metadata growth with depth.

## Reproduce

Follow the [HDF5 source build](../../hdf5/README.md). Install psutil and
tifffile alongside h5py and NumPy, and keep the original
`../qim3d/qim3d/examples/fly_150x256x256.tif` accessible read-only.
Run `python -B benchmarks/hdf5/regions.py` from the repository root.
The benchmark uses temporary local files. The sparse 1 PiB checks are
separate correctness tests and do not simulate reading a petabyte.
