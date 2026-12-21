# HDF5 dataset regions

Optional `chunkprocessing-hdf5` workspace. Target the attached
[interoperability study](../../notes/hdf5-interop-probe.zip) with
`rust-hdf5` 0.8.7. Applications such as StackProcessing (`c2251225`)
and qim3d (`9e7db5b`) select the file, dataset, axis interpretation,
region order and lifetime. Keep NeXus interpretation and fallback in
the host. No mandatory libhdf5, h5py, storage or scheduling dependency
in the numerical library.

## Region contract

* One local file and one named dataset per handle. Accept slash-separated
  hard links, optionally with a leading slash. Reject empty, dot and parent
  components, soft/external links, external storage and virtual datasets.
  Trusted files only. No concurrent mutation, resizing, SWMR or MPI.
* Positive dimensions in on-disk order, ranks 1–5, last index fastest.
  Region origin and count are independent u64 vectors of exactly that rank.
  All counts positive. Check bounds by subtraction, byte products by checked
  multiplication, exact active length, type, alignment and writability before I/O.
  No halo or storage padding in a logical region. The caller passes only the
  active span of a pooled allocation. A full volume is a region at zero.
* Signed and unsigned integers of 8/16/32/64 bits and IEEE Float32/64.
  Standard full-width little or big endian on disk, native in memory.
  Preserve bit patterns including signed zero and NaN payloads. No type
  conversion or implicit contiguous copy. Unallocated cells read as declared
  fill. Each call is synchronous, with no retained host pointers or worker pool.
* Read contiguous and chunked datasets, including fixed snapshots of
  extendible datasets. Admit raw, Deflate, shuffle, Fletcher32, bitshuffle
  with LZ4, Zstandard and Blosc-LZ4 profiles. Unsupported filters or layouts
  must fail explicitly. Verify checksums where present. Read failures may
  partially change the active destination. Discard that region on error.
* Create a **new** file containing a fixed-size dataset and any parent
  groups. Empty chunk shape means contiguous. Nonempty chunks must fit
  the shape. Deflate levels 1–9 and optional byte shuffle require chunking.
  Level zero selects no Deflate. Unwritten values are zero. Later calls
  may overwrite any region, preserving all other pixels. Keep files staged
  until successful finish. Never replace an existing target. Disposing an
  unfinished writer aborts. After a codec or I/O write failure discard it.
  Ordinary close by default, optional file sync at finish. Neither syncs the
  parent directory. Require same-filesystem hard links to publish a new file.
* Default decoded chunk limit 64 MiB, configurable at open/create. It
  excludes caller buffers, codec scratch, chunk caches and file metadata.
  Do not allocate a volume or enumerate the whole grid in the adapter.
  Document observed allocation and throughput separately from guarantees.

## Interfaces

Rust `Reader::open(path, dataset, max_chunk_bytes)`, `reader.info()`,
`reader.read_into(origin, count, &mut [T])`. Rust
`Writer::create::<T>(path, dataset, shape, chunks, options)`,
`writer.write(origin, count, &[T])` and consuming `writer.finish()`.
For a 3×5 image read the bottom right 2×2 with
`reader.read_into(&[1,3], &[2,2], &mut pixels)`.

.NET `Hdf5Reader(path, dataset, maxChunkBytes)` exposes shape, chunks
and scalar type. Use `ReadInto<T>(ReadOnlySpan<ulong> origin,
ReadOnlySpan<ulong> count, Span<T> dst)`, `Hdf5Writer.Create<T>(path,
dataset, shape, chunks, options)`, `Write<T>(origin, count, ReadOnlySpan<T> src)`
and explicit `Finish()`. Both handles implement IDisposable.

Python `Hdf5Reader(path, dataset, *, max_chunk_bytes=...)`,
`read_into(origin, dst)`, `Hdf5Writer(path, dataset, shape, dtype, *,
chunks=None, deflate=0, shuffle=False, sync=False, max_chunk_bytes=...)`,
`write(origin, src)`. Count comes from the exact native, aligned,
C-contiguous NumPy array. A successful writer context finishes, an
exception aborts. Both bindings share the private v1 C ABI.

## Acceptance

Require independent h5py byte comparisons for the 64 supplied combinations,
across-chunk edge selections, nested paths, singleton axes, disjoint writes,
partial overwrites, fills, wrong active lengths/types, invalid bounds,
corruption, failed publication, guards and lifetime. Probe the last 260
samples across allocated and missing chunks in both formats of the sparse
1 PiB study. Compare against h5py read_direct/write_direct using populated
volumes and reusable buffers. Include open, first and repeated passes, peak
RSS and full-result checks. Report hardware and limitations.
