# Local Zarr v3 storage blocks

Implemented in the optional `chunkprocessing-zarr` workspace. Based on StackProcessing's
ZarrPathBench trial (now `d3ff6041`) and qim3d `f7229f2`.
Use the array directory itself (e.g. `scan.zarr/0`). The host creates
metadata and manages groups, axes, OME transforms, region assembly, scheduling,
cancellation between calls and publication. Metadata and directory structure
must remain stable for the handle lifetime. Trusted local stores only.

## Calls

- Rust `ZarrArray::open(path, Access, max_chunk_bytes)`, `shape()`, `chunks()`,
  `dtype()`, `fill()`, `metadata()`, `chunk_bytes()`, `direct()`,
  `read_chunk_into(&[u64], &mut [u8])` and `write_chunk(&[u64], &[u8])`.
- .NET `using var a = new ZarrArray(path, ZarrAccess.ReadOnly)`,
  `a.ReadChunkInto(ReadOnlySpan<ulong>, Span<byte>)` and
  `a.WriteChunk(ReadOnlySpan<ulong>, ReadOnlySpan<byte>)`.
- Python `with chunkprocessing_zarr.ZarrArray(path, access="read") as a`,
  `a.read_chunk_into(indices, dst)`, `a.write_chunk(indices, src)`.
  Require exact chunk shape, native NumPy dtype, aligned C-contiguous data
  and writable destinations. No implicit allocation or conversion of pixels.
- Example for shape (3,5) and chunks (2,4) of uint16. Read index (1,1)
  into 16 bytes. Only sample [0,0] is logical. Writing this block replaces
  the full stored chunk. Fill unused slots with the declared fill when
  constructing new blocks. Existing padding is transported verbatim.

## Contract

Positive regular ranks 1–5, default slash or dot keys, C order with last
axis fastest, no storage transformers. Signed and unsigned 8/16/32/64,
Float32/64 and interleaved Complex64/128. Bytes (explicit endian for
multi-byte samples), optionally followed by Zstd or Blosc-LZ4/Zstd.
Reject other pipelines. Decode to native bytes and preserve bits, including
signed zero and NaN payloads. Missing keys expand the metadata fill across
the entire destination, including padding. Store even all-fill blocks.
No threshold, cast, axis permutation, component repacking or implicit ROI.

Validate rank, grid indices, access and exact active byte length before I/O.
Never multiply out total volume or chunk count. A synchronous transfer borrows
one full physical chunk for the call only. Native raw I/O goes directly to/from
the active buffer. Compressed reads use a bounded encoded buffer and decode directly
into the caller block. Swapped samples reverse scalar components in place.
Writers can hold encoded bytes and a byte-order conversion block. Budget
codec state separately. The concurrency target is one. Opening the first
array can initialize idle Rayon threads through zarrs defaults. No per-key
cache. The configurable decoded limit defaults to 64 MiB per chunk. Metadata
is limited to 1 MiB and the encoded file to twice the decoded chunk plus
1 MiB. Codec state and process RSS can exceed these admission limits.
Use one handle per worker and one writer per key. Do not race dispose.

Read-only by default. Explicit `Close` / `"close"` uses OS buffered writes
and closes each file without a durability barrier. `SyncAll` / `"sync"`
also calls file sync_all before replacement. Both publish each complete key
by same-directory rename. Neither syncs the directory or commits the dataset.
Discard a read destination on I/O failure. Earlier writes remain visible,
temporary files are cleaned up best effort. No automatic fallback.

## Acceptance

Check independent Python-generated arrays and Python verification of .NET
and Python writes. Include fill 7, edge padding, large sparse addresses, both
durability policies, byte order, malformed keys/lengths and metadata,
guard bytes, repeated use, allocation checks and closed handles. Compare
warm read, write, copy and threshold in the StackProcessing harness with
identical geometry, verification and explicit durability. Keep Zarr.NET
available pending host validation. V2, sharding, remote stores, arbitrary
regions, concurrent mutations and encoded passthrough are deferred.
