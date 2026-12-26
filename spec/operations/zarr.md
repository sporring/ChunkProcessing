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
Block calls never multiply out total volume or chunk count. A synchronous transfer borrows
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

## Whole resident array (qim3d)

Rust `ZarrArray::read_into(&mut [u8])` and `write(&[u8], skip_fill: bool)`
take exactly the logical shape's byte count in native C order. Python
`a.read_into(dst)` returns dst and `a.write(src, *, skip_fill=False)` returns
None. For example, `dst = a.read_into(np.empty(a.shape, dtype=a.dtype))`.
Use the same dtype, alignment, NumPy-owned backing span and access checks
as for blocks. Sources may be read-only. Keep buffers alive and exclusively
available until the synchronous call returns. Check the addressable byte
product before volume I/O. Opening huge sparse arrays and block calls
remain independent of this limit.

Visit keys in metadata order, last index fastest. Borrow each full packed
block directly. Reuse one decoded chunk for all other blocks, copying only
active contiguous runs. Crop edge reads and pad edge writes with native
fill bits. Additional traversal scratch is zero for a grid of full packed
blocks, otherwise at most `chunk_bytes`, plus fixed rank-5 counters. The
block codec and endian costs above still apply. A nominal chunk can exceed
the logical array, so hosts may reject that layout before allocating.
No key list, second volume, background job or retained data pointer.

For a compressed volume read, reuse one private encoded buffer across
both direct and copied blocks. Reject empty files and lengths above
`2 * chunk_bytes + 1 MiB` before allocation. Request space fallibly
only at a new largest frame, releasing the previous allocation before
growth. Keep the initialized high-water length until return, including
across missing keys. Read exactly the current file length and expose only
that prefix to the decoder. A short read or codec error fails the transfer.
Raw and entirely absent grids need no encoded storage. No buffer survives
success or failure, or is shared with another volume or block call.

By default replace every key. With `skip_fill=True`, leave absent keys
absent when every sample matches the metadata fill **bitwise**. Replace
existing keys even when writing fill over stale data. Exclusive writer
ownership applies throughout. Keep per-key staging, durability and partial
failure semantics. The host still creates metadata and publishes the store.
This is an additional Python and Rust entry point. StackProcessing continues
to schedule individual blocks.

Verify independent Python reads and writes across ranks, codecs, partial
edges, padding, missing keys, signed zeros, NaN payloads, byte order, guard
bytes, invalid buffers, failure cleanup and allocation bounds. Compare raw,
Zstd and Blosc with the qim3d block loop and Python Zarr on matched layouts
and real data. Measure concurrency separately before recommending dispatch.
