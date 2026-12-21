# TIFF handover for StackProcessing

## Selecting the new Deflate backend

Build the optional TIFF asset against geotiff-rust
`39e1615f2f94d68b27ccc6f69615943907a38ee5`. The [build instructions](../tiff/README.md#selecting-a-deflate-build)
cover all combinations. Replace only the matching native TIFF asset. Keep
the current .NET calls, pinned spans, strip settings and level semantics.
No extra capability probe or per-page flag is needed.

* Keep portable as the distribution default. For Deflate-heavy reads
  try `--features tiff-reader/libdeflate`. The fork directly decodes
  eligible native-order, chunky, predictor-free strips into the active
  rows with the cache disabled. Other layouts keep their existing paths.
* For both directions use `--features libdeflate`. At level 6 the M1 fly
  stack read 1.76× and wrote 1.48× faster. Ramp writes and noise reads
  regressed. Include a level-1 trial for throughput-sensitive writers.
* Budget per simultaneous page. Measured C state was 19,728 bytes for
  reads and 202,759 / 668,295 / 864,903 bytes for write levels 1 / 2–4 /
  5–9. Add the encoded buffer, any strip swap, IFD tables and pooled
  pages. Level zero in the wrapper means default level 6. The 64 KiB
  strip example needed about 910 KiB of writer scratch and metadata at
  level 6, compared with 444 KiB portable. Check
  [measurements and limitations](../benchmarks/tiff/DEFLATE.md) before
  increasing parallelism. Discard partial output on decode failure.

## Original page integration

**Reading.** Ready for opt-in integration of supported physical pages.
Use one reader per open file and independent handles for concurrent work.
Read native-order, uncompressed scalar strips first. Test production
pipeline performance before changing defaults. The real 4 GiB Float32
stack was I/O sensitive. The standalone .NET test held warmed managed
pixel loops to zero allocation. See [measurements](../benchmarks/TIFF.md).

**Writing.** Ready for controlled new-file trials on local filesystems
with hard links. Start with uncompressed native-order strips. Verify
staging, naming, permissions and cancellation on each deployment filesystem.
Retain existing handling for overwrite, unsupported metadata, predictors,
tile encoding, packed bits and any filesystem without exclusive hard links.
Evaluate Deflate separately. It costs significant time and codec heap.
For a portable level-2 trial use
`TiffOptions(0u, 0u, 8u, 64u, TiffResolution(), 2u)`.
No default changes or automatic retry after starting I/O.

## Build and call

From ChunkProcessing with the [local fork](../tiff/README.md), on macOS run

```sh
cargo build --manifest-path tiff/Cargo.toml --release --locked
dotnet build bindings/dotnet/ChunkProcessing.csproj -c Release --artifacts-path build/tiff-net
cp tiff/target/release/libchunkprocessing_tiff.dylib build/tiff-net/bin/ChunkProcessing/release/
```

Reference `ChunkProcessing.dll` and place the matched TIFF native library
in the application output directory. Numerical operations use the existing
separate `chunkprocessing_ffi` library. Target .NET 10. Run the
[F# acceptance script](../tiff/tests/interop.fsx) through the
[exchange harness](../tiff/README.md#smoke-test-and-independent-verification).

```fsharp
open System
open ChunkProcessing

let readGroup (reader: TiffReader) (layout: TiffLayout) (first: uint64)
              (pool: byte[]) (offset: int) (byteLength: int) (count: int) =
    let info = reader.PageInfo(first)
    if info.Status <> 0u || info.Layout <> layout || info.Bytes > uint64 Int32.MaxValue then
        invalidArg "layout" "Unsupported TIFF page"
    let pageBytes = int info.Bytes
    let active = pool.AsSpan(offset, byteLength)
    if count < 0 || count > active.Length / pageBytes || uint64 count > reader.PageCount - first then
        invalidArg "count" "Invalid page range"
    for j in 0 .. count - 1 do
        reader.ReadPageInto(first + uint64 j, layout, active.Slice(j * pageBytes, pageBytes))

let writeOne path (layout: TiffLayout) (pool: byte[]) offset byteLength =
    use writer = new TiffWriter(path, TiffOptions(0u, 0u, 1u, 64u))
    writer.WritePage(layout, ReadOnlySpan<byte>(pool, offset, byteLength))
    writer.Finish()
```

For example, `TiffLayout(512u,512u,16u,1u,1u)` describes a 524,288-byte
UInt16 plane. `readGroup reader layout 20UL rented 16 1572864 3` writes
three pages starting 16 bytes into the allocation. Pass the active byte
length of the group, never the capacity. For the final partial group
reduce both count and active length. For independent planes call
`ReadPageInto` on each plane span. For a multipage output keep one writer
through the loop and call `Finish` once. Dispose before finish discards it.
`Abort` also reports cleanup errors. Hold each chunk through its synchronous
call and balance retention on both exceptions and cancellation. The host
still owns pool accounting, page ordering, source depth, indices and cleanup.

## Eligibility

Inspect `PageInfo(index)` before scheduling, including layout, flags, status,
file byte order, compression, orientation, predictor, photometric and
block sizes. Zero status permits a decode attempt. A nonzero status or
NotSupportedException during inspection permits a policy decision before
reading. I/O errors invalidate the current output. Check tags needed for
client semantics even if the raw bytes are supported. Complex storage
requires two interleaved IEEE components in real, imaginary order, each
32 or 64 bits. RGB8 uses three byte samples. Neither implies planar
storage. Preserve scalar UInt8 masks explicitly. No packed Boolean mapping.

The default page cap is 1 GiB and block cap is 64 MiB. Increase only
against the job budget. `allowTiles=true` accepts an extra decoded page.
Keep the full active span below the .NET span limit. Reader IFDs and
writer block tables grow with depth. [Contract and memory](../spec/operations/tiff.md)
give the distinction between caller pixels, codec scratch and metadata.
