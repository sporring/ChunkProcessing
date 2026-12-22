# One-file TIFF and BigTIFF

Opt-in, separate from the computational ABI. The format layer processes
physical top-level IFDs in file order. No dataset discovery, sorting,
worker pool, memory budget selection, mapping, series interpretation,
orientation correction, rescaling or conversion. A page is an independent
call. A singleton list, volume, arbitrary selection or final partial group
uses the same loop over active page slices. Stop between calls to cancel.
Only one operation per handle at once. Separate handles may run concurrently.

## Contract

The [C header](../../tiff/include/tiff.h) specifies the exact private ABI,
also used for the Rust field names. Layout is width, height, bits per
sample, TIFF sample format (1 unsigned, 2 signed, 3 IEEE) and samples
per pixel. All buffers are tightly packed native endian, X fastest with
interleaved samples. Require identical layouts, exact active byte length
and a checked product within addressable memory. Preserve every bit
including NaN payloads, signed zero and integers beyond Float64 precision.
Scalar 8/16/32/64-bit integers and 32/64-bit floats, RGB8 and explicit
pairs of floats are in scope. A pair is storage only, with no assertion
about its physical meaning. No implicit boolean or complex conversion.

Read Classic or Big, either byte order, chunky, top-left, grayscale
BlackIsZero, RGB or unspecified float pair, no compression, Deflate
(including legacy code), LZW or PackBits. No sub-byte, palette, JPEG,
alpha, separate planar or subsampled data. Inspect before reading.
Provide physical page count, TIFF tags and effective layout, explicit
presence information, optional resolution rationals, description,
ImageJ spacing where present and embedded scale where available.
Surface SubIFDs and reduced images without following them. Mixed pages
are accessible individually. Python bulk reads require homogeneous
ordinary pages. Do not infer a Z axis from series metadata.

Rust `chunkprocessing_tiff` functions return `Result<T, Error>`.

- `Reader::open(path: &Path, limits: Limits) -> Result<Reader>`,
  `page_count(&self) -> usize`, `page_info(&self, index: usize) -> Result<PageInfo>`,
  `description(&self, index: usize) -> Result<Option<&str>>`,
  `read_page_into(&self, index: usize, layout: Layout, dst: &mut [u8]) -> Result<()>`.
  Drop closes. Use `Limits::default()` or set `page_bytes`, `block_bytes`
  and `allow_tiles`. Input must be stable for the handle lifetime.
- `Writer::create(path: &Path, options: Options) -> Result<Writer>`,
  `Writer::create_direct(path: &Path, options: Options) -> Result<Writer>`,
  `write_page(&mut self, layout: Layout, src: &[u8], description: &str) -> Result<()>`,
  `finish(self) -> Result<Finished>`, `abort(self) -> Result<()>`.
  Options set variant (0 auto, 1 Classic, 2 Big), byte order (0 native,
  1 little, 2 big), compression (1 none, 8 Deflate, 5 LZW), rows per strip
  (zero targets 256 KiB with at least one row), optional resolution.
  Each page includes all its rows. No tiles, predictor or PackBits writes.
  Description is ASCII without NUL. Empty omits the tag.
  Optional Rust and Python `deflate_level` or .NET `DeflateLevel`
  accepts 1 through 9 with Deflate only. Zero selects the existing
  codec default (currently level 6). No automatic tuning by data or CPU.
  Validate before creation, preserve exact samples and check achieved
  file size separately from timing.

`reader.read_page_into(0, reader.page_info(0)?.layout, &mut bytes)?;`
then `writer.write_page(layout, &bytes, "")?; let file = writer.finish()?;`

## File publication

The default `create` stages in the same directory. Finish IFDs, flush,
install with no-replace hard link, then unlink staging. Requires a
filesystem supporting hard links. No durability sync guarantee. Existing
targets survive races. A failed page poisons the writer. Finish requires
a successful page. Drop or close without finish discards staging, with
best-effort cleanup on drop. Explicit abort reports cleanup failures.
If unlink fails after installation the complete target can exist despite
a reported error. A process crash may leave staging files.

### Direct-exclusive creation

For a host-owned private directory, use `Writer::create_direct`,
`TiffWriter.CreateDirect(string path, TiffOptions options = default)` in
.NET or `TiffWriter(path, direct=True)` in Python. The private C entry
`cp_tiff_v1_create_direct(path, options, out)` takes exactly the same
arguments and status codes as `cp_tiff_v1_create`. Keep the options
layout and existing constructors unchanged. Python accepts a bool only.

- Validate options before opening. Use one exclusive create at the requested
  name. Never truncate, replace, hard-link or unlink this path. If creation
  succeeds the file is visible immediately and may be incomplete.
- The two modes share page validation, encoding, scratch bounds and
  `finish` results. Require one or more successful pages, finalize IFDs
  and header, flush and close. No extra pixel copy, forced sync or rename.
- The host owns the directory and all cleanup from the start, including
  partial files after initialization failure, abort, disposal or a failed
  finish. Drop the entire private series on any error. Never remove an
  existing target on a failed exclusive create. Never retry a failed page
  or publish an incomplete series. Do not write directly in a shared series.

### Host publication

The [F# reference](../../reference/stackprocessing/TiffSeries.fs) exposes
`TiffSeries.publish destination cancellationToken writeAll`. In a trusted
parent create a unique sibling directory exclusively, with private access.
Pass its absolute path to the synchronous callback. The callback owns
scheduling and must join all workers, finish all writers and validate
completeness before returning. Reject an empty series. Check cancellation
before work and again immediately before publication. Publish by a single
same-filesystem no-replace directory rename. Rejection, a competing
destination, failure or cancellation before publication leaves the final
name untouched. Remove only the owned temporary directory after writers
stop. Surface cleanup failures. Successful rename commits the series even
if later cancellation arrives. No overwrite or directory merge, crash
recovery or power-loss durability guarantee. Fail closed if unavailable.

Test visible direct names, duplicate creators, bad options, abort, poisoned
handles, byte parity, borrowed views, independent parallel writes, hidden
partial series, concurrent destination creation (including an empty
directory), cancellation and cleanup. Time successful 64-file series
including directory creation, all finishes and the final rename.

## Bindings

Python `chunkprocessing_tiff`

- `TiffReader(path, *, page_bytes=1<<30, block_bytes=64<<20, allow_tiles=False)`
  exposes `page_count`, `page_info(index)` and `read_page_into(index, out)`.
  `read_tiff(path, out=None, *, volume=None, **limits)` reads a scalar YX or
  ZYX. One physical page defaults to YX unless explicitly marked as a
  singleton volume by this writer. `volume=True` preserves a singleton Z.
  `read_stack(paths, out=None, **limits)` takes ordered single-page files.
- `TiffWriter(path, *, variant="auto", byteorder="native", compression=False,
  rows_per_strip=0, resolution=None, deflate_level=0, direct=False)`, `write_page(array, *, description="")`,
  `finish()` and `abort()`. `write_tiff(path, array, **options)` treats rank 3
  as scalar ZYX, including widths 3 and 4. Explicit `write_page` accepts
  YX or YXC. `write_stack(paths, array, *, sliced_dim=0, **options)` validates
  all slice layouts before creating files. Only C-contiguous planes, no
  repacking. True means Deflate. Context success finishes, exceptions
  abort. `close()` is idempotent. Only staged mode removes unfinished files.
- `a = read_tiff("a.tif"); write_tiff("b.tif", a, compression=True)`.
  Exact native aligned ndarray or memmap, read-only input allowed, output
  writable and returned by identity. No mapping of a TIFF as a virtual
  stack. Unsupported requests fail before writing where detectable.
  Explicit path lists do not provide a multi-file transaction.

.NET `ChunkProcessing`

- `new TiffReader(string path, ulong pageBytes = 1UL << 30,
  ulong blockBytes = 64UL << 20, bool allowTiles = false)`,
  `ulong PageCount`, `TiffPageInfo PageInfo(ulong index)`,
  `string? Description(ulong index)`,
  `void ReadPageInto(ulong index, TiffLayout layout, Span<byte> active)`.
- `new TiffWriter(string path, TiffOptions options = default)`,
  `void WritePage(TiffLayout layout, ReadOnlySpan<byte> active, string description = "")`,
  `TiffFinished Finish()` and `void Abort()`. Dispose closes the file. Only staged mode removes unfinished
  files. `reader.ReadPageInto(z, layout, pool.AsSpan(offset, pageBytes));`
  Never pass rented capacity. Handles own native state, pin only during calls.

## Memory and errors

Open indexes IFDs without decoding. Both block caches zero, no parallel
features or mmap. Use the fork's `read_image_bytes_into`. Native scalar
uncompressed ordinary strips are direct candidates. GDAL wrappers can
force decoding. Other strips hold encoded and decoded block storage and
codec state. Tiled reads require explicit permission for another page
plus tile scratch. Limit logical output and individual encoded and decoded
blocks independently before access. Limits are not a total heap bound.
Writing uses a fixed 4 KiB file buffer for small writes. Large native raw strips bypass it.
Use validated native bytes directly or swap one strip, then
the fork's encoder for compression. No image-sized conversion or volume
staging. File index and writer block records grow with IFD and block count.
Only synchronous borrowed spans. No native client pointer retained.
Private ABI callers guarantee live disjoint ranges, handles, and exclusivity.
UTF-8 paths, no embedded NUL. Failures distinguish invalid input, unsupported
format, limits, I/O, existing file, codec/data, state and trapped panic.
Discard destinations on any late failure. No retry through another codec.

## Acceptance

Require bit equality across languages and independent readers on asymmetric
pages, singleton axes, sparse large offsets, both endians, partial strips,
special floats, mixed files, guarded pooled subspans, ordered file lists,
invalid metadata, lengths, layouts, abort, cancellation and finish failure.
Use independent tifffile and libtiff only in checks. Report warm and first
release timings, live pixel cost separately from metadata and allocation
measurements. Never infer virtual-stack or series compatibility from pixel
tests.

## Deflate backends

The optional Cargo feature `libdeflate` enables both geotiff-rust codecs
together. Keep the public signatures, default level 6, levels 1–9, caller
buffers, strip budgets, layout and error handling identical. Reuse a
page-local encoder and encoded capacity across independent strips. No
worker threads or retained pixel pointers. Require equal decoded bits,
including partial last strips. Compressed byte counts may differ.
Use the fork's eligible direct reader with its cache disabled. Other
profiles keep their existing bounded decoder. Count native codec memory
separately from Rust allocator statistics.

### Comparison

Compare the fork's byte encoder
and bounded decoder with reusable flate2 zlib state on the same buffers.
For reads use identical libdeflate streams at level 6. Require exact
output length and contents, complete streams, no trailing data and
rejection of a short destination, truncation and checksum errors in
the prototype. Verify all compressed results by independent decoding.
Compare levels 1, 2, 3 and 6, 64 and 256 KiB blocks, synthetic and scientific
data. Count encoded bytes as well as time. Do not select a new codec,
compression level or strip size from the ramp alone.
