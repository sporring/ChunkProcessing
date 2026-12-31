# Request for geotiff-rust — read and write packed one-bit TIFF and BigTIFF strips

Please add a synchronous packed bilevel path to `tiff-reader` and
`tiff-writer`. We need to read directly into caller-owned packed rows and
write from borrowed packed rows while preserving the original image width
in pixels. Existing byte and typed sample APIs should keep their behavior.

## Use case and current behavior

ChunkProcessing serves both a streaming .NET application (StackProcessing)
and a resident NumPy application (qim3d). Thresholding, morphology, Boolean
logic and counting can operate on one bit per pixel throughout a pipeline.
Expanding the mask to one byte per pixel at the storage boundary can
dominate the worker's memory budget.

We inspected [sporring/geotiff-rust at 39e1615](https://github.com/sporring/geotiff-rust/tree/39e1615f2f94d68b27ccc6f69615943907a38ee5).
The reader recognizes sub-byte samples. The existing
`TiffFile::read_image_bytes_into` path uses byte-addressable samples and
the writer's `ImageBuilder` admits 8, 16, 32 or 64 bits per sample.
ChunkProcessing currently rejects one-bit pages. Storing the packed words
as UInt64 samples preserves the bits but gives other readers the wrong
image dimensions and sample type.

## Proposed first implementation

* Support stripped classic TIFF and BigTIFF, single unsigned sample,
  `BitsPerSample=1`, top-left orientation, BlackIsZero, default
  `FillOrder=1` and no predictor. Support uncompressed, Deflate and LZW
  strips. Preserve independent strip streams, multiple pages and existing
  byte-order, offset and size checks. See [TIFF 6.0, sections 3 and 8](https://pdfa.org/wp-content/uploads/2020/07/TIFF6.pdf).
* Offer an explicit packed read into a mutable slice and a packed strip
  write from an immutable slice. For example, a reader could expose
  `read_packed_strip_into(ifd_index, strip_index, dst)` and the writer
  `write_packed_strip(&image, strip_index, src)`. Names are illustrative.
  An optional page helper can iterate strips. Expose enough layout
  information to calculate the exact active length of the last strip.
* A portable minimum interface accepts TIFF-order packed byte rows.
  ChunkProcessing can adapt native words at the boundary. A direct
  native-word overload would also be useful if it can combine conversion
  with decoding or encoding. No dependency on ChunkProcessing is needed.
* Preserve stored sample values. Initially reject unsupported photometric
  interpretations and fill orders explicitly. If WhiteIsZero or FillOrder 2
  is added, expose the interpretation and normalize bit order separately.
  TIFF PackBits compression is independent of one-bit sample storage.
  Tiles, fax compression and predictors can follow separately.

## Layout and independent fixture

For width `W`, a TIFF row occupies `ceil(W/8)` bytes. With FillOrder 1,
pixel X uses bit `7 - (X % 8)` of byte `X / 8` regardless of file byte
order. Start every row on a byte boundary. Ignore unused bits on file
input, clear them on output and never let them become pixels in the next row.

Our native rows use `ceil(W/64)` native-endian UInt64 words, with pixel X
in bit `X % 64` of word `X / 64`. High padding bits are zero. For a
2 × 65 mask with only column zero set in each row, the four native words
are `[1, 0, 1, 0]`. One uncompressed two-row TIFF strip must contain exactly
18 bytes. Bytes 0 and 9 are `0x80` and all others are zero. File metadata
must report width 65 and height 2.

## Memory and failure contract

* Borrow each strip only during the call. Accept independently allocated
  strips, including the short final strip. No internal worker pool.
* Bound live pixel workspace by one packed strip plus the encoded buffer
  and codec state. Avoid a page-sized temporary or a byte per pixel.
  Reuse buffers where possible. Document codec workspace separately.
* Use checked arithmetic and enforce active lengths and decode limits
  before mutation. Reject invalid indices, layouts and size mismatches
  without writing. Document partial output on later I/O or codec errors.
  Never mutate the source or touch storage beyond the active destination.

## Acceptance and measurements

1. Read files created independently with tifffile or libtiff. Verify files
   written by the new API with an independent reader. Check tags, logical
   shape and every pixel for both TIFF variants and each compression mode.
2. Cover widths 1, 7, 8, 9, 63, 64, 65 and 129, both byte orders, alternating
   rows, all-zero/all-one masks, boundary impulses, odd strip heights,
   multi-page files, nonzero file padding and partial last strips.
3. Check guarded destinations, short and oversized spans, malformed strip
   lengths, truncated streams, decoded-size limits and failure cleanup.
4. Compare the packed path with explicit byte expansion and repacking.
   Report read and write throughput, stored bytes, allocation counts,
   peak workspace and process RSS. Hold width, strip height, codec settings
   and worker count fixed while increasing page count. Separate first-call
   and warm timings. Verify the complete output before comparing speed.

ChunkProcessing will provide its Rust, Python and .NET adapters. The host
will continue to own pooling, scheduling, file staging and publication.
