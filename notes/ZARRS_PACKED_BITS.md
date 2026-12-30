# Request for zarrs — borrowed packed Boolean chunks and Python interoperability

Can zarrs expose a synchronous way to read a Boolean chunk into caller-owned
packed storage and write one from a borrowed packed slice? We would also
like guidance on interoperating with Python Zarr's `numcodecs.packbits`.
If existing codec or storage interfaces already support this combination,
a worked example and its memory bounds would be valuable.

## Use case and current behavior

ChunkProcessing runs thresholding, morphology, Boolean logic and counting
on packed masks for StackProcessing (.NET) and qim3d (Python). The host
supplies buffers and controls concurrency. We want a Zarr array whose
logical dtype is `bool` and whose dimensions count pixels. A UInt64
array of backing words loses the logical width for other readers.

We inspected [zarrs 0.23.15](https://github.com/zarrs/zarrs/tree/6aa24c4e87ed7ab8135fed64181aad8e7b9ea5ca/zarrs).
It already includes a [packbits array-to-bytes codec](https://github.com/zarrs/zarrs/blob/6aa24c4e87ed7ab8135fed64181aad8e7b9ea5ca/zarrs/src/array/codec/array_to_bytes/packbits.rs)
with Boolean tests. ChunkProcessing's own adapter currently rejects
`bool` and requires the `bytes` codec first. We will address those
adapter restrictions separately.

## Two independent requests

1. **Packed application buffers.** Please support or document a packed
   source and destination for a complete Zarr v3 Boolean chunk. Start
   with C order, regular chunks and the standard [bytes codec](https://zarr-specs.readthedocs.io/en/latest/v3/codecs/bytes/index.html).
   That representation stores one byte per Boolean. Pack or unpack at
   the I/O boundary in bounded runs where possible. Keep the existing
   Boolean APIs and metadata unchanged.
2. **Packed storage.** For a genuinely bit-packed payload, expose a route
   that avoids unpacking the entire chunk to bytes and immediately packing
   it again. Please evaluate interoperability with Python's
   `numcodecs.packbits` filter followed by `bytes`. Document whether a
   separate codec, extension or upstream Python registration is appropriate.
   Preserve existing zarrs `packbits` semantics and distinguish incompatible
   pipelines explicitly. Test raw payloads first, then Zstd and Blosc.

## Proposed interface and ownership

Illustrative calls are `read_packed_chunk_into(indices, dst)` and
`write_packed_chunk(indices, src)`. A generic byte-slice interface with
documented bit order, row stride and padding would also work. ChunkProcessing
can adapt its own word layout. No dependency on our types is needed.

* Our rows use `ceil(width/64)` native-endian UInt64 words. X maps to bit
  `X % 64` in word `X / 64`. Each row starts on a new word. Unused high
  bits are zero. A chunk may begin at any global X coordinate. The host
  handles placement into a wider image and owns any shared boundary words.
* Validate dtype, codec chain, indices, shape products and exact active
  spans before mutation. Preserve borrowed inputs and destination guards.
  Retain no pointer after return. Allow a single synchronous worker.
* Specify the nominal shape of edge chunks and behavior outside the
  logical array. Missing keys must honor both false and true fill values.
  Distinguish chunk fill samples from unused storage bits.
* Bound workspace per active chunk, including compressed input/output and
  codec state. For packed storage avoid a byte-per-pixel intermediate.
  For standard bytes, identify any codec requiring a full byte chunk and
  report that cost before allocation. No whole-volume staging.

## Reproducible interoperability case

With Python Zarr 3.4.2, NumPy 2.5.5 and numcodecs 0.17.1, the following
creates one uncompressed chunk. The mask has two rows of 65 pixels and
only column zero is true.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import zarr
from zarr.codecs import PackBits

mask = np.zeros((2, 65), dtype=bool)
mask[:, 0] = True
with TemporaryDirectory() as root:
    store = Path(root) / "mask.zarr"
    a = zarr.create_array(
        store=str(store), zarr_format=3, shape=mask.shape, chunks=mask.shape,
        dtype="bool", filters=[PackBits()], compressors=None,
    )
    a[:] = mask
    assert np.array_equal(a[:], mask)  # True
    assert (store / "c/0/0").read_bytes() == bytes.fromhex(
        "06 80 00 00 00 00 00 00 00 40 00 00 00 00 00 00 00 00"
    )  # True
```

The leading byte reports six unused bits. The 17 payload bytes use
high-bit-first ordering with no padding between rows. The second row
starts at bit offset 65, so payload byte 8 is `0x40`. Our native words
are `[1, 0, 1, 0]`. The zarrs 0.23.15 `packbits` encoder places successive
bits low-bit-first. Python Zarr in this environment recognized
`numcodecs.packbits` and rejected the unregistered name `packbits`.
Changing the metadata name alone cannot reconcile the layouts.

## Acceptance and measurements

* Verify both directions with independent Python and Rust readers for
  each mutually supported pipeline. Check metadata, full logical values
  and uncompressed bytes against an independent bit oracle. Unsupported
  pipelines should produce explicit errors.
* Cover widths 1, 7, 8, 9, 63, 64, 65 and 129, YX and ZYX, independent
  chunk buffers, unaligned chunk origins, partial edges, missing keys,
  nonzero fill, invalid padding counts, short buffers and corrupt streams.
* Compare standard Boolean bytes, packed storage and explicit conversions.
  Report first-call and warm read/write throughput, encoded bytes,
  cumulative allocations, peak live workspace and process RSS. Match chunk
  shapes, codec settings, durability and worker count. Include sparse,
  dense and random masks. Verify all outputs before accepting timings.

ChunkProcessing will handle its language bindings and application layout.
The host retains ownership of scheduling, pooling and dataset publication.
