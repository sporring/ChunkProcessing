# TIFF handover for qim3d

**Deflate update.** Both codec builds pass the same Python API tests.
See the [new comparison](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/tiff/DEFLATE.md) for identical
input streams and level tradeoffs. The earlier timings below predate
the fork's direct Deflate path.

**Reading.** Ready for an opt-in eager scalar trial on macOS arm64.
All 909 physical pages of the six example files matched tifffile, including
PackBits. Check eligibility before dispatch. Keep tifffile for virtual
stacks, series selection, OME, logical planes without independent IFDs,
nontrivial ImageJ axes, orientation transforms, sub-byte Boolean images
and unsupported codecs. TIFF tags alone cannot settle every series decision.
Tiled reads need explicit permission for a second decoded page. On the
tested Deflate stack tifffile was faster.

**Writing.** Ready for trials with new local files and ordinary scalar
pages. Keep existing handling for replacement, virtual stacks, series
metadata, implicit RGB conventions and non-contiguous slicing. Deflate
is lossless. For speed try `compression=True, deflate_level=2` and
measure the size tradeoff. The default-level ramp lagged tifffile.
[Real fly results](GEOTIFF_RUST_DEFLATE.md) show a smaller gap. Do not change defaults based on
one M1. Review the [numbers](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/TIFF.md).

## Use from a checkout

From ChunkProcessing with the [specified fork](../tiff/README.md)
and NumPy installed, on macOS run

```sh
cargo build --manifest-path tiff/Cargo.toml --release --locked
export PYTHONPATH="$PWD/bindings/python"
export CHUNKPROCESSING_TIFF_LIB="$PWD/tiff/target/release/libchunkprocessing_tiff.dylib"
```

```python
import numpy as np
import chunkprocessing_tiff as tif

a = tif.read_tiff("source.tif")
tif.write_tiff("new.tif", a, compression=True, rows_per_strip=64)
with tif.TiffReader("source.tif") as reader:
    info = reader.page_info(0)
    if info.status == 0:
        plane = np.empty(info.shape, dtype=info.dtype)
        assert reader.read_page_into(0, plane) is plane  # True
```

`read_tiff(path, out=dst)` fills a native contiguous array, including a
writable memmap backed by **another** file. That memmap contains decoded
pixels. A direct file-backed virtual image still needs `tifffile.memmap`.
A single physical page defaults to YX. Use `volume=True` for a known
singleton ZYX volume. The built-in writer marks its own singleton volumes.
Widths 3 and 4 remain spatial. Explicit `write_page(rgb)` supports YX3
UInt8. YX2 is reserved for two floating samples. No implicit complex casts.

For stacks, apply qim3d's filtering and ambiguity checks, then pass the
lexically sorted sequence to `read_stack(paths, out=dst)`. Supply a
matching list of new paths to `write_stack(paths, a, sliced_dim=0)`
using the consumer basename and `str(i).zfill(len(str(n)))`. Slicing
dimensions 1 and 2 generally yields non-contiguous planes and is rejected
before any file is opened for output. No automatic volume copy. Use the
original writer for these cases. No transaction spans multiple files.

`TiffWriter` finishes on normal context exit. An exception aborts the
current file. A successful explicit `finish()` returns byte length, page
count and BigTIFF status. Staging requires local no-replace hard links.
Keep staged publication by default. For a caller-owned private working
directory, `TiffWriter(path, direct=True)`, `write_tiff` and `write_stack`
can create new files directly. The caller must discard partial files on
failure and publish the directory only after all writes succeed. No mode
overwrites an existing file. Check a destination is safe before any
consumer-side replacement.
Do not retry failed native I/O. Invalid buffers raise ValueError,
unsupported layouts raise NotImplementedError and file failures raise
OSError. Discard partially filled data after an error.
[Full contract](../spec/operations/tiff.md) · [Verification](../tiff/README.md#smoke-test-and-independent-verification)
