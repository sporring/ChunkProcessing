"""One synchronous storage unit at a time. See PROTOCOL.md."""
import ctypes as ct
from dataclasses import dataclass
from math import prod
from pathlib import Path
import struct
import sys
from time import perf_counter_ns

import numpy as np


@dataclass(frozen=True)
class Case:
    fmt: str
    codec: str
    shape: tuple
    block: tuple

    def __post_init__(self):
        if (len(self.shape) != 3 or len(self.block) != 3
                or any(n <= 0 or b <= 0 or n % b for n, b in zip(self.shape, self.block))
                or not 4 <= prod(self.block) < 2**30):
            raise ValueError("Require positive whole blocks of at least four samples")
        if self.fmt == "tiff" and self.block != (1, *self.shape[1:]):
            raise ValueError("TIFF requires full planes")
        if self.codec not in {"zarr": ("raw", "lz4", "zstd"), "tiff": ("raw", "deflate")}[self.fmt]:
            raise ValueError("Unknown codec")

    def blocks(self):
        dz, dy, dx = self.block
        for z in range(0, self.shape[0], dz):
            for y in range(0, self.shape[1], dy):
                for x in range(0, self.shape[2], dx):
                    yield (slice(0, 1), slice(0, 1), slice(z, z+dz), slice(y, y+dy), slice(x, x+dx))

    def template(self):
        a = np.arange(prod(self.block), dtype=np.uint16)
        # Repeated gradient with deterministic low-bit noise, identified by block number.
        a = (a >> 3) + np.random.default_rng(42).integers(0, 16, a.size, dtype="u2")
        return a.reshape(1, 1, *self.block)


def configure(rust=False):
    import zarr
    from numcodecs import blosc
    blosc.set_nthreads(1)
    options = {"async.concurrency": 1, "threading.max_workers": 1}
    if rust:
        options.update({"codec_pipeline.path": "zarrs.ZarrsCodecPipeline",
                        "codec_pipeline.strict": True, "codec_pipeline.chunk_concurrent_minimum": 1,
                        "codec_pipeline.chunk_concurrent_maximum": 1})
    zarr.config.set(options)


def create_store(path, case):
    path.mkdir()
    if case.fmt == "zarr":
        import zarr
        compressors = {
            "raw": [],
            "lz4": [zarr.codecs.BloscCodec(typesize=2, cname="lz4", clevel=5, shuffle="shuffle")],
            "zstd": [zarr.codecs.ZstdCodec(level=3, checksum=False)],
        }
        zarr.create_group(store=str(path), zarr_format=3).create_array(
            "0", shape=(1, 1, *case.shape), chunks=(1, 1, *case.block), dtype="uint16",
            fill_value=0, compressors=compressors[case.codec], dimension_names=tuple("tczyx"))


class Zarr:
    def __init__(self, path, case, write, rust):
        import zarr
        self.array = zarr.open_array(str(path / "0"), mode="r+" if write else "r")
        if rust:
            import zarrs
            pipeline = self.array._async_array.codec_pipeline
            if (not isinstance(pipeline, zarrs.ZarrsCodecPipeline) or pipeline.impl is None
                    or pipeline.python_impl is not None):
                raise RuntimeError("Rust codec dispatch not guaranteed")
        self.target = None

    def read(self, i, key, a):
        from zarr.core.buffer.cpu import NDBuffer
        if self.target is None:
            self.target = NDBuffer.from_numpy_array(a)
        result = self.array.get_basic_selection(key, out=self.target)
        if not np.shares_memory(a, result):
            raise ValueError("Zarr replaced the destination")

    def write(self, i, key, a):
        self.array[key] = a


class Tiff:
    def __init__(self, path, case, write, rust):
        import tifffile
        self.api = tifffile
        self.path = path
        self.codec = None if case.codec == "raw" else "deflate"

    def read(self, i, key, a):
        result = self.api.imread(self.path / f"{i}.tif", out=a[0, 0, 0], maxworkers=1)
        if not np.shares_memory(a, result):
            raise ValueError("TIFF replaced the destination")

    def write(self, i, key, a):
        self.api.imwrite(self.path / f"{i}.tif", a[0, 0, 0], compression=self.codec,
                         compressionargs={"level": 6} if self.codec else None,
                         rowsperstrip=a.shape[-2], metadata=None, maxworkers=1)


class LibTiff:
    def __init__(self, path, case, write, rust):
        import os
        self.path = path
        self.compressed = int(case.codec == "deflate")
        self.fn = ct.CDLL(os.environ["CP_LIBTIFF"]).cp_page
        self.fn.argtypes = [ct.c_char_p, ct.c_void_p, ct.c_int, ct.c_int, ct.c_int, ct.c_int]
        self.fn.restype = ct.c_int

    def transfer(self, i, a, write):
        if self.fn(str(self.path / f"{i}.tif").encode(), a.ctypes.data, *a.shape[-2:],
                   self.compressed, write):
            raise OSError("libtiff page I/O failed")

    def read(self, i, key, a):
        self.transfer(i, a, 0)

    def write(self, i, key, a):
        self.transfer(i, a, 1)


def prepare(root, case, count):
    if case.fmt == "zarr":
        configure()
    buf = case.template()
    buf.tofile(root / "block.bin")
    for name in ["src", *(f"{op}{i}" for i in range(count) for op in ("write", "copy"))]:
        create_store(root / name, case)
    writer = (Zarr if case.fmt == "zarr" else Tiff)(root / "src", case, True, False)
    for i, key in enumerate(case.blocks()):
        struct.pack_into("<Q", buf, 0, i+1)
        writer.write(i, key, buf)


def validate(root, case, count):
    """Independently reopen every output. Require exactly one file per block."""
    expected = case.template()
    buf = np.empty_like(expected)
    sizes = []
    for name in ["src", *(f"{op}{i}" for i in range(count) for op in ("write", "copy"))]:
        path = root / name
        size = 0
        if case.fmt == "zarr":
            reader = Zarr(path, case, False, False)
            if (reader.array.shape != (1, 1, *case.shape)
                    or reader.array.chunks != (1, 1, *case.block)
                    or reader.array.dtype != expected.dtype
                    or (path / "0/zarr.json").read_bytes() != (root / "src/0/zarr.json").read_bytes()):
                raise ValueError("Zarr geometry, dtype or metadata changed")
        else:
            import tifffile
        for i, key in enumerate(case.blocks()):
            if case.fmt == "zarr":
                parts = [str(s.start // b) for s, b in zip(key, expected.shape)]
                size += (path / "0/c").joinpath(*parts).stat().st_size
                reader.read(i, key, buf)
            else:
                file = path / f"{i}.tif"
                size += file.stat().st_size
                with tifffile.TiffFile(file) as tif:
                    page = tif.pages[0]
                    if (len(tif.pages) != 1 or page.shape != case.shape[1:] or page.dtype != buf.dtype
                            or len(page.dataoffsets) != 1 or page.photometric != 1
                            or page.compression not in ((1,) if case.codec == "raw" else (8, 32946))):
                        raise ValueError("Invalid TIFF layout")
                    page.asarray(out=buf[0, 0, 0], maxworkers=1)
            struct.pack_into("<Q", expected, 0, i+1)
            if not np.array_equal(buf, expected):
                raise ValueError(f"{name} block {i} mismatch")
        sizes.append(size)
    return sizes


def worker(root, case, count, backend):
    if case.fmt == "zarr":
        configure(backend == "zarrs")
        factory = Zarr
    else:
        factory = LibTiff if backend == "libtiff" else Tiff
    expected = case.template()
    buf = expected.copy()
    for op in ("read", "write", "copy", "verify"):
        for trial in range(1 if op == "verify" else count):
            start = perf_counter_ns()
            src = factory(root / "src", case, False, backend == "zarrs") if op != "write" else None
            dst = factory(root / f"{op}{trial}", case, True, backend == "zarrs") if op in ("write", "copy") else None
            for i, key in enumerate(case.blocks()):
                if src:
                    src.read(i, key, buf)
                else:
                    struct.pack_into("<Q", buf, 0, i+1)
                if dst:
                    dst.write(i, key, buf)
                if op == "verify":
                    struct.pack_into("<Q", expected, 0, i+1)
                    if not np.array_equal(buf, expected):
                        raise ValueError(f"Incorrect block {i}")
            del src, dst
            elapsed = perf_counter_ns() - start
            struct.pack_into("<Q", expected, 0, i+1)
            if not np.array_equal(buf, expected):
                raise ValueError("Modified buffer")
            if op != "verify":
                print(op, trial, elapsed, -1, flush=True)


if __name__ == "__main__":
    backend, root, fmt, codec, *args = sys.argv[1:]
    nums = tuple(map(int, args))
    worker(Path(root), Case(fmt, codec, nums[:3], nums[3:6]), nums[6], backend)
