"""Independent verification of the optional HDF5 Python and .NET adapters."""

import itertools
import subprocess
import sys
import tempfile
from pathlib import Path

import h5py
import hdf5plugin
import numpy as np
from chunkprocessing_hdf5 import Hdf5Reader, Hdf5Writer


def reject(call, *args, **kwargs):
    try:
        call(*args, **kwargs)
    except (ValueError, TypeError, OSError, OverflowError):
        return
    raise AssertionError(f"invalid call accepted by {call}")


def matrix(tmp):
    # Recreate the 64 profiles from notes/hdf5-interop-probe.zip.
    path = tmp / "λ.h5"
    chunks = {"chunks": (2, 6, 7)}
    gzip = dict(chunks, compression="gzip", shuffle=True)
    profiles = [
        {},
        chunks,
        gzip,
        dict(gzip, fletcher32=True),
        dict(gzip, maxshape=(None, 13, 17)),
        dict(chunks, **hdf5plugin.Bitshuffle(nelems=0, cname="lz4")),
        dict(chunks, **hdf5plugin.Zstd()),
        dict(chunks, **hdf5plugin.Blosc(cname="lz4")),
    ]
    rng = np.random.default_rng(42)
    for dtype in ("u2", "f4"):
        shape = (5, 13, 17)
        a = (
            rng.integers(65536, size=shape, dtype="u2")
            if dtype == "u2"
            else rng.standard_normal(shape, dtype="f4")
        )
        expected = a[1:, 3:, 4:]
        pool = np.full(expected.size + 2, 43, dtype)
        dst = pool[1:-1].reshape(expected.shape)
        for endian, version, options in itertools.product(
            ("<", ">"), ("earliest", "latest"), profiles
        ):
            with h5py.File(path, "w", libver=version) as f:
                f.create_dataset("image", data=a.astype(endian + dtype), **options)
            with Hdf5Reader(path, "image") as r:
                assert (
                    r.shape == shape
                    and r.dtype == a.dtype
                    and r.chunks == options.get("chunks")
                )
                dst.fill(0)
                assert r.read_into((1, 3, 4), dst) is dst
                assert dst.tobytes() == expected.tobytes(), (
                    dtype,
                    endian,
                    version,
                    options,
                )
                assert pool[0] == pool[-1] == 43
    print("64 independent HDF5 reads passed")


def writes(tmp):
    for i, dtype in enumerate(
        ("u1", "i1", "u2", "i2", "u4", "i4", "u8", "i8", "f4", "f8")
    ):
        rank = i % 5 + 1
        shape = (2, 1, 5, 13, 17)[-rank:]
        chunks = (1, 1, 2, 6, 7)[-rank:]
        a = np.arange(np.prod(shape)).astype(dtype).reshape(shape)
        if a.dtype.kind == "f":
            a.flat[:4] = [-0.0, np.inf, -np.inf, np.nan]
            a.view("u" + dtype[1:]).flat[3] += 17
        else:
            a.flat[:2] = [np.iinfo(dtype).min, np.iinfo(dtype).max]
        for j, kw in enumerate(
            [{}, {"chunks": chunks}, {"chunks": chunks, "shuffle": True, "deflate": 4}]
        ):
            path = tmp / f"{i}-{j}.h5"
            src = a.copy()
            src.flags.writeable = False
            with Hdf5Writer(path, "/a/b/data", shape, dtype, **kw) as w:
                w.write((0,) * rank, src)
                patch = np.full(tuple(min(n, 4) for n in shape), 7, dtype)
                w.write(tuple(n - m for n, m in zip(shape, patch.shape)), patch)
                assert not path.exists()
            expected = a.copy()
            expected[tuple(slice(-n, None) for n in patch.shape)] = patch
            assert src.tobytes() == a.tobytes()
            with h5py.File(path, "r") as f:
                d = f["a/b/data"]
                assert d.chunks == kw.get("chunks") and d.dtype == a.dtype
                assert d.shuffle == kw.get("shuffle", False)
                assert d.compression_opts == kw.get("deflate")
                assert d[:].tobytes() == expected.tobytes()
            with Hdf5Reader(path, "a/b/data") as r:
                assert (
                    r.read_into((0,) * rank, np.empty_like(a)).tobytes()
                    == expected.tobytes()
                )
            reject(Hdf5Writer, path, "data", shape, dtype)
    print("30 independent HDF5 write and patch checks passed")


def sparse(tmp):
    path = tmp / "sparse.h5"
    for version in ("earliest", "latest"):
        with h5py.File(path, "w", libver=version) as f:
            d = f.create_dataset(
                "image",
                shape=(65536, 131072, 65536),
                maxshape=(None,) * 3,
                dtype="u2",
                chunks=(32, 64, 64),
                compression="gzip",
                fillvalue=7,
            )
            d[-1, -1, -1] = 54321
        with Hdf5Reader(path, "image") as r:
            out = r.read_into((65534, 131070, 65471), np.empty((2, 2, 65), "u2"))
            assert out.flat[-1] == 54321 and np.all(out.ravel()[:-1] == 7)
    print("Both sparse 1 PiB region checks passed")


def invalid(tmp):
    path = tmp / "bad.h5"
    with h5py.File(path, "w") as f:
        d = f.create_dataset(
            "d", data=np.arange(128, dtype="u2"), chunks=(64,), fletcher32=True
        )
        f["soft"] = h5py.SoftLink("/d")
        f["external"] = h5py.ExternalLink("missing.h5", "d")
        f["complex"] = np.ones(7, "c8")
        f.create_dataset(
            "other-blosc",
            data=np.arange(128, dtype="u2"),
            **hdf5plugin.Blosc(cname="zstd"),
        )
        f.create_dataset(
            "other-shuffle",
            data=np.arange(128, dtype="u2"),
            **hdf5plugin.Bitshuffle(cname="zstd"),
        )
        offset = d.id.get_chunk_info(0).byte_offset
    for name in (
        "soft",
        "external",
        "complex",
        "other-blosc",
        "other-shuffle",
        "./d",
        "/../d",
        "missing",
    ):
        reject(Hdf5Reader, path, name)
    reject(Hdf5Reader, path, "d", max_chunk_bytes=127)
    with Hdf5Reader(path, "d") as r:
        out = np.zeros(4, "u2")
        for idx in [-1, 125, 1 << 64, 1.5]:
            reject(r.read_into, (idx,), out)
        for bad in [
            out.view("i2"),
            out[::2],
            out.reshape(2, 2),
            out[:0],
            out.view(out.dtype.newbyteorder()),
            np.lib.stride_tricks.as_strided(out, (4,), (2,)),
        ]:
            reject(r.read_into, (0,), bad)
        out.flags.writeable = False
        reject(r.read_into, (0,), out)
        assert not out.any()
    reject(r.read_into, (0,), np.empty(2, "u2"))
    with path.open("r+b") as f:
        f.seek(offset)
        f.write(b"\xff")
    with Hdf5Reader(path, "d") as r:
        reject(r.read_into, (0,), np.empty(2, "u2"))
    target = tmp / "abort.h5"
    reject(Hdf5Writer, target, "d", (2,), "u2", deflate=3)
    reject(Hdf5Writer, target, "d", (2,), "u2", chunks=(0,))
    try:
        with Hdf5Writer(target, "d", (3,), "u2") as w:
            w.write((0,), np.ones(3, "u2"))
            raise RuntimeError("cancel")
    except RuntimeError as e:
        assert str(e) == "cancel"
    assert not target.exists()
    with Hdf5Writer(target, "d", (3,), "u2") as w:
        reject(w.write, (0,), np.ones(3, "i2"))
        target.write_bytes(b"keep")
        reject(w.finish)
    assert target.read_bytes() == b"keep"


def managed(tmp, dll):
    data = np.arange(1105, dtype="u2").reshape(5, 13, 17)
    with h5py.File(tmp / "net.h5", "w") as f:
        f.create_dataset(
            "entry/image", data=data.astype(">u2"), chunks=(2, 6, 7), compression="gzip"
        )
    subprocess.run(
        [
            "dotnet",
            "fsi",
            f"--reference:{dll}",
            "--exec",
            str(Path(__file__).with_name("interop.fsx")),
            str(tmp),
        ],
        check=True,
    )
    expected = np.zeros_like(data)
    expected[1:, 3:, 4:] = data[1:, 3:, 4:]
    with h5py.File(tmp / "managed.h5", "r") as f:
        np.testing.assert_array_equal(f["entry/image"][:], expected)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        matrix(root)
        writes(root)
        sparse(root)
        invalid(root)
        if len(sys.argv) > 1:
            managed(root, sys.argv[1])
    print("HDF5 acceptance passed")
