"""Cross-check full blocks with standard Python Zarr and optionally F#."""

import itertools
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
from chunkprocessing_zarr import ZarrArray

import zarr

PROFILES = {
    "raw": None,
    "blosc": [zarr.codecs.BloscCodec(cname="lz4", clevel=3, shuffle="shuffle")],
    "blosc_zstd": [
        zarr.codecs.BloscCodec(cname="zstd", clevel=3, shuffle="bitshuffle")
    ],
    "zstd": [zarr.codecs.ZstdCodec(level=3, checksum=True)],
}


def rejects(call, *args, **kwargs):
    try:
        call(*args, **kwargs)
    except (ValueError, TypeError, OSError, OverflowError):
        return
    raise AssertionError("invalid operation accepted")


def create(path, profile, dtype="u2", endian="little", shape=(3, 5), chunks=(2, 4)):
    return zarr.create_array(
        store=str(path),
        shape=shape,
        chunks=chunks,
        dtype=dtype,
        serializer=zarr.codecs.BytesCodec(endian=endian),
        attributes={"marker": "λ"},
        fill_value=7,
        compressors=PROFILES[profile],
        zarr_format=3,
    )


def matrix(tmp):
    n = 0
    for profile, endian, dtype in itertools.product(
        PROFILES,
        ("little", "big"),
        ("u1", "i1", "u2", "i2", "u4", "i4", "u8", "i8", "f4", "f8", "c8", "c16"),
    ):
        rank = n % 5 + 1
        n += 1
        path = tmp / f"λ{n}"
        chunks = (1, 1, 2, 2, 4)[-rank:]
        shape = (2, 2, 3, 3, 5)[-rank:]
        a = create(path, profile, dtype, endian, shape, chunks)
        key = (1,) * rank
        dt = np.dtype(dtype)
        data = np.arange(np.prod(chunks), dtype=dt).reshape(chunks)
        if dt.kind == "c":
            data.imag[...] = -data.real - 2
        if dt.kind in "fc":
            data.flat[0] = -0.0
            data.flat[1] = np.nan
        if dt.kind in "iu":
            data.flat[0] = np.iinfo(dt).max
        region = tuple(slice(k) for k in chunks)
        a[region] = data
        before = (path / "zarr.json").read_bytes()
        with ZarrArray(path, access="close") as h:
            assert h.shape == shape and h.chunks == chunks and h.dtype == dt
            assert h.metadata["attributes"]["marker"] == "λ"
            assert h.direct == (
                profile == "raw" and (dt.itemsize == 1 or endian == sys.byteorder)
            )
            assert h.fill == 7
            pool = np.full(data.size + 2, 43, dtype=dt)
            dst = pool[1:-1].reshape(chunks)
            assert h.read_chunk_into(key, dst) is dst
            assert (dst == 7).all()
            h.read_chunk_into((0,) * rank, dst)
            assert dst.tobytes() == data.tobytes(), (dtype, endian, profile)
            assert pool[0] == pool[-1] == 43
            data.flags.writeable = False
            h.write_chunk(key, data)
            h.read_chunk_into(key, dst)
            assert dst.tobytes() == data.tobytes()
            sample = a[tuple(chunks)]
            assert np.asarray(sample, dtype=dt).tobytes() == data.flat[0].tobytes()
            assert a[region].tobytes() == data.tobytes()
            h.write_chunk((0,) * rank, np.full_like(data, 3))
            assert (a[region] == 3).all()
            expected = a[:]
            backing = np.full(expected.size + 2, 31, dtype=dt)
            volume = backing[1:-1].reshape(shape)
            assert h.read_into(volume) is volume
            assert volume.tobytes() == expected.tobytes()
            volume.flat[:] = np.arange(volume.size, dtype="u2")
            if dt.kind == "c":
                volume.imag[...] = -volume.real
            volume.flags.writeable = False
            saved = volume.tobytes()
            h.write(volume)
            assert a[:].tobytes() == saved == volume.tobytes()
            assert backing[0] == backing[-1] == 31
        assert (path / "zarr.json").read_bytes() == before
        rejects(h.read_chunk_into, key, dst)
        rejects(h.write, volume)
    print(n, "profiles verified")


def volumes(tmp):
    for profile, compressors in PROFILES.items():
        path = tmp / f"special-{profile}"
        a = zarr.create_array(
            str(path),
            shape=(4, 9),
            chunks=(2, 3),
            dtype="f4",
            compressors=compressors,
            zarr_format=3,
        )
        data = np.zeros(a.shape, dtype="f4")
        bits = data.view("u4")
        bits[0, 3] = 0x80000000
        bits[-1, -1] = 0x7FC01234
        with ZarrArray(path, access="close") as h:
            for bad in [
                data.T,
                data[:, ::2],
                data.view("i4"),
                data.reshape(-1),
                np.lib.stride_tricks.as_strided(data[:1], data.shape, data.strides),
            ]:
                rejects(h.write, bad)
                rejects(h.read_into, bad)
            rejects(h.write, data, skip_fill=2)
            assert not (path / "c").exists()
            data.flags.writeable = False
            rejects(h.read_into, data)
            with patch.object(
                h._lib, "cp_zarr_v1_write_volume", wraps=h._lib.cp_zarr_v1_write_volume
            ) as write:
                h.write(data, skip_fill=True)
                write.assert_called_once_with(
                    h._handle, data.ctypes.data, data.nbytes, True
                )
            assert not (path / "c/0/0").exists()
            assert a[:].tobytes() == data.tobytes()
            out = np.empty_like(data)
            with patch.object(
                h._lib, "cp_zarr_v1_read_volume", wraps=h._lib.cp_zarr_v1_read_volume
            ) as read:
                assert h.read_into(out).tobytes() == data.tobytes()
                read.assert_called_once_with(h._handle, out.ctypes.data, out.nbytes)
            h.write(np.zeros_like(data), skip_fill=True)
            assert not np.any(a[:].view("u4"))
            h.write(np.zeros_like(data))
            assert (path / "c/0/0").is_file()
            key = path / "c/1/1"
            key.write_bytes(b"bad")
            rejects(h.read_into, out)
            key.unlink()
            key.mkdir()
            rejects(h.write, data)
            assert not list(path.rglob(".cp-*.tmp"))
            key.rmdir()
            h.write(data)
            assert h.read_into(out).tobytes() == data.tobytes()
        rejects(h.read_into, out)
        with ZarrArray(path) as reader:
            rejects(reader.write, np.zeros_like(data), skip_fill=True)
    # Packed runs spanning axes, direct interior plus partial last slab,
    # and discontiguous slabs with two outer axes and a packed suffix.
    for i, chunks in enumerate([(5, 6, 7), (2, 6, 7), (1, 3, 7), (3, 4, 7), (1, 1, 4)]):
        path = tmp / f"slabs-{i}"
        a = create(path, "zstd", shape=(5, 6, 7), chunks=chunks)
        src = np.arange(210, dtype="u2").reshape(a.shape)
        with ZarrArray(path, access="sync") as h:
            h.write(src)
            np.testing.assert_array_equal(a[:], src)
            a[:] = src[::-1]
            np.testing.assert_array_equal(h.read_into(np.empty_like(src)), src[::-1])

    path = tmp / "oversize"
    a = create(path, "raw", shape=(1, 3), chunks=(3, 7))
    with ZarrArray(path, access="close") as h:
        h.write(np.full(a.shape, 7, dtype="u2"), skip_fill=True)
        assert not (path / "c").exists()
        h.write(np.zeros(a.shape, dtype="u2"), skip_fill=True)
        block = h.read_chunk_into((0, 0), np.empty(h.chunks, dtype="u2"))
        assert (block.ravel()[:3] == 0).all() and (block.ravel()[3:] == 7).all()


def errors(tmp):
    path = tmp / "bad"
    create(path, "zstd")
    rejects(ZarrArray, path, max_chunk_bytes=15)
    rejects(ZarrArray, path, access="typo")
    dst = np.ones((2, 4), "u2")
    with ZarrArray(path) as a:
        rejects(a.write_chunk, (0, 0), dst)
        for key in [(2, 0), (-1, 0), (0,), (0.5, 0), (1 << 64, 0)]:
            rejects(a.read_chunk_into, key, dst)
        for bad in [
            dst.T,
            dst[:1],
            dst.view("i2"),
            dst.byteswap().view(dst.dtype.newbyteorder()),
            np.lib.stride_tricks.as_strided(dst[:1], (2, 4), (8, 2)),
        ]:
            rejects(a.read_chunk_into, (0, 0), bad)
        dst.flags.writeable = False
        rejects(a.read_chunk_into, (0, 0), dst)
        assert (dst == 1).all()
    dst.flags.writeable = True
    with ZarrArray(path, access="close") as a:
        a.write_chunk((0, 0), dst)
        (path / "c/0/0").write_bytes(b"corrupt")
        rejects(a.read_chunk_into, (0, 0), dst)
    zarr.create_array(
        store=str(tmp / "gzip"),
        shape=(7,),
        chunks=(3,),
        dtype="uint16",
        compressors=[zarr.codecs.GzipCodec()],
    )
    rejects(ZarrArray, tmp / "gzip")


def malformed(tmp):
    for name in PROFILES:
        path = tmp / f"corrupt-{name}"
        create(path, name)
        key = path / "c/0/0"
        data = np.arange(8, dtype=np.uint16).reshape(2, 4)
        with ZarrArray(path, access="close") as h:
            h.write_chunk((0, 0), data)
            saved = key.read_bytes()
            for payload in [b"", b"broken", saved[:-1], saved + b"x"]:
                key.write_bytes(payload)
                rejects(h.read_chunk_into, (0, 0), data)
            key.unlink()
            key.mkdir()
            rejects(h.write_chunk, (0, 0), data)
            assert key.is_dir() and not list(key.parent.glob(".cp-*.tmp"))
    path = tmp / "invalid"
    create(path, "raw")
    meta = path / "zarr.json"
    original = json.loads(meta.read_bytes())
    for changes in [
        {"shape": [0, 1]},
        {"shape": [1] * 6},
        {"zarr_format": 2},
        {
            "chunk_grid": {
                "name": "regular",
                "configuration": {"chunk_shape": [1 << 60, 32]},
            }
        },
        {"codecs": [{"name": "bytes"}]},
        {
            "chunk_key_encoding": {
                "name": "default",
                "configuration": {"separator": "../"},
            }
        },
        {"storage_transformers": [{"name": "unknown"}]},
    ]:
        meta.write_text(json.dumps(original | changes))
        rejects(ZarrArray, path)


def sparse(tmp):
    shape = (65536, 131072, 65536)
    chunks = (32, 64, 64)
    key = tuple(n // c - 1 for n, c in zip(shape, chunks))
    a = create(tmp / "sparse", "zstd", shape=shape, chunks=chunks)
    with ZarrArray(tmp / "sparse", access="sync") as h:
        h.write_chunk(key, np.full(chunks, 65535, np.uint16))
    assert a[-1, -1, -1] == 65535 and a[0, 0, 0] == 7


def managed(tmp, dll):
    arrays = [create(tmp / name, name) for name in ("raw", "zstd", "blosc")]
    script = Path(__file__).with_name("interop.fsx")
    subprocess.run(
        ["dotnet", "fsi", f"--reference:{dll}", "--exec", str(script), str(tmp)],
        check=True,
    )
    for a in arrays:
        expected = np.full((3, 5), 7, np.uint16)
        expected[-1, -1] = 4711
        np.testing.assert_array_equal(a[:], expected)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as root:
        tmp = Path(root)
        volumes(tmp)
        matrix(tmp)
        errors(tmp)
        malformed(tmp)
        sparse(tmp)
        if len(sys.argv) > 1:
            managed(tmp, sys.argv[1])
    print("Zarr acceptance passed")
