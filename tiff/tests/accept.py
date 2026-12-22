"""Opt-in native TIFF acceptance, including independent readers and writers."""

import os
import struct
import subprocess
import tempfile
import unittest
import zlib
from pathlib import Path

import chunkprocessing_tiff as cp
import numpy as np
import tifffile as tf

root = Path(__file__).resolve().parents[2]
pixels = np.loadtxt(root / "tests/fixtures/tiff-u16.txt", dtype="u2")


def equal(a, b):
    assert a.dtype == b.dtype and a.shape == b.shape
    np.testing.assert_array_equal(a.view("u1"), b.view("u1"))


def exchange(folder):
    src = np.stack([np.bitwise_xor(pixels.view("u1"), i).view("u2") for i in range(5)])
    with cp.TiffWriter(folder / "py-粒.tif", variant="big", rows_per_strip=2) as w:
        for page in src:
            w.write_page(page, description="spacing=2.5")
    return src


class Tiff(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)
        self.p = self.d / "α.tif"

    def test_scalars(self):
        for kind in ("u1", "i1", "u2", "i2", "u4", "i4", "u8", "i8", "f4", "f8"):
            a = np.arange(105, dtype=kind).reshape(3, 5, 7)
            if kind.startswith("f"):
                a.flat[:4] = [-0.0, np.inf, -np.inf, np.nan]
                a.view("u" + kind[1]).flat[3] |= 27
            else:
                a.flat[:2] = np.iinfo(kind).min, np.iinfo(kind).max
            a.flags.writeable = False
            for order, bo in (("big", ">"), ("little", "<")):
                for big in (False, True):
                    for codec in (False, True, "lzw"):
                        with self.subTest(kind=kind, order=order, big=big, codec=codec):
                            p = self.d / f"{kind}{order}{big}{codec}.tif"
                            cp.write_tiff(
                                p,
                                a,
                                variant="big" if big else "classic",
                                byteorder=order,
                                compression=codec,
                                rows_per_strip=2,
                            )
                            with tf.TiffFile(p) as f:
                                self.assertEqual(
                                    (f.is_bigtiff, f.byteorder, len(f.pages)), (big, bo, 3)
                                )
                                self.assertEqual(
                                    f.pages[0].compression, {False: 1, True: 8, "lzw": 5}[codec]
                                )
                                for j, page in enumerate(f.pages):
                                    equal(page.asarray(), a[j])
                            p.unlink()
                            tf.imwrite(
                                p,
                                a,
                                photometric="minisblack",
                                compression="deflate" if codec is True else codec or None,
                                rowsperstrip=2,
                                bigtiff=big,
                                byteorder=bo,
                            )
                            equal(cp.read_tiff(p), a)

    def test_deflate_independent_streams(self):
        image = np.random.default_rng(42).integers(0, 65536, (137, 257), dtype="u2")
        for level in range(10):
            cp.write_tiff(self.p, image, compression=True, rows_per_strip=32, deflate_level=level)
            with tf.TiffFile(self.p) as f:
                offsets, sizes = f.pages[0].dataoffsets, f.pages[0].databytecounts
            raw = self.p.read_bytes()
            self.assertEqual(len(offsets), 5)
            for i, (offset, size) in enumerate(zip(offsets, sizes)):
                d = zlib.decompressobj()
                block = d.decompress(raw[offset : offset + size])
                self.assertTrue(d.eof and not d.unused_data)
                self.assertEqual(block, image[i * 32 : (i + 1) * 32].tobytes())
            equal(cp.read_tiff(self.p), image)
            broken = bytearray(raw)
            broken[offsets[-1] + sizes[-1] - 1] ^= 1
            self.p.write_bytes(broken)
            with self.assertRaises(OSError):
                cp.read_tiff(self.p)
            self.p.unlink()

    def test_direct_deflate_exact_stream(self):
        image = np.arange(221, dtype="u2").reshape(13, 17)
        stream = zlib.compress(image.tobytes())
        for data in (stream, stream[:-1], stream + b"x", stream + stream[-4:], stream * 2):
            with tf.TiffWriter(self.p) as f:
                f.write(
                    iter([data]),
                    shape=image.shape,
                    dtype=image.dtype,
                    compression="deflate",
                    photometric="minisblack",
                    metadata=None,
                )
            if data == stream:
                equal(cp.read_tiff(self.p), image)
            else:
                with self.assertRaises(OSError):
                    cp.read_tiff(self.p)

    def test_deflate_level(self):
        for codec, level in [(False, 2), ("lzw", 2), (True, 10), (True, -1)]:
            with self.assertRaises(ValueError):
                cp.write_tiff(self.p, pixels, compression=codec, deflate_level=level)
            self.assertFalse(self.p.exists())
        a = np.arange(1024 * 64, dtype="u2").reshape(64, 1024)
        for level in (0, 1, 2, 6, 9):
            cp.write_tiff(self.p, a, compression=True, deflate_level=level)
            equal(tf.imread(self.p), a)
            equal(cp.read_tiff(self.p), a)
            self.p.unlink()

    def test_shapes(self):
        for shape in [(1, 1), (3, 4), (1, 3, 4), (2, 5, 3), (4, 1, 1)]:
            x = np.arange(np.prod(shape), dtype="u2").reshape(shape)
            cp.write_tiff(self.p, x)
            equal(cp.read_tiff(self.p), x)
            with self.assertRaises(FileExistsError):
                cp.write_tiff(self.p, x)
            self.p.unlink()

    def test_stream(self):
        a = exchange(self.d)
        path = self.d / "py-粒.tif"
        with cp.TiffReader(path) as r:
            info = r.page_info(0)
            self.assertEqual(
                (info.rows, info.spacing, info.big, info.description), (2, 2.5, 1, "spacing=2.5")
            )
            self.assertTrue(info.direct_candidate)
            dst = np.full((5, 5), 123, dtype="u2")
            for i in (4, 1, 0):
                view = dst[1:4]
                self.assertIs(r.read_page_into(i, view), view)
                equal(view, a[i])
            np.testing.assert_array_equal(dst[[0, 4]], 123)
            with self.assertRaises(ValueError):
                r.read_page_into(5, view)
            for bad in (dst, view.view("i2"), view.T, view[::-1]):
                with self.assertRaises(ValueError):
                    r.read_page_into(0, bad)
            view.flags.writeable = False
            with self.assertRaises(ValueError):
                r.read_page_into(0, view)
        r.close()
        with self.assertRaises(ValueError):
            r.page_info(0)
        m = np.memmap(self.d / "mapped", mode="w+", shape=a.shape, dtype=a.dtype)
        self.assertIs(cp.read_tiff(path, m), m)
        equal(m, a)
        with self.assertRaises(ValueError):
            cp.read_tiff(path, page_bytes=29)
        with self.assertRaises(ValueError):
            cp.read_tiff(path, block_bytes=19)
        with self.assertRaises(TypeError):
            cp.read_tiff(path, virtual_stack=True)

    def test_paths(self):
        a = np.arange(12 * 5 * 4, dtype="f4").reshape(12, 5, 4)
        paths = [self.d / f"bone{i:02}.tif" for i in range(12)]
        cp.write_stack(paths, a, compression=True)
        (self.d / "skip.tiff").touch()
        files = sorted(
            p for p in self.d.iterdir() if "bone" in p.name and p.suffix in (".tif", ".tiff")
        )
        equal(cp.read_stack(files), a)
        equal(cp.read_stack(files[::-1]), a[::-1])
        equal(cp.read_stack(files[:1]), a[:1])
        with self.assertRaises(FileExistsError):
            cp.write_stack(paths, a)
        for axis in (1, 2):
            targets = [self.d / f"axis_{i}.tif" for i in range(a.shape[axis])]
            with self.assertRaises(ValueError):
                cp.write_stack(targets, a, sliced_dim=axis)
            self.assertFalse(any(p.exists() for p in targets))

    def test_tiles_and_channels(self):
        a = np.arange(19 * 21, dtype="u2").reshape(19, 21)
        tf.imwrite(self.p, a, tile=(16, 16), compression="packbits")
        with self.assertRaises(NotImplementedError):
            cp.read_tiff(self.p)
        equal(cp.read_tiff(self.p, allow_tiles=True), a)
        self.p.unlink()
        for channels, kind in [(3, "u1"), (2, "f4"), (2, "f8")]:
            x = np.arange(3 * 7 * channels, dtype=kind).reshape(3, 7, channels)
            with cp.TiffWriter(self.p, resolution=(100, 200, 3)) as w:
                w.write_page(x)
            equal(tf.imread(self.p), x)
            with cp.TiffReader(self.p) as r:
                self.assertEqual(r.page_info(0).resolution, (100, 200, 3))
                equal(r.read_page_into(0, np.empty_like(x)), x)
            self.p.unlink()

    def test_provenance(self):
        for desc in ("ImageJ=1.53\nimages=4\nchannels=4", "<OME/>"):
            tf.imwrite(self.p, pixels, metadata=None, description=desc)
            with self.assertRaises(NotImplementedError):
                cp.read_tiff(self.p)
            with cp.TiffReader(self.p) as r:
                equal(r.read_page_into(0, np.empty_like(pixels)), pixels)
        tf.imwrite(self.p, pixels, extratags=[(274, "H", 1, 3, False)])
        with cp.TiffReader(self.p) as r:
            info = r.page_info(0)
            self.assertTrue(info.flags & 1)
            self.assertEqual((info.orientation, info.status), (3, 2))
        with self.assertRaises(NotImplementedError):
            cp.read_tiff(self.p)
        tf.imwrite(self.p, pixels, metadata=None)
        a = np.memmap(self.p, mode="r+", dtype="u2", shape=pixels.shape)
        with self.assertRaises(ValueError):
            cp.read_tiff(self.p, out=a)
        equal(tf.imread(self.p), pixels)

    @unittest.skipUnless(os.getenv("CP_TIFF_LIBTIFF"), "requires tiffcp")
    def test_libtiff(self):
        x = np.stack([pixels, pixels + 1, pixels + 2])
        for kind in ("u2", "i4", "f4", "f8"):
            src = x.astype(kind)
            if kind[0] == "f":
                src[0, 0, :4] = [-0.0, np.nan, -np.inf, np.inf]
                src.view("u" + kind[1])[0, 0, 1] |= 27
            for codec, flag in ((False, "none"), (True, "zip"), ("lzw", "lzw")):
                cp.write_tiff(
                    self.p, src, variant="big", byteorder="big", rows_per_strip=2, compression=codec
                )
                other = self.d / "lib.tif"
                subprocess.run(
                    ["tiffcp", "-L", "-c", flag, "-r", "2", str(self.p), str(other)], check=True
                )
                equal(cp.read_tiff(other), src)
                with tf.TiffFile(other) as f:
                    for z, page in enumerate(f.pages):
                        equal(page.asarray(), src[z])
                self.p.unlink()
                other.unlink()

    @unittest.skipUnless(os.getenv("CP_TIFF_EXAMPLES"), "requires qim3d example directory")
    def test_real(self):
        examples = sorted(Path(os.environ["CP_TIFF_EXAMPLES"]).glob("*.tif"))
        self.assertTrue(examples)
        for path in examples:
            with tf.TiffFile(path) as f, cp.TiffReader(path) as reader:
                self.assertEqual(reader.page_count, len(f.pages))
                for i, p in enumerate(f.pages):
                    actual = reader.read_page_into(i, np.empty(p.shape, p.dtype))
                    equal(actual, p.asarray())
                equal(cp.read_tiff(path), f.asarray())

    def test_direct_series(self):
        for invalid in [None, "true", 1]:
            with self.assertRaises((ValueError, TypeError)):
                cp.TiffWriter(self.p, direct=invalid)
            self.assertFalse(self.p.exists())
        a = pixels.copy()
        a.flags.writeable = False
        with cp.TiffWriter(self.p, direct=True, variant="big") as writer:
            self.assertEqual(list(self.d.iterdir()), [self.p])
            writer.write_page(a)
            writer.write_page(a)
        before = self.p.read_bytes()
        with self.assertRaises(FileExistsError):
            cp.write_tiff(self.p, a, direct=True)
        self.assertEqual(before, self.p.read_bytes())
        equal(tf.imread(self.p), np.stack([pixels, pixels]))
        files = [self.d / f"{i}.tif" for i in range(2)]
        cp.write_stack(files, np.stack([pixels, pixels]), direct=True)
        for f in files:
            equal(tf.imread(f), pixels)
        partial = self.d / "partial.tif"
        with self.assertRaises(RuntimeError), cp.TiffWriter(partial, direct=True) as w:
            w.write_page(a)
            raise RuntimeError("cancel")
        self.assertTrue(partial.is_file())
        partial.unlink()

    def test_failures(self):
        with self.assertRaises(OSError):
            cp.read_tiff(self.p)
        with self.assertRaises(RuntimeError), cp.TiffWriter(self.p) as w:
            w.write_page(pixels)
            raise RuntimeError()
        self.assertFalse(self.p.exists())
        with self.assertRaises(ValueError):
            cp.write_tiff(self.p, pixels > 0)
        with cp.TiffWriter(self.p) as w:
            w.write_page(pixels)
            w.write_page(pixels.view("i2"))
        with self.assertRaises(ValueError):
            cp.read_tiff(self.p)
        tf.imwrite(self.p, pixels)
        with self.p.open("r+b") as f:
            f.truncate(self.p.stat().st_size - 1)
        with self.assertRaises(OSError):
            cp.read_tiff(self.p)

    @unittest.skipUnless(os.getenv("CP_TIFF_SPARSE"), "requires sparse filesystem")
    def test_sparse(self):
        tf.imwrite(self.p, pixels, bigtiff=True, rowsperstrip=1, byteorder="<")
        with tf.TiffFile(self.p) as f:
            p = f.pages[0]
            table = p.tags[273].valueoffset
            self.assertEqual(p.tags[273].dtype, 16)
        with self.p.open("r+b") as file:
            for i, row in enumerate(pixels):
                offset = (1 << 32) + 4096 + i * 10
                file.seek(table + 8 * i)
                file.write(struct.pack("<Q", offset))
                file.seek(offset)
                file.write(row.astype("<u2").tobytes())
        equal(cp.read_tiff(self.p), pixels)

    @unittest.skipUnless(os.getenv("CP_TIFF_NET"), "supply path to .NET assembly")
    def test_net(self):
        a = exchange(self.d)
        for script in ("interop.fsx", "series.fsx"):
            subprocess.run(
                [
                    "dotnet",
                    "fsi",
                    "--reference:" + os.environ["CP_TIFF_NET"],
                    "--exec",
                    str(Path(__file__).with_name(script)),
                ],
                env=dict(os.environ, CP_TIFF_TEST=str(self.d)),
                check=True,
            )
        equal(cp.read_tiff(self.d / "net.tif"), a)
        with tf.TiffFile(self.d / "net.tif") as f:
            self.assertEqual((f.byteorder, f.is_bigtiff, len(f.pages)), (">", False, 5))
            for i, page in enumerate(f.pages):
                equal(page.asarray(), a[i])
                self.assertEqual(page.description, "managed")


if __name__ == "__main__":
    unittest.main()
