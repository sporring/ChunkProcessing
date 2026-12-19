"""Contract checks use small temporary files, no client checkout required."""
import tempfile
import unittest
from pathlib import Path

from storage import Case, prepare, validate, worker


class Contract(unittest.TestCase):
    def test_bad_geometry(self):
        for shape, block in [((3, 5, 7), (2, 5, 7)), ((1, 0, 7), (1, 1, 7)),
                             ((1, 1, 1), (1, 1, 1))]:
            with self.assertRaises(ValueError):
                Case("zarr", "raw", shape, block)

    def test_full_output_and_corruption(self):
        for fmt, codec, block in [("zarr", "lz4", (1, 3, 5)), ("tiff", "deflate", (1, 6, 10))]:
            with self.subTest(fmt=fmt), tempfile.TemporaryDirectory() as tmp:
                case = Case(fmt, codec, (2, 6, 10), block)
                root = Path(tmp)
                prepare(root, case, 1)
                worker(root, case, 1, "python")
                validate(root, case, 1)
                output = root / "copy0"
                if fmt == "zarr":
                    import zarr
                    zarr.open_array(output / "0", mode="r+")[0, 0, -1, -1, -1] = 65535
                else:
                    (output / "1.tif").unlink()
                with self.assertRaises((ValueError, FileNotFoundError)):
                    validate(root, case, 1)

    def test_stream_controls(self):
        from run import cases
        layouts = [c for c in cases("stream") if c.codec == "raw"]
        self.assertEqual([c.template().nbytes for c in layouts],
                         [32768, 262144, 1048576, 4194304])
        self.assertTrue(all(c.shape == (64, 256, 256) and c.fmt == "zarr" for c in layouts))
