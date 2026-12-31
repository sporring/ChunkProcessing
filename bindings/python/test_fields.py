"""Dense mixed intensity and two-field XYZ contracts."""

import unittest

import numpy as np

import chunkprocessing as cp


class FieldTests(unittest.TestCase):
    def test_matrix(self):
        for s in ("u1", "i1", "u2", "i2", "u4", "i4", "f4", "f8"):
            x = np.arange(37, dtype=s).reshape(1, 1, 37)
            x.flags.writeable = False
            for d in ("u1", "i1", "u2", "i2", "u4", "i4", "f4", "f8"):
                buf = np.full(39, 99, dtype=d)
                dst = buf[1:-1].reshape(x.shape)
                self.assertIs(cp.stretch_into(x, 0, 36, 72, 0, dst), dst)
                np.testing.assert_array_equal(buf, [99, *range(72, -1, -2), 99])

    def test_rounding(self):
        x = np.array([-np.inf, 0.5, 1.5, 2.5, 300, np.inf, np.nan], np.float32)
        dst = np.empty(x.shape, np.uint8)
        cp.open_backend().stretch_into(x, 0, 300, 0, 300, dst)
        np.testing.assert_array_equal(dst, [0, 0, 2, 2, 255, 255, 0])
        for bad in (x, x.view('u1')[:7], dst[:5], dst.astype(bool), dst.astype('u8')):
            with self.assertRaises(ValueError):
                cp.stretch_into(x, 0, 1, 0, 1, bad)
        for hi in (0, np.nan, np.inf):
            with self.assertRaises(ValueError):
                cp.stretch_into(x, 0, hi, 0, 1, dst)
        np.testing.assert_array_equal(dst, [0, 0, 2, 2, 255, 255, 0])

    def test_empty_and_misaligned(self):
        for dtype in (np.float32, np.float64):
            empty = np.empty((3, 0), dtype)
            self.assertIs(cp.cross3_into(empty, empty, empty), empty)
            with self.assertRaises(ValueError):
                cp.stretch_into(empty, 0, 1, 0, 255, empty.copy())
            packed = np.full((3, 17), 3, dtype)
            wrong = np.ndarray(packed.shape, dtype, buffer=bytearray(packed.nbytes + 1), offset=1)
            out = np.full_like(packed, 99)
            with self.assertRaises(ValueError):
                cp.cross3_into(packed, wrong, out)
            with self.assertRaises(ValueError):
                cp.stretch_into(wrong, 0, 1, 0, 255, out)
            np.testing.assert_array_equal(out, 99)

    def test_cross(self):
        for dtype in (np.float32, np.float64):
            shape = (2, 3, 17)
            a = tuple(np.full(shape, v, dtype) for v in (2, 3, 5))
            b = np.stack([np.full(shape, v, dtype) for v in (7, 11, 13)])
            b.flags.writeable = False
            for x in a:
                x.flags.writeable = False
            dst = tuple(np.full(shape, 99, dtype) for _ in range(3))
            self.assertIs(cp.cross3_into(a, b, dst), dst)
            for x, v in zip(dst, [-16, 9, 1]):
                np.testing.assert_array_equal(x, v)
            for bad in (dst[:2], b, (dst[0], dst[2], dst[2]), (dst[0], dst[1], dst[2][::2])):
                with self.assertRaises(ValueError):
                    cp.cross3_into(a, b, bad)
            c = b.copy()
            with self.assertRaises(ValueError):
                cp.cross3_into(a, c, c)
            np.testing.assert_array_equal(c, b)
            cp.cross3_into(a, a, c)
            np.testing.assert_array_equal(c, 0)


if __name__ == "__main__":
    unittest.main()
