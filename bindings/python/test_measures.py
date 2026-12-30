import unittest

import numpy as np
import chunkprocessing as cp


class Measures(unittest.TestCase):
    def test_geometry(self):
        line = np.array([[0., 0.], [3., 2.]])
        line.flags.writeable = False
        self.assertEqual(cp.length(line, (1, 2)), 5.)
        lines = np.array([[[0., 0., 0.], [1., 2., 2.]]]*2)
        self.assertEqual(cp.open_backend().length(lines, (2, 1.5, 3)), 14.)
        self.assertEqual(cp.length(lines[:0], (2, 1.5, 3)), 0.)
        tri = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
        self.assertEqual(cp.surface_area(tri, (2, 3, 5)), 3.)
        self.assertEqual(cp.surface_area(np.stack([tri, tri]), (2, 3, 5)), 6.)
        self.assertEqual(cp.surface_area(np.empty((0, 3, 3)), (1, 1, 1)), 0.)

    def test_byte_bool_packed(self):
        mask = np.array([[[1, 0, 2, 255]]], dtype=np.uint8)
        words = np.array([[[13]]], dtype=np.uint64)
        for src in (mask, mask != 0, cp.PackedMask(words, 4)):
            self.assertEqual(cp.volume(src, (2, 3, 5)), 90.)
        words[...] = 31
        with self.assertRaises(ValueError):
            cp.volume(cp.PackedMask(words, 4), (1, 1, 1))

    def test_invalid(self):
        for fn, a, spacing in (
            (cp.length, np.ones((2, 3)), (1, 2)),
            (cp.length, np.ones((2, 2)).T, (1, 2)),
            (cp.surface_area, np.ones((3, 3), dtype=np.float32), (1, 1, 1)),
            (cp.surface_area, np.ones((3, 3)), (1, np.nan, 1)),
            (cp.volume, np.zeros((2, 2), dtype=bool), (1, 1, 1)),
            (cp.volume, np.zeros((2, 2, 2), dtype=bool), (1, 0, 1)),
            (cp.volume, np.zeros((1, 1, 1), dtype=np.uint64), (1, 1, 1)),
        ):
            with self.assertRaises(ValueError):
                fn(a, spacing)
