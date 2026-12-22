"""Run with the installed wheel and Python -I, outside the source tree."""

import os
import sys
import unittest
from importlib.metadata import distribution
from pathlib import Path

import chunkprocessing as cp
import numpy as np


class Installed(unittest.TestCase):
    def test_package(self):
        dist = distribution("chunkprocessing")
        self.assertEqual(cp.__version__, dist.version)
        package = Path(cp.__file__).resolve()
        self.assertTrue(package.is_relative_to(Path(sys.prefix).resolve()))
        self.assertEqual(
            package, dist.locate_file("chunkprocessing/__init__.py").resolve()
        )
        self.assertNotIn("CHUNKPROCESSING_LIB", os.environ)
        self.assertFalse(
            any(name.startswith("chunkprocessing_") for name in sys.modules)
        )
        self.assertEqual(Path(cp._library()._name).parent, package.parent)

    def test_maximum(self):
        src = np.zeros((3, 5, 7), dtype=np.uint16)
        src[1, 2, 3] = 100
        expected = np.zeros_like(src)
        expected[:, 1:4, 2:5] = 100
        before = src.copy()
        dst = np.full_like(src, 123)
        self.assertIs(cp.maximum_into(src, dst), dst)
        np.testing.assert_array_equal(src, before)
        np.testing.assert_array_equal(dst, expected)


if __name__ == "__main__":
    unittest.main()
