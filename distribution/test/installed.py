"""Run with the installed wheel and Python -I, outside the source tree."""

import os
import sys
import unittest
from importlib.metadata import distribution
from pathlib import Path
from unittest.mock import patch

import chunkprocessing as cp
import numpy as np


class Installed(unittest.TestCase):
    def test_package(self):
        dist = distribution("chunkprocessing")
        self.assertEqual(cp.__version__, dist.version)
        self.assertEqual(cp.API_REVISION, 10)
        self.assertEqual(cp._library().cp_v1_abi(), 3)
        self.assertGreaterEqual(cp._library().cp_v1_api_revision(), cp.API_REVISION)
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

    def test_select_after_bundled_success(self):
        bundled = cp.open_backend()
        src = np.arange(6, dtype=np.uint16).reshape(1, 2, 3)
        out = np.full_like(src, 99)
        with patch.dict(os.environ, CHUNKPROCESSING_LIB=""):
            with self.assertRaises(cp.BackendUnavailableError):
                cp.open_backend().maximum_into(src, out)
            np.testing.assert_array_equal(out, 99)
            self.assertIs(cp.open_backend(cp._library()._name), bundled)
            self.assertIs(bundled.maximum_into(src, out), out)
            np.testing.assert_array_equal(out, [[[4, 5, 5], [4, 5, 5]]])
        self.assertIs(cp.open_backend(), bundled)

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
