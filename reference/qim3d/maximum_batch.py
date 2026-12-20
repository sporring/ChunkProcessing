"""Opt-in SciPy oracles for the full-volume Python calls."""

import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "bindings/python"))
import chunkprocessing as cp


def check():
    rng = np.random.default_rng(42)
    for i in range(150):
        shape = tuple(map(int, rng.integers(1, (20, 32, 70))))
        src = rng.integers(65536, size=shape, dtype="u2")
        src.flags.writeable = False
        out = np.empty_like(src)
        for func, oracle in [
            (cp.maximum_u16_into, ndimage.maximum_filter),
            (cp.minimum_u16_into, ndimage.minimum_filter),
        ]:
            func(src, out)
            np.testing.assert_array_equal(out, oracle(src, size=3), strict=True)
        if i < 24:
            sigma = (0.0, 1.0, 0.0) if i % 2 else (1.0, 1.5, 0.6)
            cp.gaussian_zyx_into(src, sigma, out)
            np.testing.assert_array_equal(out, ndimage.gaussian_filter(src, sigma), strict=True)
    for shape in [(1, 1, 1), (1, 1, 5), (1, 4, 5), (3, 1, 5), (3, 4, 1), (3, 4, 5)]:
        src = rng.integers(65536, size=shape, dtype="u2")
        out = np.empty_like(src)
        for radius in (1, 2, 4):
            support = tuple(1 if n == 1 else 2 * radius + 1 for n in shape)
            for mode, scipy_mode in [("reflect", "reflect"), ("zero", "constant")]:
                cp.median_into(src, radius, out, mode=mode)
                expected = ndimage.median_filter(src, size=support, mode=scipy_mode)
                np.testing.assert_array_equal(out, expected, strict=True)
        a = src.astype("f4")
        dest = np.empty(tuple(3 * n for n in shape), dtype="f4")
        for order, mode in enumerate(("nearest", "linear")):
            cp.resize_into(a, dest, mode=mode)
            np.testing.assert_allclose(dest, ndimage.zoom(a, 3, order=order), rtol=1e-6, atol=1e-6)
    print("300 extrema, 24 Gaussian, 36 median and 12 resize comparisons passed")


if __name__ == "__main__":
    check()
