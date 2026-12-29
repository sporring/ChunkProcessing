"""Opt-in finite-data comparisons for dense scalar operations. No client imports."""

import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "bindings/python"))
import chunkprocessing as cp


def check():
    rng = np.random.default_rng(42)
    checked = 0
    for dtype in ("u1", "i1", "u2", "i2", "u4", "i4", "f4", "f8"):
        for shape in [(1, 1, 5), (3, 5, 7), (4, 3, 135)]:
            if dtype.startswith("f"):
                x = rng.uniform(-5, 5, shape).astype(dtype)
            else:
                x = rng.integers(0 if dtype.startswith("u") else -60, 65, shape, dtype=dtype)
            x.flags.writeable = False
            out = np.empty_like(x)
            mask = np.empty_like(x, dtype=bool)
            np.testing.assert_array_equal(cp.threshold_into(x, 3, mask), x > 3, strict=True)
            np.testing.assert_array_equal(
                cp.minimum_into(x, out), ndimage.minimum_filter(x, 3), strict=True
            )
            np.testing.assert_array_equal(
                cp.maximum_into(x, out), ndimage.maximum_filter(x, 3), strict=True
            )
            size = tuple(1 if n == 1 else 3 for n in shape)
            np.testing.assert_array_equal(
                cp.median_into(x, 1, out, boundary="reflect"),
                ndimage.median_filter(x, size),
                strict=True,
            )
            np.testing.assert_array_equal(
                cp.median_into(x, 1, out),
                ndimage.median_filter(x, size, mode="constant", cval=0),
                strict=True,
            )
            larger = np.empty(tuple(2 * n for n in shape), dtype=dtype)
            np.testing.assert_array_equal(
                cp.resize_into(x, larger, mode="nearest"), ndimage.zoom(x, 2, order=0), strict=True
            )
            sigma = (0.6, 1.25, 1.0)
            cp.gaussian_into(x, sigma, out)
            expected = ndimage.gaussian_filter(x, sigma)
            if dtype.startswith("f"):
                tol = 1e-6 if dtype == "f4" else 1e-14
                np.testing.assert_allclose(out, expected, rtol=tol, atol=tol)
            else:
                np.testing.assert_array_equal(out, expected, strict=True)
            weights = rng.integers(-4, 5, (3, 3, 3)).astype("f8" if dtype == "f8" else "f4") / 8
            for operation, oracle in (
                (cp.correlate_into, ndimage.correlate),
                (cp.convolve_into, ndimage.convolve),
            ):
                operation(x, weights, out)
                expected = oracle(x, weights, output=np.float64, mode="constant")
                if dtype.startswith("f"):
                    tol = 3e-6 if dtype == "f4" else 1e-14
                    np.testing.assert_allclose(out, expected, rtol=tol, atol=tol)
                else:
                    info = np.iinfo(dtype)
                    np.testing.assert_array_equal(
                        out, np.clip(np.rint(expected), info.min, info.max).astype(dtype), strict=True
                    )
            checked += 9
    print(f"{checked} scalar comparisons passed across eight numeric types")


if __name__ == "__main__":
    check()
