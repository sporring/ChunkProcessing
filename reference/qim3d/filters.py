"""Opt-in public qim3d filter checks and an independent SciPy correlation check."""

import json
from importlib.metadata import version
from itertools import product
from pathlib import Path
import unittest

import numpy as np
from scipy import ndimage
from qim3d import filters
from qim3d import operations


FIXTURES = Path(__file__).resolve().parents[2] / "tests" / "fixtures"


def cases(name):
    return json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))


def volume(case, key):
    return np.array(case[key], dtype=case["dtype"]).reshape(case["shape_zyx"])


def maximum_arrays(case):
    shape = case["shape_zyx"]
    if "impulse_zyx" in case:
        source = np.zeros(shape, dtype=np.uint16)
        source[tuple(case["impulse_zyx"])] = case["value"]
        expected = np.zeros_like(source)
        lo, hi = case["expected_box_zyx"]
        expected[tuple(map(slice, lo, hi))] = case["value"]
    else:
        source = np.array(case["input"], dtype=np.uint16).reshape(shape)
        expected = np.array(case["expected"], dtype=np.uint16).reshape(shape)
    return source, expected


def check(actual, expected):
    if expected.dtype == np.float32:
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6, strict=True)
    else:
        np.testing.assert_array_equal(actual, expected, strict=True)


def check_slabs(apply, source, expected, axis, radius, block):
    """Use real neighbors on each side and crop to the requested output."""
    length = source.shape[axis]
    for start in range(0, length, block):
        stop = min(start + block, length)
        lo, hi = max(0, start - radius), min(length, stop + radius)
        index = (slice(None),) * axis
        result = apply(source[index + (slice(lo, hi),)])
        valid = index + (slice(start - lo, stop - lo),)
        check(result[valid], expected[index + (slice(start, stop),)])


class FilterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if version("qim3d") != "1.7.0":
            raise RuntimeError("The reference version is qim3d 1.7.0")

    def check_calls(self, function, constructor, source, expected, **kwargs):
        original = source.copy()
        check(function(source, **kwargs), expected)
        check(constructor(**kwargs)(source), expected)
        dest = np.empty_like(source)
        self.assertIs(function(source, output=dest, **kwargs), dest)
        check(dest, expected)
        check(source, original)

    def test_gaussian(self):
        for case in cases("gaussian-3d"):
            with self.subTest(case=case["id"]):
                source = volume(case, "input")
                expected = volume(case, "qim3d")
                sigma = case["sigma_zyx"]
                radius = case["radius_zyx"]
                if radius is None:
                    self.assertEqual(sigma, [sigma[0]] * 3)
                    kwargs = dict(sigma=sigma[0])
                    radius = [int(4 * s + 0.5) for s in sigma]
                else:
                    kwargs = dict(sigma=sigma, radius=radius)
                self.check_calls(filters.gaussian, filters.Gaussian, source, expected, **kwargs)
                result = source
                for axis in range(3):
                    result = ndimage.gaussian_filter1d(
                        result, sigma[axis], axis=axis, radius=radius[axis], mode="reflect"
                    )
                check(result, expected)
                for axis in range(3):
                    check_slabs(
                        lambda a: filters.gaussian(a, **kwargs), source, expected,
                        axis, radius=radius[axis], block=2,
                    )

    def test_gaussian_skipped_axes(self):
        bits = np.array([0x80000000, 0x7FC12345, 0, 0x3F800000], dtype=np.uint32)
        source = bits.view(np.float32).reshape(1, 2, 2)
        original = bits.copy()
        for sigma in (0.0, 1e-15):
            result = filters.gaussian(source, sigma=sigma)
            self.assertFalse(np.shares_memory(source, result))
            check(result.view(np.uint32).ravel(), original)
            dest = np.empty_like(source)
            self.assertIs(filters.gaussian(source, sigma=sigma, output=dest), dest)
            check(dest.view(np.uint32).ravel(), original)
            check(bits, original)
        ramp = np.arange(60, dtype=np.uint16).reshape(3, 5, 4)
        expected = ndimage.gaussian_filter1d(ramp, 1, axis=1)
        check(filters.gaussian(ramp, sigma=(0, 1, 0)), expected)

    def test_gaussian_singletons(self):
        for case in cases("gaussian-singletons"):
            for value, expected in zip([1, 7, 255, 65535], case["expected"], strict=True):
                source = np.full((1, 1, 1), value, dtype=np.uint16)
                check(filters.gaussian(source, sigma=case["sigma"]), np.full_like(source, expected))

    def test_gaussian_seam(self):
        # A radius-one impulse straddles the boundary between two three-plane slabs.
        source = np.zeros((7, 1, 1), dtype=np.float32)
        source[3, 0, 0] = 1
        expected = np.zeros_like(source)
        weight = np.exp(-0.5)
        expected[2:5, 0, 0] = np.array([weight, 1, weight]) / (1 + 2 * weight)

        def apply(a):
            return filters.gaussian(a, sigma=1, radius=1)

        check(apply(source), expected)
        for block in (1, 3):
            check_slabs(apply, source, expected, axis=0, radius=1, block=block)

    def test_maximum(self):
        for case in cases("maximum"):
            with self.subTest(case=case["id"]):
                source, expected = maximum_arrays(case)
                self.check_calls(filters.maximum, filters.Maximum, source, expected, size=3)
                for axis, block in enumerate((2, 2, 3)):
                    check_slabs(
                        lambda a: filters.maximum(a, size=3), source, expected,
                        axis, radius=1, block=block,
                    )

    def test_maximum_axes(self):
        frames = np.array([3, 8], dtype=np.uint16).reshape(2, 1, 1, 1)
        check(filters.maximum(frames, size=3), np.full_like(frames, 8))
        check(filters.maximum(frames, size=(1, 3, 3, 3)), frames)

    def test_maximum_grid(self):
        # A dense reference for each output cell. NumPy slices share one owner.
        case = next(c for c in cases("maximum") if c["id"] == "seam")
        shape = case["shape_zyx"]
        cell = case["cell_shape_zyx"]
        source, expected = maximum_arrays(case)

        starts = [range(0, n, s) for n, s in zip(shape, cell)]
        for origin in product(*starts):
            with self.subTest(origin=origin):
                end = [min(n, a + s) for n, a, s in zip(shape, origin, cell)]
                low = [max(0, a - 1) for a in origin]
                high = [min(n, b + 1) for n, b in zip(shape, end)]
                window = source[tuple(map(slice, low, high))]
                valid = tuple(slice(a - offset, b - offset) for a, b, offset in zip(origin, end, low))
                result = filters.maximum(window, size=3)
                check(result[valid], expected[tuple(map(slice, origin, end))])

    def test_validation(self):
        source = np.zeros((1, 1, 1), dtype=np.uint16)
        with self.assertRaises(RuntimeError):
            filters.maximum(source)
        with self.assertRaises(ValueError):
            filters.Maximum()
        with self.assertRaises(ValueError):
            filters.gaussian(source, sigma=1, radius=-1)

    def test_client_differences(self):
        levels = np.array([0, 0, 0, 10, 10, 10], dtype=np.uint16).reshape(1, 1, 6)
        self.assertEqual(operations.threshold(levels, method="OTSU"), 0.0)
        with self.assertRaises(ValueError):
            operations.threshold(np.full_like(levels, 7))
        singleton = np.full((1, 1, 1), 7, dtype=np.uint8)
        check(filters.median(singleton, size=3), singleton)
        ramp = np.broadcast_to(np.arange(5, dtype=np.float32), (5, 5, 5)).copy()
        self.assertEqual(filters.sobel(ramp)[2, 2, 2], 32.0)
        line = np.array([[[1, 0, 2]]], dtype=np.uint8)
        check(operations.trim(line), np.array([[[1, 2]]], dtype=np.uint8))

    def test_stack_convolution_oracle(self):
        # qim3d has no corresponding dense public call. These cases are dyadic.
        for case in cases("convolution-3d"):
            with self.subTest(case=case["id"]):
                source = volume(case, "input")
                kernel = np.array(case["weights"]).reshape(case["kernel_shape_zyx"])
                for op, key in [(ndimage.correlate, "expected"), (ndimage.convolve, "convolution")]:
                    result = op(source, kernel, output=np.float64, mode="constant", cval=0)
                    if source.dtype == np.uint16:
                        result = np.clip(np.rint(result), 0, 65535)
                    np.testing.assert_array_equal(
                        result.astype(source.dtype), volume(case, key), strict=True
                    )


if __name__ == "__main__":
    unittest.main()
