"""Whole-array filter contracts. No reference packages needed."""

import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import chunkprocessing as cp
import numpy as np

DATA = json.loads(
    (
        Path(__file__).resolve().parents[2] / "tests/fixtures/array-filters.json"
    ).read_text()
)
TYPES = ("u1", "i1", "u2", "i2", "u4", "i4", "f4", "f8")
MODES = ("reflect", "nearest", "constant", "mirror", "periodic")


class TestFilters(unittest.TestCase):
    def test_even_and_singleton(self):
        for dtype in TYPES:
            a = np.array(DATA["cube"], dtype).reshape(2, 2, 2)
            a.flags.writeable = False
            plan = cp.median_plan(dtype, 2, boundary="reflect")
            self.assertEqual(plan.workspace(a.shape), 8)
            storage = np.full(10, 42, dtype)
            out = storage[1:-1].reshape(a.shape)
            work = storage.copy()
            with self.assertRaises(ValueError):
                plan.apply_into(a, out, work[:7])
            self.assertTrue((storage == 42).all())
            self.assertIs(plan.apply_into(a, out, work), out)
            np.testing.assert_array_equal(out.ravel(), DATA["median2"])
            np.testing.assert_array_equal(a.ravel(), DATA["cube"])
            self.assertTrue((work[8:] == 42).all() and (storage[[0, -1]] == 42).all())
            a = np.array([4, 7, 9], dtype).reshape(1, 1, 3)
            out = np.empty_like(a)
            cp.median_plan(dtype, 3, boundary="constant").apply_into(a, out)
            np.testing.assert_array_equal(
                out.ravel(), DATA["constant_singleton_median"]
            )
            one = a[:, :, 1:2]
            cp.median_plan(dtype, 2, boundary="reflect").apply_into(one, out[:, :, 1:2])
            self.assertEqual(out[0, 0, 1], 7)

    def test_masks_and_footprint_ownership(self):
        a = np.array([[0, 201, 0, 1]], "u1").view(bool)
        b = np.empty_like(a)
        fp = np.array([[True, True]])
        plan = cp.median_plan(bool, footprint=fp)
        fp[:] = False
        plan.apply_into(a, b)
        np.testing.assert_array_equal(b.view("u1"), [[0, 1, 1, 1]])
        for op in ("maximum", "dilation", "minimum", "erosion", "opening", "closing"):
            cp.grey_plan(op, bool, size=(1, 2)).apply_into(a, b)
            self.assertTrue((b.view("u1") <= 1).all())

    def test_morphology(self):
        a = np.array([[2, 8, 1, 6]], "i2")
        # Erosion sees the previous sample and self. Dilation sees self and next.
        for op, expected in {
            "minimum": [2, 2, 1, 1],
            "maximum": [2, 8, 8, 6],
            "dilation": [8, 8, 6, 6],
            "opening": [2, 2, 1, 1],
            "closing": [8, 8, 6, 6],
            "white_tophat": [0, 6, 0, 5],
            "black_tophat": [6, 0, 5, 0],
        }.items():
            p = cp.grey_plan(op, a.dtype, boundary="reflect", size=(1, 2))
            out = np.empty_like(a)
            self.assertIs(p.apply_into(a, out), out)
            np.testing.assert_array_equal(out, [expected])
        a = np.array([[127, -128]], "i1")
        cp.grey_plan("white_tophat", a.dtype, boundary="reflect", size=3).apply_into(
            a, out := np.empty_like(a)
        )
        np.testing.assert_array_equal(out, [[-1, 0]])

    def test_total_order_and_shifted_origin(self):
        for dtype in ("f4", "f8"):
            src = np.array([[0.0, -0.0, np.inf, np.nan, -np.inf]], dtype)
            out = np.empty_like(src)
            cp.grey_plan("minimum", dtype, size=(1, 2), origin=(0, -1)).apply_into(
                src, out
            )
            self.assertTrue(np.signbit(out[0, :2]).all())
            np.testing.assert_array_equal(out, [[-0.0, -0.0, np.inf, -np.inf, -np.inf]])
            cp.grey_plan("maximum", dtype, size=(1, 2), boundary="periodic").apply_into(
                src, out
            )
            np.testing.assert_array_equal(out, [[0.0, 0.0, np.inf, np.nan, np.nan]])
            self.assertFalse(np.signbit(out[0, :2]).any())

    def test_sobel(self):
        for dtype in ("f4", "f8"):
            for rank in (2, 3):
                for axis in range(rank):
                    a = np.indices((3,) * rank)[axis].astype(dtype)
                    out = np.empty_like(a)
                    self.assertIs(cp.sobel_magnitude_into(a, out), out)
                    np.testing.assert_array_equal(
                        out, np.take(DATA[f"sobel{rank}"], a.astype(int))
                    )
                a = np.full((1,) * rank, -3, dtype)
                self.assertEqual(cp.sobel_magnitude_into(a, np.empty_like(a)).item(), 0)
                a = np.array([[0, np.finfo(dtype).max]], dtype)
                self.assertTrue(
                    np.isinf(cp.sobel_magnitude_into(a, np.empty_like(a))).all()
                )

    def test_gaussian(self):
        # A three-tap normalized kernel [1/4, 1/2, 1/4] on the last axis.
        sigma = float(1 / np.sqrt(2 * np.log(2)))
        line = np.array([[0.0, 4.0, 12.0]])
        for mode, expected in {
            "reflect": [1.0, 5.0, 10.0],
            "nearest": [1.0, 5.0, 10.0],
            "mirror": [2.0, 5.0, 8.0],
            "periodic": [4.0, 5.0, 7.0],
            "constant": [3.0, 5.0, 9.0],
        }.items():
            result = cp.gaussian_into(
                line, (0, sigma), np.empty_like(line), boundary=mode, radius=1, cval=8
            )
            np.testing.assert_allclose(result, [expected], rtol=0, atol=1e-14)

        for dtype in TYPES:
            src = np.arange(30, dtype=dtype).reshape(2, 3, 5)
            for mode in MODES:
                kw = {"boundary": mode, "cval": 17, "radius": (3, 5, 2)}
                out = np.empty_like(src)
                old = src
                for sigma in ((1, 0, 0), (0, 1.1, 0), (0, 0, 1.2)):
                    old = cp.gaussian_into(old, sigma, np.empty_like(src), **kw)
                self.assertIs(cp.gaussian_into(src, (1, 1.1, 1.2), out, **kw), out)
                np.testing.assert_array_equal(old, out)
                two = cp.gaussian_into(src[0], 1, np.empty_like(src[0]), boundary=mode)
                three = cp.gaussian_into(src[:1], (0, 1, 1), out[:1], boundary=mode)
                np.testing.assert_array_equal(two, three[0])

    def test_invalid_before_write(self):
        a = np.arange(24, dtype="f4").reshape(2, 3, 4)
        b = np.full_like(a, 42)
        for kw in (
            {"size": 0},
            {"size": 2, "origin": 1},
            {"size": 2, "boundary": "bad"},
            {"footprint": np.zeros((2, 2), bool)},
            {"size": 1, "footprint": a},
            {"size": 2, "cval": -1},
            {"size": 1, "origin": (0, 0, 0, 0)},
        ):
            with self.assertRaises(ValueError):
                cp.median_plan("u1", **kw).workspace(a.shape)
        p = cp.median_plan("f4", 2)
        for call in (
            lambda: p.apply_into(a, a),
            lambda: p.apply_into(a, b, a.ravel()),
            lambda: p.apply_into(a, b, b.ravel()),
            lambda: p.apply_into(a[:, :, ::-1], b),
            lambda: cp.gaussian_into(a, 1, b, boundary="periodic", scratch=b.ravel()[:23]),
            lambda: cp.gaussian_into(a, 1, b, boundary="constant", scratch=b.ravel()),
            lambda: cp.sobel_magnitude_into(a, a),
            lambda: cp.sobel_magnitude_into(a, b, a.ravel()),
            lambda: cp.sobel_magnitude_into(a.astype("i4"), b),
        ):
            with self.assertRaises(ValueError):
                call()
        self.assertTrue((b == 42).all())
        np.testing.assert_array_equal(a.ravel(), np.arange(24))
        # Int16 now promotes to Float32. This ramp wraps every squared sum negative.
        self.assertIs(cp.sobel_magnitude_into(a.astype("i2"), b), b)
        self.assertTrue(np.isnan(b).all())

    def test_shallow_cache(self):
        for shape in ((1, 200, 17), (2, 200, 17), (2, 17)):
            a = np.full(shape, 9, "u1")
            out = np.zeros_like(a)
            plan = cp.grey_plan("closing", a.dtype, boundary="reflect", size=3)
            n = plan.workspace(shape)
            self.assertLess(n, a.size)
            with self.assertRaises(ValueError):
                plan.apply_into(a, out, np.empty(n - 1, a.dtype))
            self.assertFalse(out.any())
            np.testing.assert_array_equal(plan.apply_into(a, out), a)

    def test_threaded_plan(self):
        p = cp.grey_plan("opening", "u2", size=3)

        def run(n):
            a = np.full((n, 7, 9), n, "u2")
            self.assertEqual(p.workspace(a.shape), 3 * 7 * 9)
            np.testing.assert_array_equal(p.apply_into(a, np.empty_like(a)), a)

        with ThreadPoolExecutor(3) as pool:
            list(pool.map(run, [5, 6, 7, 11, 101]))


if __name__ == "__main__":
    unittest.main()
