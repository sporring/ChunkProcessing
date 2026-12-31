"""Small independent qim3d compatibility cases, no SciPy dependency."""

import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

import _native
import chunkprocessing as cp
import numpy as np

CASE = json.loads(
    (Path(__file__).resolve().parents[2] / "tests/fixtures/exterior-weights.json").read_text()
)


class Extensions(unittest.TestCase):
    def test_matched_adapter(self):
        path = os.environ["CHUNKPROCESSING_LIB"]
        lib = _native.load_matched(path)
        self.assertIsNotNone(lib)
        self.assertIsNone(_native.load_matched(None))

        class Incomplete:
            def __getattr__(self, name):
                if name == "cp_v1_spline_f32":
                    raise AttributeError(name)
                return getattr(lib, name)

        with patch.object(_native.c, "CDLL", return_value=Incomplete()):
            self.assertIsNone(_native.load_matched("missing-spline"))
        with patch.object(_native.c, "CDLL") as dll:
            dll.return_value.cp_v1_abi.return_value = 1
            self.assertIsNone(_native.load_matched("wrong-abi"))
        a = np.arange(12, dtype="f4").reshape((3, 4))
        out = np.zeros_like(a)
        self.assertIs(_native.gaussian_derivative_into(lib, a, 0, out, order=(1, 2)), out)
        np.testing.assert_array_equal(out, a)

    def test_spline(self):
        for t in (np.float32, np.float64):
            a = np.array([[1.0, 3.0]], t)
            a.flags.writeable = False
            for order in (2, 3, 4, 5):
                plan = cp.zoom_plan(a.shape, (1, 3), t, order, prefilter=True)
                self.assertEqual(plan.workspace(), 2)
                out = np.full((1, 3), 19, t)
                w = np.full(4, -2.0, float)
                with self.assertRaises(ValueError):
                    plan.apply_into(a, out, w[:1])
                self.assertTrue((out == 19).all())
                self.assertIs(plan.apply_into(a, out, w[1:]), out)
                np.testing.assert_allclose(out, [[1, 2, 3]], atol=1e-11)
                np.testing.assert_array_equal(w[[0, 3]], [-2, -2])
                coords = np.array([[0.0, 0.0, 0.0], [-0.1, 0.5, 1.1]])
                with self.assertRaises(ValueError):
                    cp.sample_into(
                        a, coords, order, "constant", 7, out[0], prefilter=True, work=coords.ravel()
                    )
                cp.sample_into(a, coords, order, "constant", 7, out[0], prefilter=True)
                np.testing.assert_allclose(out, [[7, 2, 7]], atol=1e-11)
                self.assertEqual(
                    cp.zoom_plan(a.shape, (1, 3), t, order, "nearest", prefilter=True).workspace(),
                    25 * 26,
                )
        # Integer prefiltering became explicit in array revision 2.
        self.assertEqual(cp.zoom_plan((3, 4), (7, 8), np.uint16, 3, prefilter=True).workspace(), 12)
        with self.assertRaises(ValueError):
            cp.zoom_plan((3, 4), (7, 8), np.bool_, 3, prefilter=True)

    def test_exterior(self):
        a = np.random.default_rng(42).integers(0, 65536, CASE["shape"], dtype="u2")
        a.flags.writeable = False
        c = np.array(CASE["coordinates"]).T.copy()
        c.flags.writeable = False
        out = np.zeros(2, a.dtype)
        self.assertIs(cp.sample_into(a, c, 1, "nearest", 0, out), out)
        np.testing.assert_array_equal(out, CASE["expected"])
        np.testing.assert_array_equal(c.T, CASE["coordinates"])
        plan = cp.affine_plan(
            a.shape, (1, 1, 1), a.dtype, np.zeros((3, 3)), c[:, 0], boundary="nearest"
        )
        self.assertEqual(plan.apply_into(a, out[:1].reshape(1, 1, 1)).item(), CASE["expected"])
        extreme = np.full((3, 2), np.finfo(float).max)
        extreme[:, 0] *= -1
        cp.sample_into(a, extreme, 1, "nearest", 0, out)
        np.testing.assert_array_equal(out, [a.flat[0], a.flat[-1]])

    def test_shear(self):
        a = np.random.default_rng(42).integers(0, 65536, CASE["shape"], dtype="u2")
        plan = cp.shear_plan(a.shape, a.dtype, CASE["shifts"])
        out = np.empty_like(a)
        self.assertIs(plan.apply_into(a, out), out)
        self.assertEqual(out[tuple(CASE["index"])], CASE["expected"])
        with self.assertRaises(ValueError):
            plan.apply_into(a, a)
        with self.assertRaises(ValueError):
            cp.shear_plan(a.shape, a.dtype, np.eye(3, dtype=int))
        a = np.arange(6, dtype=np.int8).reshape(1, 2, 3)
        cp.shear_plan(a.shape, a.dtype, [[0, 0, 0], [0, 0, 0], [1, 0, 0]], 0).apply_into(
            a, out := np.empty_like(a)
        )
        np.testing.assert_array_equal(out, [[[0, 0, 1], [3, 3, 4]]])

    def test_shear_uses_affine_rounding(self):
        # At (0,3,3) the source is (1/10, 23/4, 13/5), with Y clamped.
        # The four numerators below sum to 25882.5 after division by 50.
        a = np.zeros((3, 6, 9), dtype=np.uint16)
        a[:2, 5, 2:4] = [[30799, 21077], [42699, 28422]]
        shifts = [[0, 3, 2], [-3, 0, 1], [0, -2, 0]]
        plan = cp.shear_plan(a.shape, a.dtype, shifts)
        actual = np.empty_like(a)
        plan.apply_into(a, actual)
        numerator = 18 * 30799 + 27 * 21077 + 2 * 42699 + 3 * 28422
        self.assertEqual(actual[0, 3, 3], (numerator + 25) // 50)
        self.assertEqual(plan.workspace(), 0)
        interleaved = np.stack([a, np.full_like(a, 123)], axis=-1)
        matrix = [[1, 1.2, 0.5], [-3, 1, 0.25], [0, -0.8, 1]]
        for order in (0, 1):
            affine = cp.affine_plan(
                a.shape, a.shape, a.dtype, matrix, [-5, 2, 2], order, boundary="nearest"
            )
            expected = affine.apply_into(a, np.empty_like(a))
            plan = cp.shear_plan(a.shape, a.dtype, shifts, order)
            for src in (a, interleaved[..., 0]):
                np.testing.assert_array_equal(plan.apply_into(src, actual), expected)
        np.testing.assert_array_equal(interleaved[..., 1], 123)

    def test_float_bounds(self):
        for t in (np.float32, np.float64):
            a = np.array([np.nan, np.inf, -np.inf, -0.0, 3, -5], t)
            a.flags.writeable = False
            self.assertEqual(cp.float_bounds(a), (-5, 3, True, True))
            lo, hi, bad, neg = cp.float_bounds(a[:3])
            self.assertTrue(np.isnan(lo) and np.isnan(hi) and bad and not neg)
            self.assertEqual(
                cp.float_bounds(np.array([0, np.finfo(t).max], t)),
                (0, np.finfo(t).max, False, False),
            )
            with self.assertRaises(ValueError):
                cp.float_bounds(a[:0])

    def test_float_flags_in_blocks_and_tail(self):
        for t in (np.float32, np.float64):
            samples = np.linspace(-10.0, 10.0, 65, dtype=t)
            samples[16:32] = np.nan
            samples[35] = -0.0
            samples[-1] = np.inf
            self.assertEqual(cp.float_bounds(samples), (-10.0, 9.6875, True, True))
            samples.fill(-np.inf)
            lo, hi, bad, neg = cp.float_bounds(samples)
            self.assertTrue(np.isnan(lo) and np.isnan(hi) and bad and not neg)
            for x in (np.nan, -0.0, np.inf, -np.inf):
                for i in (0, 15, 32, 64):
                    samples.fill(1)
                    samples[i] = x
                    self.assertEqual(
                        cp.float_bounds(samples), (0 if x == 0 else 1, 1, x != 0, x == 0)
                    )

    def test_structured_cache_and_snapshot(self):
        a = np.arange(3 * 5 * 131, dtype="f4").reshape(3, 5, 131)
        a.flags.writeable = False
        f = np.array([[False, True, False], [True, False, True]])
        h = np.array([[0.0, 2.0, 0.0], [1.0, 0.0, -3.0]])
        plan = cp.grey_plan("opening", a.dtype, structure=h, footprint=f, axes=(0, 2), boundary="periodic")
        h.fill(0)
        f.fill(False)

        def shifted(src, z, x):
            return np.roll(src, (-z, -x), axis=(0, 2))

        first = np.minimum.reduce(
            [shifted(a, -1, 0) - 2, shifted(a, 0, -1) - 1, shifted(a, 0, 1) + 3]
        )
        ref = np.maximum.reduce(
            [shifted(first, 1, 0) + 2, shifted(first, 0, 1) + 1, shifted(first, 0, -1) - 3]
        )
        size = plan.workspace(a.shape)
        self.assertEqual(size, 3 * 131)
        work = np.full(size + 2, -123.0, a.dtype)
        out = np.zeros_like(a)
        with self.assertRaises(ValueError):
            plan.apply_into(a, out, work[: size - 1])
        self.assertFalse(out.any())
        self.assertIs(plan.apply_into(a, out, work[1:]), out)
        np.testing.assert_array_equal(out, ref)
        np.testing.assert_array_equal(work[[0, -1]], [-123.0, -123.0])

    def test_spline_borrows_and_guards(self):
        a = np.arange(12, dtype="f8").reshape(3, 4)
        plan = cp.rotate_plan(a.shape, a.dtype, 90, order=5, prefilter=True)
        out = np.full((4, 3), -10.0, a.dtype)
        for scratch in (a.ravel(), out.ravel(), np.zeros(12, "f4")):
            with self.assertRaises(ValueError):
                plan.apply_into(a, out, scratch)
            self.assertTrue((out == -10.0).all())
        np.testing.assert_allclose(plan.apply_into(a, out), np.rot90(a), atol=1e-12)
        a.flags.writeable = False
        scratch = np.full(12, 9.0)
        with self.assertRaises(ValueError):
            cp.sample_into(
                a,
                np.array([[np.inf], [1.0]]),
                4,
                "constant",
                0,
                out.ravel()[:1],
                prefilter=True,
                work=scratch,
            )
        self.assertTrue((scratch == 9.0).all())

    def test_derivatives(self):
        for t in (np.float32, np.float64):
            a = np.zeros((5, 7), t)
            a[2, 3] = 1
            out = np.full_like(a, -7.0)
            with self.assertRaises(ValueError):
                cp.gaussian_derivative_into(a, 1, out, order=(1, 1), scratch=np.empty(6, t))
            self.assertTrue((out == -7.0).all())
            self.assertIs(cp.gaussian_derivative_into(a, 1, out, order=(1, 1), radius=1), out)
            tap = np.exp(-0.5) / (1 + 2 * np.exp(-0.5))
            np.testing.assert_allclose(
                out[1:4, 2:5], np.outer([tap, 0, -tap], [tap, 0, -tap]), atol=1e-7
            )
            cp.gaussian_derivative_into(a, 1, out, axes=(-1,), order=2, radius=1)
            self.assertAlmostEqual(float(out[2, 3]), -1 / (1 + 2 * np.exp(-0.5)), places=6)
            with self.assertRaises(ValueError):
                cp.gaussian_derivative_into(a, 1, a, order=(1, 1))

    def test_nonflat(self):
        a = np.array([[0, 5, 4, 50]], np.uint8)
        f = np.array([[3.0, 1.0, -10.0]])
        for kind, ref in [("erosion", [253, 253, 2, 1]), ("dilation", [8, 7, 53, 53])]:
            plan = cp.grey_plan(kind, a.dtype, boundary="reflect", structure=f)
            dst = np.full(6, 17, a.dtype)
            out = dst[1:-1].reshape(a.shape)
            self.assertIs(plan.apply_into(a, out), out)
            np.testing.assert_array_equal(dst, [17, *ref, 17])
        with self.assertRaises(ValueError):
            cp.grey_plan("erosion", a.dtype, boundary="reflect", structure=f / 2)
        with self.assertRaises(ValueError):
            cp.grey_plan("opening", a.dtype, boundary="reflect", structure=f).apply_into(a, a)


if __name__ == "__main__":
    unittest.main()
