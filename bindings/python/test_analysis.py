"""Whole-volume analysis tests with independent NumPy oracles."""

import json
import unittest
from pathlib import Path

import chunkprocessing as cp
import numpy as np

DATA = json.loads(
    (Path(__file__).resolve().parents[2] / "tests/fixtures/array-analysis.json").read_text()
)


def integer_sobel(src):
    # Explicit typed stores between passes and before sqrt.
    squares = []
    for axis in range(src.ndim):
        current = src
        for i in [axis] + [j for j in range(src.ndim) if j != axis]:
            j = np.arange(src.shape[i])
            lo = current.take(np.maximum(j - 1, 0), i)
            hi = current.take(np.minimum(j + 1, len(j) - 1), i)
            current = hi - lo if i == axis else lo + current + current + hi
        squares.append(current**2)
    with np.errstate(invalid="ignore"):
        return np.sqrt(sum(squares))


class Analysis(unittest.TestCase):
    def test_integer_sobel(self):
        rng = np.random.default_rng(42)
        for t in ("i1", "u1", "i2", "u2", "i4", "u4"):
            for shape in [(1, 1), (3, 7), (1, 4, 1), (4, 5, 7)]:
                info = np.iinfo(t)
                a = rng.integers(info.min, info.max, shape, dtype=t, endpoint=True)
                b = integer_sobel(a)
                out = np.empty_like(b)
                self.assertIs(cp.sobel_magnitude_into(a, out), out)
                np.testing.assert_array_equal(out, b)
                with self.assertRaises(ValueError):
                    cp.sobel_magnitude_into(a, np.empty_like(a))
        a = np.array([DATA["sobel_u8_line"]], "u1")
        np.testing.assert_array_equal(
            cp.sobel_magnitude_into(a, np.empty(a.shape, "f2")), [DATA["sobel_u8_magnitude"]]
        )

    def test_integer_sobel_directional_policies(self):
        for t, line in [
            ("u4", [865305067, 404488629]),
            ("i4", [113726348, 2042782445]),
            ("u4", [10, 0]),
            ("i2", [10, 0]),
        ]:
            src = np.array(line, t).reshape(2, 1)
            out = np.full(src.shape, -1, dtype=f"f{2 * src.itemsize}")
            with self.assertRaisesRegex(ValueError, "directional"):
                cp.sobel_magnitude_into(src, out, directional="saturate")
            np.testing.assert_array_equal(out, -1)
            cp.sobel_magnitude_into(src, out, directional="wide")
            np.testing.assert_array_equal(out, 4 * abs(line[1] - line[0]))
            cp.sobel_magnitude_into(src, out)
            np.testing.assert_array_equal(out, integer_sobel(src))

    def test_rectangles(self):
        src = np.arange(60, dtype="i2").reshape(3, 4, 5)
        for mode, pad in zip(
            ("reflect", "mirror", "nearest", "constant", "periodic"),
            ("symmetric", "reflect", "edge", "constant", "wrap"),
        ):
            for size, origin in [((5, 4, 6), (1, -1, 0)), ((2, 7, 9), (-1, 0, 2))]:
                for kind in (
                    "minimum",
                    "maximum",
                    "opening",
                    "closing",
                    "white_tophat",
                    "black_tophat",
                ):
                    expected = src
                    for op in {
                        "minimum": "m",
                        "maximum": "M",
                        "opening": "md",
                        "closing": "dm",
                        "white_tophat": "md",
                        "black_tophat": "dm",
                    }[kind]:
                        halo = [(n // 2 + o, n - 1 - n // 2 - o) for n, o in zip(size, origin)]
                        if op == "d":
                            halo = [(r, l) for l, r in halo]
                        padded = np.pad(expected, halo, pad)
                        windows = np.lib.stride_tricks.sliding_window_view(padded, size)
                        expected = (np.min if op == "m" else np.max)(windows, axis=(-1, -2, -3))
                    if kind == "white_tophat":
                        expected = src - expected
                    if kind == "black_tophat":
                        expected = expected - src
                    for kw in [{"size": size}, {"footprint": np.ones(size, bool)}]:
                        p = cp.grey_plan(kind, src.dtype, origin=origin, boundary=mode, **kw)
                        n = p.workspace(src.shape)
                        self.assertLessEqual(n, 6 * max(src.shape))
                        out = np.full_like(src, 77)
                        with self.assertRaises(ValueError):
                            p.apply_into(src, out, np.empty(n - 1, src.dtype))
                        self.assertTrue((out == 77).all())
                        np.testing.assert_array_equal(p.apply_into(src, out), expected)
        p = cp.grey_plan("maximum", src.dtype, size=1001)
        self.assertLessEqual(p.workspace(src.shape), 30)
        self.assertTrue((p.apply_into(src, np.empty_like(src)) == 59).all())

    def test_derivatives(self):
        for dtype in ("f4", "f8"):
            a = np.array(DATA["ramp"], dtype).reshape(1, 1, 5)
            grad = np.empty((3, *a.shape), dtype)
            self.assertIs(cp.gradient_into(a, 0, grad, boundary="nearest", method="centered"), grad)
            np.testing.assert_array_equal(grad[2].ravel(), DATA["dx"])
            self.assertFalse(grad[:2].any())
            h = tuple(np.empty_like(a) for _ in range(6))
            self.assertIs(cp.hessian_into(a, 0, h, boundary="nearest"), h)
            np.testing.assert_array_equal(h[-1].ravel(), DATA["dxx"])
            z, y, x = np.indices((6, 7, 8), dtype=dtype)
            src = z * z + 2 * y * y + 3 * x * x + 4 * z * y + 5 * z * x + 6 * y * x
            h = np.empty((6, *src.shape), dtype)
            cp.hessian_into(src, 0, h, boundary="nearest")
            np.testing.assert_array_equal(h[:, 2, 2, 2], [2, 4, 5, 4, 6, 6])
        step = (np.arange(129) >= 64).astype(float).reshape(1, 1, -1)
        grad = tuple(np.empty_like(step) for _ in range(3))
        for method, value in zip(("centered", "gaussian"), DATA["step_sigma1"]):
            cp.gradient_into(step, 1, grad, boundary="nearest", method=method)
            self.assertAlmostEqual(grad[2][0, 0, 64], value, places=12)

    def test_fourth_order_support(self):
        for dtype in ("f4", "f8"):
            tol = 2e-5 if dtype == "f4" else 1e-10
            for shape in ((1, 1, 1), (1, 2, 3), (2, 1, 7), (3, 4, 1), (11, 6, 9), (6, 3, 67)):
                a = np.random.default_rng(42).standard_normal(shape).astype(dtype)
                original = a.copy()
                a.flags.writeable = False
                _, h, w = shape
                n = 7 * h * w + 12 * (h + w)
                scratch = np.full(n + 1, 19, dtype)
                out = np.full((3, *shape), 71, dtype)
                with self.assertRaises(ValueError):
                    cp.gradient_into(a, 1, out, boundary="nearest", method="centered4", work=scratch[: n - 1])
                self.assertTrue((out == 71).all() and (scratch == 19).all())
                for sigma in (0, 1, 2):
                    # Independent separable oracle. Only tests assemble a padded volume.
                    s = np.pad(a, 2, mode="edge")
                    if sigma:
                        r = 4 * sigma
                        k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
                        k /= k.sum()
                        for i in range(3):
                            pads = [(0, 0)] * 3
                            pads[i] = (r, r)
                            lines = np.lib.stride_tricks.sliding_window_view(
                                np.pad(s, pads, mode="edge"), 2 * r + 1, axis=i
                            )
                            s = (lines @ k).astype(dtype)
                    self.assertIs(
                        cp.gradient_into(a, sigma, out, boundary="nearest", method="centered4", work=scratch), out
                    )
                    for i in range(3):
                        derivative = np.lib.stride_tricks.sliding_window_view(s, 5, axis=i) @ (
                            np.array([1, -8, 0, 8, -1]) / 12
                        )
                        crop = [slice(2, -2)] * 3
                        crop[i] = slice(None)
                        np.testing.assert_allclose(
                            out[i], derivative[tuple(crop)], atol=tol, rtol=tol
                        )
                np.testing.assert_array_equal(a, original)
                self.assertEqual(scratch[-1], 19)
            ramp = np.array(DATA["ramp"], dtype).reshape(1, 1, 5)
            out = np.empty((3, *ramp.shape), dtype)
            cp.gradient_into(ramp, 1, out, boundary="nearest", method="centered4")
            np.testing.assert_allclose(out[2].ravel(), DATA["centered4_sigma1"], atol=tol, rtol=tol)

    def test_tensor_default(self):
        a = np.random.default_rng(9).normal(size=(9, 4, 5))
        plan = cp.tensor_plan(a.dtype, 1, 2)
        self.assertEqual(plan.workspace(a.shape), 10 * 4 * 5 + 12 * (4 + 5))
        ref = cp.tensor_plan(a.dtype, 1, 2, vectors="largest", method="centered4")
        outputs = lambda: tuple(np.empty_like(a) for _ in range(3))
        v, b = plan.apply_into(a, outputs(), outputs())
        ev, eb = ref.apply_into(a, outputs(), outputs())
        np.testing.assert_array_equal(v, ev)
        np.testing.assert_array_equal(b, eb)

    def test_tensor(self):
        for dtype in ("f4", "f8"):
            for method in ("gaussian", "centered", "centered4"):
                a = np.random.default_rng(2).normal(size=(5, 4, 7)).astype(dtype)
                grad = np.empty((3, *a.shape), dtype)
                cp.gradient_into(a, 0.9, grad, boundary="nearest", method=method)
                matrix = np.empty((*a.shape, 3, 3), float)
                for i in range(3):
                    for j in range(3):
                        matrix[..., i, j] = cp.gaussian_into(
                            grad[2 - i] * grad[2 - j], 0.7, np.empty_like(a), boundary="nearest"
                        )
                expected, basis = np.linalg.eigh(matrix)
                for mode, indices in (
                    ("largest", [2]), ("middle", [1]), ("smallest", [0]), ("full", [2, 1, 0])
                ):
                    full = mode == "full"
                    plan = cp.tensor_plan(dtype, 0.9, 0.7, vectors=mode, method=method)
                    n = plan.workspace(a.shape)
                    self.assertEqual(n, plan.workspace((500, 4, 7)))
                    vals = np.full((3, *a.shape), 17, dtype)
                    vec = np.full(((3, 3) if full else (3,)) + a.shape, 17, dtype)
                    work = np.full(n + 1, 19, dtype)
                    with self.assertRaises(ValueError):
                        plan.apply_into(a, vals, vec, work[: n - 1])
                    self.assertTrue((vals == 17).all() and (vec == 17).all())
                    got = plan.apply_into(a, vals, vec, work)
                    self.assertIs(got[0], vals)
                    self.assertIs(got[1], vec)
                    self.assertEqual(work[-1], 19)
                    tol = 2e-5 if dtype == "f4" else 1e-10
                    np.testing.assert_allclose(
                        vals, expected[..., ::-1].transpose(3, 0, 1, 2), atol=tol, rtol=tol
                    )
                    for i, v in zip(indices, vec if full else [vec]):
                        dot = np.sum(np.moveaxis(v, 0, -1) * basis[..., i], axis=-1)
                        np.testing.assert_allclose(abs(dot), 1, atol=tol, rtol=tol)

    def test_tensor_selection_and_ascending_destinations(self):
        shape = (5, 4, 7)
        for a in (np.ones(shape), np.indices(shape)[2].astype(float),
                  np.random.default_rng(42).normal(size=shape)):
            values = np.empty((3, *shape))
            basis = np.empty((3, *values.shape))
            plan = cp.tensor_plan(a.dtype, 1, 2, vectors="full")
            plan.apply_into(a, values, basis)
            ascending = np.empty_like(values)
            directions = np.empty_like(basis)
            for i, mode in enumerate(("largest", "middle", "smallest", "full")):
                p = cp.tensor_plan(a.dtype, 1, 2, vectors=mode)
                self.assertEqual(p.workspace(shape), plan.workspace(shape))
                v = ascending[::-1]
                b = directions[::-1] if mode == "full" else directions[i]
                got = p.apply_into(a, v, b)
                self.assertIs(got[0], v)
                self.assertIs(got[1], b)
                np.testing.assert_array_equal(ascending, values[::-1])
                if mode == "full":
                    np.testing.assert_array_equal(directions, basis[::-1])
                else:
                    np.testing.assert_array_equal(b, basis[i])

    def test_invalid(self):
        for mode in (False, "unknown", [], None):
            with self.assertRaises(ValueError):
                cp.tensor_plan("f4", 1, 1, vectors=mode)
        a = np.ones((5, 6, 7), "f4")
        b = np.full((3, *a.shape), 77, "f4")
        for out in ([a, b[1], b[2]], [b[0], b[0], b[2]], b[:2], b.astype("f8")):
            with self.assertRaises(ValueError):
                cp.gradient_into(a, 1, out, method="centered")
        with self.assertRaises(ValueError):
            cp.gradient_into(a, 1, b, method="centered", work=a.ravel())
        with self.assertRaises(ValueError):
            cp.gradient_into(a, 1, b, method="centered", work=b.ravel())
        with self.assertRaises(ValueError):
            cp.tensor_plan("f4", 1, 1).apply_into(a, b, b)
        self.assertTrue((b == 77).all() and (a == 1).all())


if __name__ == "__main__":
    unittest.main()
