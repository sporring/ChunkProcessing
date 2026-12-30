"""Independent, SciPy-free whole-array fixtures."""

import itertools
import math
import unittest

import _native
import chunkprocessing as cp
import numpy as np

INTS = (np.uint8, np.int8, np.uint16, np.int16, np.uint32, np.int32)


class Arrays(unittest.TestCase):
    def test_integer_spline(self):
        for t in INTS:
            for degree in range(2, 6):
                a = np.array([[0, 1]], t)
                a.flags.writeable = False
                p = cp.zoom_plan(a.shape, (1, 3), t, degree, prefilter=True)
                w = np.full(4, -7.0)
                dst = np.full((1, 3), 9, t)
                self.assertEqual(p.workspace(), 2)
                with self.assertRaises(ValueError):
                    p.apply_into(a, dst, w[:1])
                np.testing.assert_array_equal(dst, 9)
                self.assertIs(p.apply_into(a, dst, w[1:3]), dst)
                np.testing.assert_array_equal(dst, [[0, 1, 1]])
                np.testing.assert_array_equal(w[[0, 3]], -7)
                if np.dtype(t).kind == "i":
                    p.apply_into(-a, dst)
                    np.testing.assert_array_equal(dst, [[0, -1, -1]])
                coords = np.array([[0.0, 0.0, 0.0], [-0.01, 1.0, 1.01]])
                cp.sample_into(a, coords, degree, "constant", 2.5, dst[0], prefilter=True)
                np.testing.assert_array_equal(dst, [[3, 1, 3]])
                src = np.arange(12, dtype=t).reshape(2, 2, 3)
                for mode in ("constant", "nearest", "grid-constant"):
                    p = cp.zoom_plan(
                        src.shape,
                        src.shape,
                        t,
                        degree,
                        mode,
                        grid_mode=True,
                        prefilter=True,
                    )
                    self.assertEqual(
                        p.workspace(),
                        math.prod(n + (0 if mode == "constant" else 24) for n in src.shape),
                    )
                    np.testing.assert_array_equal(p.apply_into(src, np.empty_like(src)), src)
                p = cp.rotate_plan(src.shape, t, 90, axes=(1, 2), order=degree, prefilter=True)
                np.testing.assert_array_equal(
                    p.apply_into(src, np.empty(p.output_shape, t)),
                    np.rot90(src, axes=(1, 2)),
                )

    def test_affine_grid_and_alias(self):
        src = np.array([[-3, 10, 4], [6, 2, -15]], np.int16)
        for mode, edge in [("constant", -4), ("grid-constant", -4), ("nearest", -3)]:
            plan = cp.affine_plan(
                src.shape,
                (2, 4),
                src.dtype,
                np.eye(2),
                (0, -1),
                order=4,
                boundary=mode,
                cval=-3.5 if mode == "constant" else -4,
                prefilter=True,
            )
            out = np.empty(plan.output_shape, src.dtype)
            plan.apply_into(src, out)
            np.testing.assert_array_equal(out[:, 1:], src)
            np.testing.assert_array_equal(out[:, 0], [edge, 6 if mode == "nearest" else edge])
            buf = np.full(plan.workspace(), -8.0, np.float64)
            with self.assertRaises(ValueError):
                plan.apply_into(src, buf.view(src.dtype)[:8].reshape(out.shape), buf)
            np.testing.assert_array_equal(buf, -8)

    def test_direct_cubic(self):
        # Independent rational inversion of the four mirror knot equations
        # 6*s[i] = c[i-1] + 4*c[i] + c[i+1].
        from fractions import Fraction as F

        a = np.array([[0, 0, 255, 255]], np.uint8)
        m = [
            [F(x) for x in row]
            for row in [
                [4, 2, 0, 0, 0],
                [1, 4, 1, 0, 0],
                [0, 1, 4, 1, 1530],
                [0, 0, 2, 4, 1530],
            ]
        ]
        for i in range(4):
            m[i] = [x / m[i][i] for x in m[i]]
            for j in range(4):
                if i != j:
                    m[j] = [x - m[j][i] * y for x, y in zip(m[j], m[i])]
        c = [row[-1] for row in m]
        line = [c[1], *c, c[2]]
        expected = []
        for i in range(3):
            for t in [F(1, 4), F(3, 4)]:
                weights = [
                    (1 - t) ** 3,
                    4 - 6 * t * t + 3 * t**3,
                    1 + 3 * t + 3 * t * t - 3 * t**3,
                    t**3,
                ]
                expected.append(sum(x * y for x, y in zip(weights, line[i:])) / 6)
        self.assertLess(min(expected), 0)
        self.assertGreater(max(expected), 255)
        coords = np.array([[0.0] * 6, [0.25, 0.75, 1.25, 1.75, 2.25, 2.75]])
        dst = np.empty(6, np.uint8)
        cp.sample_into(a, coords, 3, "constant", 0, dst, prefilter=True)
        np.testing.assert_array_equal(dst, [min(255, max(0, int(x + F(1, 2)))) for x in expected])

    def test_sobel(self):
        for t in INTS:
            info = np.iinfo(t)
            for shape in [(3, 5), (3, 3, 5), (1, 3, 5)]:
                a = np.full(shape, info.min, t)
                a[..., 2:] = info.max
                dst = np.empty(shape, np.dtype(f"f{2 * a.itemsize}"))
                self.assertIs(cp.sobel_magnitude_into(a, dst, directional="wide"), dst)
                peak = (int(info.max) - int(info.min)) * 4 ** (a.ndim - 1)
                np.testing.assert_array_equal(dst[..., 1:3], dst.dtype.type(peak))
                for slope in (1, -1):
                    a[...] = np.arange(5)[::slope]
                    cp.sobel_magnitude_into(a, dst, directional="wide")
                    np.testing.assert_array_equal(dst[..., 1:4], 2 * 4 ** (a.ndim - 1))
            rng = np.random.default_rng(42)
            a = rng.integers(info.min, info.max, (3, 4, 7), dtype=t)
            a.flags.writeable = False
            dst = np.empty(a.shape, dst.dtype)
            cp.sobel_magnitude_into(a, dst, directional="wide")
            for pos in np.ndindex(a.shape):
                g = [0] * 3
                for off in itertools.product((-1, 0, 1), repeat=3):
                    v = int(
                        a[tuple(min(max(i + j, 0), n - 1) for i, j, n in zip(pos, off, a.shape))]
                    )
                    for k in range(3):
                        g[k] += off[k] * v * math.prod(2 - abs(off[j]) for j in range(3) if j != k)
                self.assertEqual(dst[pos], dst.dtype.type(math.sqrt(sum(x * x for x in g))))

    def test_yx(self):
        for c, n in [(1, 2), (2, 1)]:
            a = np.eye(2, dtype=bool)
            labels = np.empty((2, 2), np.int32)
            work = np.empty(cp.label_workspace_len(a.shape, c), np.uint32)
            self.assertEqual(cp.label_into(a, c, labels, work), n)
            np.testing.assert_array_equal(labels, [[1, 0], [0, n]])
            starts, stops = [np.full((3, 2), -1, np.intp) for _ in range(2)]
            present = np.ones(3, bool)
            cp.boxes_into(labels, 3, starts, stops, present)
            np.testing.assert_array_equal(stops[0], [3 - n, 3 - n])
            np.testing.assert_array_equal(starts[1], [n - 1, n - 1])
            np.testing.assert_array_equal(present, [True, n == 2, False])
        with self.assertRaises(ValueError):
            cp.label_workspace_len((2, 2), 3)
        for bits in range(512):
            a = np.array([bits >> i & 1 for i in range(9)], np.uint8).reshape(3, 3)
            zeros = np.argwhere(a == 0).tolist() or [(-1, 0)]
            dst = np.empty((3, 3), float)
            self.assertIs(cp.edt_into(a, dst, np.empty(9)), dst)
            for y, x in np.ndindex(a.shape):
                self.assertEqual(
                    dst[y, x],
                    math.sqrt(min((y - i) ** 2 + (x - j) ** 2 for i, j in zeros)),
                )
        labels = np.full((2, 3), 99, np.int32)
        with self.assertRaises(ValueError):
            cp.label_into(np.ones_like(labels), 1, labels, np.empty(3, np.uint32))
        np.testing.assert_array_equal(labels, 99)

    def test_yx_bridges_and_singletons(self):
        for t in (*INTS, np.float32, np.float64, np.bool_):
            src = np.array([[1, 0, 1, 0, 1], [1, 1, 1, 0, 1]], t)
            labels = np.zeros(src.shape, np.int32)
            work = np.empty(cp.label_workspace_len(src.shape, 1), np.uint32)
            self.assertEqual(cp.label_into(src, 1, labels, work), 2)
            np.testing.assert_array_equal(labels, [[1, 0, 1, 0, 2], [1, 1, 1, 0, 2]])
            src.fill(0)
            self.assertEqual(cp.label_into(src, 1, labels, work), 0)
            np.testing.assert_array_equal(labels, 0)
            for shape in [(1, 1), (1, 5), (5, 1), (2, 2)]:
                ones = np.ones(shape, t)
                dst = np.empty(shape, np.float64)
                y, x = np.indices(shape)
                cp.edt_into(ones, dst)
                np.testing.assert_array_equal(dst, np.sqrt((y + 1) ** 2 + x**2))

    def test_modes(self):
        for t in (*INTS, np.bool_, np.float32, np.float64):
            a = np.arange(30).reshape(2, 3, 5).astype(t)
            v = 1 if t == np.bool_ else 7
            for name, reduce in [("minimum", min), ("maximum", max)]:
                plan = cp.grey_plan(
                    name,
                    t,
                    size=(4, 3),
                    axes=(-1, 0),
                    origin=(1, -1),
                    boundary=("periodic", "constant"),
                    cval=v,
                )
                for u in (t, np.float32, np.float64) if t in INTS else (t,):
                    out = np.full(a.shape, 1, u)
                    with self.assertRaises(ValueError):
                        plan.apply_into(a, out, np.empty(plan.workspace(a.shape) - 1, t))
                    np.testing.assert_array_equal(out, 1)
                    self.assertIs(plan.apply_into(a, out), out)
                    for z, y, x in np.ndindex(a.shape):
                        expect = reduce(
                            a[z + j, y, (x + k) % 5] if z + j < 2 else v
                            for j in range(3)
                            for k in range(-3, 1)
                        )
                        self.assertEqual(out[z, y, x], expect)
        for opts in [
            {"size": (3, 3), "boundary": ("periodic",)},
            {"footprint": np.eye(3, dtype=bool), "boundary": ("periodic", "reflect")},
        ]:
            with self.assertRaises(ValueError):
                cp.grey_plan("minimum", np.uint8, **opts).workspace((3, 4))

    def test_mixed_rank(self):
        for t in INTS:
            a = np.array([[0, 1, np.iinfo(t).max, 2, np.iinfo(t).min]], t)
            if a.itemsize == 4:
                a[0, 1] = 2**24 + 1
            for u in (np.float32, np.float64):
                for f, reduce in [
                    ("maximum", max),
                    ("minimum", min),
                    ("median", lambda x: sorted(x)[len(x) // 2]),
                ]:
                    for opts, dx in [
                        ({"size": 3}, [-1, 0, 1]),
                        ({"footprint": np.array([[1, 0, 1]], bool)}, [-1, 1]),
                        ({"size": (1, 7)}, range(-3, 4)),
                    ]:
                        p = (
                            cp.median_plan(t, boundary="reflect", **opts)
                            if f == "median"
                            else cp.grey_plan(f, t, boundary="reflect", **opts)
                        )
                        dst = np.empty(a.shape, u)
                        self.assertIs(p.apply_into(a, dst), dst)
                        line = np.pad(a[0], 3, mode="symmetric")
                        ref = [reduce([line[3 + i + j] for j in dx]) for i in range(5)]
                        np.testing.assert_array_equal(dst, np.array([ref], u))

    def test_derivatives_and_pairs(self):
        self.assertEqual(_native.ARRAY_FILTER_REVISION, 2)
        for t in INTS:
            for u in (np.float32, np.float64):
                a = np.tile(np.arange(9, 0, -1, dtype=t), (3, 1))
                dst = np.full(a.shape, 71, u)
                opts = {
                    "axes": (1, 0),
                    "order": (1, 0),
                    "radius": 1,
                    "boundary": ("nearest", "mirror"),
                }
                with self.assertRaises(ValueError):
                    cp.gaussian_derivative_into(a, 1, dst, **opts, scratch=np.empty(8, u))
                np.testing.assert_array_equal(dst, 71)
                cp.gaussian_derivative_into(a, 1, dst, **opts)
                np.testing.assert_allclose(dst[:, 1:-1], -2 / (2 + math.exp(0.5)), rtol=1e-6)
                a.fill(0)
                a[1, 4] = 1
                cp.gaussian_into(a, 1, dst, radius=1)
                self.assertAlmostEqual(dst[1, 4], (1 + 2 * math.exp(-0.5)) ** -2, places=6)
                if a.itemsize == 4:
                    a[:] = 2**24 + np.arange(9)
                    cp.gaussian_derivative_into(a, 1, dst, order=1, axes=(-1,), radius=1)
                    np.testing.assert_allclose(dst[:, 1:-1], 2 / (2 + math.exp(0.5)), rtol=1e-6)
        for t in [np.float32, np.float64]:
            a = np.zeros((1, 13), t)
            a[0, 6] = 1
            dst = np.empty_like(a)
            for sigma in [0.5, 1.0, 2.0]:
                cp.gaussian_derivative_into(
                    a, sigma, dst, axes=(1,), order=6, radius=6, boundary="constant"
                )
                x = np.arange(-6, 7) / sigma
                g = np.exp(-x * x / 2)
                ref = g / g.sum() * (x**6 - 15 * x**4 + 45 * x * x - 15) / sigma**6
                tol = 2e-5 if t == np.float32 else 1e-10
                np.testing.assert_allclose(dst[0], ref, rtol=tol, atol=tol * max(1, sum(abs(ref))))
            with self.assertRaises(ValueError):
                cp.gaussian_derivative_into(a, 1, dst, order=7)

    def test_strict_storage_and_replay(self):
        src = np.array([[0, 2**32 - 1, 2**24 + 1, 2**24 + 2], [3, 4, 5, 6]], np.uint32)
        original = src.copy()
        p = cp.grey_plan("maximum", src.dtype, size=(4, 4), boundary=("mirror", "nearest"))
        work = np.zeros(p.workspace(src.shape), src.dtype)
        for out in (
            src.view(np.float32),
            work[: src.size].view(np.float32).reshape(src.shape),
        ):
            with self.assertRaises(ValueError):
                p.apply_into(src, out, work)
        np.testing.assert_array_equal(src, original)
        for dtype in (np.float32, np.float64):
            guarded = np.full((4, 4), -1, dtype)
            dst = guarded[1:3]
            p.apply_into(src, dst, work)
            np.testing.assert_array_equal(dst, dtype(2**32 - 1))
            src[0, 1] = 0
            p.apply_into(src, dst, work)
            self.assertLess(float(dst.max()), 2**25)
            np.testing.assert_array_equal(guarded[[0, 3]], -1)
            src[:] = original
        with self.assertRaises(ValueError):
            cp.gaussian_derivative_into(src, 1, src.view(np.float32), order=1)
        with self.assertRaises(ValueError):
            buf = np.zeros(2 * src.size, np.uint32)
            cp.sobel_magnitude_into(
                buf[: src.size].reshape(src.shape),
                buf.view(np.float64).reshape(src.shape),
                directional="wide",
            )
        np.testing.assert_array_equal(src, original)

    def test_mixed_partial_and_six(self):
        a = np.zeros((7, 13), np.int16)
        a[3, 6] = -10
        out = np.empty_like(a, dtype=np.float64)
        cp.gaussian_derivative_into(
            a,
            (1.0, 1.0),
            out,
            axes=(-1, 0),
            radius=(6, 3),
            order=(6, 1),
            boundary="constant",
        )
        x = np.arange(-6, 7, dtype=float)
        y = np.arange(-3, 4, dtype=float)
        gx = np.exp(-x * x / 2)
        gy = np.exp(-y * y / 2)
        ref = -10 * np.outer(
            -y * gy / gy.sum(), (x**6 - 15 * x**4 + 45 * x * x - 15) * gx / gx.sum()
        )
        np.testing.assert_allclose(out, ref, rtol=1e-10, atol=1e-10)
        cp.gaussian_derivative_into(a, 1.0, out, order=6, radius=0, axes=(0,))
        np.testing.assert_array_equal(out, -15 * a)
        cp.gaussian_derivative_into(a, 0.0, out, order=1)
        np.testing.assert_array_equal(out, a)
        with self.assertRaises(ValueError):
            cp.gaussian_derivative_into(a, 1.0e-100, out, order=6, radius=1)
        np.testing.assert_array_equal(out, a)

    def test_exact_rank_at_vector_tail(self):
        for shape in [(1, 3, 131), (4, 7, 65), (3, 1, 1)]:
            src = np.random.default_rng(42).integers(0, 2**32, shape, dtype=np.uint32)
            src.flat[:3] = [0xFFFFFFFF, 0x7F800123, 0xFF800123]
            for name in ("maximum", "minimum", "median"):
                plan = (
                    cp.median_plan(src.dtype, boundary="reflect", size=3)
                    if name == "median"
                    else cp.grey_plan(name, src.dtype, boundary="reflect", size=3)
                )
                for u in (np.float32, np.float64):
                    out = np.empty(shape, u)
                    plan.apply_into(src, out)
                    for i in [0, src.size // 2, src.size - 1]:
                        center = np.unravel_index(i, shape)
                        votes = sorted(
                            src[
                                tuple(
                                    min(max(x + dx, 0), n - 1)
                                    for x, dx, n in zip(center, delta, shape)
                                )
                            ]
                            for delta in itertools.product((-1, 0, 1), repeat=3)
                        )
                        self.assertEqual(
                            out.flat[i],
                            u(votes[{"maximum": -1, "minimum": 0, "median": 13}[name]]),
                        )


if __name__ == "__main__":
    unittest.main()
