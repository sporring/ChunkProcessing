"""Independent whole-array oracles for the qim3d extensions."""

import unittest
from decimal import Decimal as D
from unittest.mock import patch

import chunkprocessing as cp
import numpy as np


def reference(src, axes, orders, radii, modes, fill=0):
    # Decimal, individual taps, sigma = 1. Padding is independent of native index maps.
    a = np.array([D(int(x)) for x in src.flat], object).reshape(src.shape)
    for axis, order, radius, mode in zip(axes, orders, radii, modes):
        pad = [(0, 0)] * a.ndim
        pad[axis] = (radius, radius)
        names = {"periodic": "wrap", "reflect": "symmetric", "mirror": "reflect", "nearest": "edge"}
        kwargs = {"constant_values": D(fill)} if mode == "constant" else {}
        b = np.pad(a, pad, names.get(mode, mode), **kwargs)
        x = [D(i) for i in range(-radius, radius + 1)]
        g = [(-v * v / 2).exp() for v in x]
        weights = [q / sum(g) * (1, v, v * v - 1, v**3 - 3 * v)[order] for q, v in zip(g, x)]
        a = sum(
            q * np.take(b, np.arange(a.shape[axis]) + j, axis=axis) for j, q in enumerate(weights)
        )
    bounds = np.iinfo(src.dtype)
    return np.array(
        [max(int(bounds.min), min(int(bounds.max), round(x))) for x in a.flat],
        src.dtype,
    ).reshape(src.shape)


class GaussianPartial(unittest.TestCase):
    def test_identical_first_partial_via_plane_and_line_bindings(self):
        for dtype in (np.float32, np.float64):
            src = np.random.default_rng(42).standard_normal((3, 5, 67)).astype(dtype)
            plane = np.empty_like(src)
            line = np.empty_like(src)
            for axis in range(3):
                order = tuple(int(i == axis) for i in range(3))
                for boundary in ("zero", "reflect", "nearest", "periodic", "mirror", "constant"):
                    opts = dict(order=order, boundary=boundary, cval=-1.25)
                    sigma = (0.75, 1.3, 1.1)
                    cp.gaussian_into(src, sigma, plane, **opts)
                    cp.gaussian_derivative_into(src, sigma, line, **opts)
                    np.testing.assert_array_equal(plane.view("u1"), line.view("u1"))

    def test_sampled_taps_against_decimal_polynomials(self):
        # The centered impulse exposes the convolution kernel directly.
        src = np.zeros((1, 9), dtype="f8")
        src[0, 4] = 1
        for scale in (0.7, 1.3, 4.25):
            s = D.from_float(scale)
            x = [D(i) / s for i in range(-4, 5)]
            g = [(-t*t/2).exp() for t in x]
            for n in range(1, 7):
                def coefficient(t, weight):
                    h = (1, t, t**2 - 1, t**3 - 3*t, t**4 - 6*t**2 + 3,
                         t**5 - 10*t**3 + 15*t, t**6 - 15*t**4 + 45*t**2 - 15)
                    return float(weight * h[n] / (sum(g) * s**n))
                expected = [coefficient(-t, v) for t, v in zip(x, g)]
                out = np.empty_like(src)
                cp.gaussian_derivative_into(src, scale, out, order=n, axes=(1,), radius=4)
                np.testing.assert_allclose(out[0], expected, atol=1e-14, rtol=2e-13)


class IntegerDerivative(unittest.TestCase):
    def test_orders_borders_and_partitioned_cache(self):
        for dtype in ("i1", "u1", "i2", "u2", "i4", "u4"):
            for shape, axes, orders, radii, modes in [
                ((2, 9), (1, 0), (1, 0), (2, 1), ("nearest", "reflect")),
                (
                    (3, 2, 11),
                    (0, 1, 2),
                    (1, 0, 2),
                    (1, 2, 1),
                    ("mirror", "constant", "periodic"),
                ),
                (
                    (2, 1, 5),
                    (2, 1, 0),
                    (2, 0, 1),
                    (2, 1, 6),
                    ("constant", "nearest", "reflect"),
                ),
                (
                    (2, 3, 7),
                    (0, 2, 1),
                    (0, 1, 0),
                    (2, 2, 5),
                    ("reflect", "periodic", "mirror"),
                ),
                ((1, 9), (1,), (3,), (2,), ("mirror",)),
            ]:
                a = ((np.arange(np.prod(shape)) * 23) % 127).reshape(shape).astype(dtype)
                a[-1] = a[-1, ..., ::-1].copy()
                opts = {"axes": axes, "order": orders, "radius": radii, "boundary": modes}
                n = cp.gaussian_derivative_workspace_bytes(shape, dtype, 1, **opts)
                self.assertEqual(n % 8, 0)
                work = np.full(n // 8 + 1, 123.0)
                dst = np.full_like(a, 42)
                with self.assertRaises(ValueError):
                    cp.gaussian_derivative_into(a, 1, dst, **opts, scratch=work[:-2])
                np.testing.assert_array_equal(dst, 42)
                self.assertIs(
                    cp.gaussian_derivative_into(a, 1, dst, **opts, cval=-4, scratch=work[:-1]),
                    dst,
                )
                self.assertEqual(work[-1], 123)
                np.testing.assert_array_equal(dst, reference(a, axes, orders, radii, modes, -4))

    def test_bounds_and_final_rounding(self):
        query = cp.gaussian_derivative_workspace_bytes
        n = query((64, 96, 128), "u2", 1, order=(1, 0, 0))
        self.assertLessEqual(n, 8 * (64 * 96 * 9 + 128 + 27))
        a = np.array([[1, 2, 3, 5, 6, 7, 0, -1, -2, -3, -5, -6, -7]], np.int16)
        # Second derivative center is -1/sigma² at radius zero.
        out = np.empty_like(a)
        cp.gaussian_derivative_into(a, (0, 2), out, order=(1, 2), radius=0)
        np.testing.assert_array_equal(out, np.rint(-a / 4))
        cp.gaussian_derivative_into(a, 0, out, order=1)
        np.testing.assert_array_equal(a, out)
        for t in (np.int8, np.uint8, np.int32, np.uint32):
            a = np.array([[np.iinfo(t).max, 0]], t)
            out = np.empty_like(a)
            cp.gaussian_derivative_into(a, 0.5, out, axes=(1,), order=2, radius=0)
            self.assertEqual(out[0, 0], np.iinfo(t).min)
        with self.assertRaises(ValueError):
            query((2**40, 2**30), "u4", 1, order=1)
        with self.assertRaises(ValueError):
            query((2, 2), "u4", 1, order=1, radius=2**62)

    def test_signed_partials_and_aliases(self):
        # The lower row has a negative X derivative. Clamping before the
        # vertical pass would change even the positive upper row.
        a = np.array([[0, 40, 80, 120], [120, 80, 40, 0]], np.uint16)
        opts = {"axes": (1, 0), "order": (1, 0), "boundary": "nearest", "radius": 1}
        expected = reference(a, (1, 0), (1, 0), (1, 1), ("nearest", "nearest"))
        data = np.full(32, 9.0, np.float64)
        out = data.view(np.uint16)[:8].reshape(a.shape)
        before = data.copy()
        for work in (data, data.view(np.float32), data[::-1]):
            with self.assertRaises(ValueError):
                cp.gaussian_derivative_into(a, 1, out, scratch=work, **opts)
            np.testing.assert_array_equal(data, before)
        cp.gaussian_derivative_into(a, 1, out, **opts)
        np.testing.assert_array_equal(out, expected)
        self.assertTrue(np.all(out[0] > 0) and np.all(out[1] == 0))


class Exceptional(unittest.TestCase):
    def test_rank_paths(self):
        for dtype in ("f4", "f8"):
            for nan in (np.nan, -np.nan):
                src = np.array([[[1, nan, 2]]], dtype)
                out = np.empty_like(src)
                for op in (cp.minimum_into, cp.maximum_into):
                    op(src, out, policy="propagate")
                    self.assertTrue(np.isnan(out).all())
                    op(src, out)
                    # Positive NaNs rank highest, negative NaNs lowest.
                    self.assertEqual(
                        np.isnan(out).all(), np.signbit(nan) == (op is cp.minimum_into)
                    )
                for plan in (
                    cp.median_plan(dtype, 3, policy="propagate"),
                    cp.grey_plan("maximum", dtype, size=(1, 1, 5), policy="propagate"),
                    cp.grey_plan("minimum", dtype, size=3, policy="propagate"),
                ):
                    plan.apply_into(src, out)
                    self.assertTrue(np.isnan(out).all())
                mask = np.array([[[1, 0, 1]]], bool)
                cp.median_plan(dtype, footprint=mask, policy="propagate").apply_into(src, out)
                np.testing.assert_array_equal(out, [[[np.nan, 2, np.nan]]])
            a = np.array([[-0.0, +0.0]], dtype)
            for op, neg in (("minimum", True), ("maximum", False), ("median", False)):
                p = (
                    cp.median_plan(dtype, size=(1, 2), policy="propagate")
                    if op == "median"
                    else cp.grey_plan(op, dtype, size=(1, 4), policy="propagate")
                )
                p.apply_into(a, out[0, :, :2])
                self.assertEqual(np.signbit(out[0, 0, 1]), neg)

    def test_smoothing(self):
        for dtype in (np.float32, np.float64):
            for width in (3, 64, 67):
                x = np.full((2, width), np.finfo(dtype).max, dtype)
                y = np.empty_like(x)
                for mode in ("reflect", ("nearest", "mirror")):
                    cp.gaussian_into(x, 1, y, radius=1, boundary=mode, policy="propagate")
                    np.testing.assert_array_equal(y, x)
                x.fill(-0.0)
                cp.gaussian_into(x, 1, y, boundary="reflect", radius=1, policy="propagate")
                self.assertTrue(np.signbit(y).all())
                x.fill(2)
                x[0, :3] = np.inf, 2, -np.inf
                x[1, -1] = np.nan
                cp.gaussian_into(x, 1, y, boundary="reflect", axes=(1,), radius=1, policy="propagate")
                self.assertTrue(np.isnan(y[0, 1]) and np.isnan(y[1, -2]))
                self.assertTrue(np.isposinf(y[0, 0]) and np.isneginf(y[0, 2]))
                cp.gaussian_into(x, 0.001, y, boundary="reflect", axes=(1,), radius=2, policy="propagate")
                np.testing.assert_array_equal(x, y)

    def test_automatic_smoothing(self):
        lib = cp._library()
        for dtype, suffix in ((np.float32, "f32"), (np.float64, "f64")):
            src = np.linspace(-2, 3, 3 * 5 * 67, dtype=dtype).reshape(3, 5, 67)
            out = np.empty_like(src)
            expected = np.empty_like(src)
            scan = "cp_v1_float_bounds_" + suffix
            strict = "cp_v1_gaussian_propagate_" + suffix
            for value in (1, -0.0, np.inf, -np.inf, np.nan, np.finfo(dtype).max):
                src.flat[-1] = value
                special = not np.isfinite(value) or value == 0 or value > np.finfo(float).max / 4
                policy = "propagate" if special else "standard"
                cp.gaussian_into(src, 0.8, expected, policy=policy)
                with (
                    patch.object(lib, scan, wraps=getattr(lib, scan)) as bounds,
                    patch.object(lib, strict, wraps=getattr(lib, strict)) as propagate,
                ):
                    result = cp.gaussian_into(src, 0.8, out, policy="auto")
                    self.assertIs(result, out)
                    self.assertEqual(bounds.call_count, 1)
                    self.assertEqual(propagate.call_count, int(special))
                np.testing.assert_array_equal(out, expected)
                zeros = expected == 0
                np.testing.assert_array_equal(np.signbit(out[zeros]), np.signbit(expected[zeros]))
            src.fill(-0.0)
            cp.gaussian_into(src, 1, out, boundary="constant", cval=-0.0, policy="auto")
            self.assertTrue(np.signbit(out).all())
            src[0, 0, 0] = np.nan
            cp.gaussian_into(src, 0.001, out, axes=(2, 0), radius=3, policy="auto")
            np.testing.assert_array_equal(src, out)
            with patch.object(lib, scan, wraps=getattr(lib, scan)) as bounds:
                cp.gaussian_into(src, 0, out, policy="auto")
                bounds.assert_not_called()
                np.testing.assert_array_equal(src, out)

    def test_automatic_smoothing_padding_and_errors(self):
        src = np.full((3, 17), 0.1)
        out = np.empty_like(src)
        lib = cp._library()
        name = "cp_v1_gaussian_propagate_f64"
        for fill in (-0.0, np.finfo(float).max):
            with patch.object(lib, name, wraps=getattr(lib, name)) as propagate:
                cp.gaussian_into(src, 1, out, boundary="reflect", cval=fill, policy="auto")
                propagate.assert_not_called()
                cp.gaussian_into(src, 1, out, boundary=("constant", "mirror"), cval=fill, policy="auto")
                propagate.assert_called_once()
                self.assertTrue(np.isfinite(out).all())
        out.fill(42)
        for kwargs in ({"order": (1, 0)}, {"scratch": np.empty(1)}, {"cval": np.inf}):
            with self.assertRaises(ValueError):
                cp.gaussian_into(src, 1, out, policy="auto", **kwargs)
        for dest in (out, np.full(src.shape, 42, dtype=np.uint16)):
            with self.assertRaises(ValueError):
                cp.gaussian_into(src.astype(np.uint16), 1, dest, policy="auto")
            np.testing.assert_array_equal(dest, 42)

    def test_sparse_rectangle_and_tails(self):
        for dtype in (np.float32, np.float64):
            for width in (63, 64, 65):
                a = np.zeros((1, 1, width), dtype)
                a[..., ::2] = -0.0
                a[..., 4] = -np.nan
                a[..., -2] = np.inf
                a[..., 11] = -np.inf
                for op in ("maximum", "minimum", "median"):
                    plans = []
                    if op != "median":
                        plans.append(
                            cp.grey_plan(
                                op, dtype, size=(1, 1, 3), boundary=("reflect",) * 3, policy="propagate"
                            )
                        )
                        plans.append(cp.grey_plan(op, dtype, boundary="reflect", size=3, policy="propagate"))
                    else:
                        plans.append(cp.median_plan(dtype, 3, boundary="reflect", policy="propagate"))
                    footprint = np.array([[[0, 1, 1, 1, 0]]], bool)
                    kw = {"footprint": footprint, "policy": "propagate"}
                    plans.append(
                        cp.median_plan(dtype, boundary="reflect", **kw)
                        if op == "median"
                        else cp.grey_plan(op, dtype, boundary="reflect", **kw)
                    )

                    def vote(i, a=a, width=width, op=op):
                        values = a[0, 0, np.clip([i - 1, i, i + 1], 0, width - 1)]
                        if np.isnan(values).any():
                            return np.nan
                        return sorted(values, key=lambda v: (v, not np.signbit(v)))[
                            {"minimum": 0, "maximum": 2, "median": 1}[op]
                        ]

                    want = np.array([vote(i) for i in range(width)], dtype)
                    for plan in plans:
                        got = plan.apply_into(a, np.empty_like(a)).ravel()
                        np.testing.assert_array_equal(got, want)
                        np.testing.assert_array_equal(
                            np.signbit(got[want == 0]), np.signbit(want[want == 0])
                        )
                a.fill(0.0)
                a[0, 0, 1] = np.inf
                a[0, 0, -1] = -np.inf
                out = cp.gaussian_into(
                    a,
                    1,
                    np.empty_like(a),
                    boundary="constant",
                    cval=3,
                    axes=(-1,),
                    radius=1,
                    policy="propagate",
                )
                self.assertTrue(np.isposinf(out[0, 0, 0]) and np.isneginf(out[0, 0, -1]))
                with self.assertRaises(ValueError):
                    cp.maximum_into(a, out, policy="ignore")


class Views(unittest.TestCase):
    def test_interleaved_and_crops(self):
        for shape in ((6, 8), (3, 6, 8)):
            rgb = np.arange(np.prod(shape) * 3, dtype="u2").reshape(*shape, 3)
            saved = rgb.copy()
            for src in (
                rgb[..., 1],
                rgb[..., 0][..., ::2, 1::2],
                rgb[..., 2].T,
                np.asfortranarray(rgb[..., 2]),
            ):
                src.flags.writeable = False
                coords = np.indices(src.shape, dtype=float)
                out = np.empty(src.shape, src.dtype)
                lib = cp._library()
                name = "cp_v1_sample_strided_u16"
                with patch.object(lib, name, wraps=getattr(lib, name)) as native:
                    cp.sample_into(src, coords, 1, "nearest", 0, out)
                    self.assertEqual(native.call_args.args[3], src.ctypes.data)
                np.testing.assert_array_equal(out, src)
                for order in (0, 1, 3):
                    plan = cp.zoom_plan(
                        src.shape,
                        src.shape,
                        src.dtype,
                        order=order,
                        prefilter=order > 1,
                    )
                    plan.apply_into(src, out)
                    np.testing.assert_array_equal(out, src)
            np.testing.assert_array_equal(rgb, saved)

    def test_invalid_and_alias(self):
        a = np.arange(60, dtype=np.float32).reshape(4, 5, 3)
        p = cp.zoom_plan((4, 5), (4, 5), a.dtype)
        out = np.full((4, 5), 77, a.dtype)
        for src in (
            a[::-1, :, 0],
            np.broadcast_to(a[0, :, 1], (4, 5)),
            np.lib.stride_tricks.as_strided(a, shape=(4, 5), strides=(400, 4)),
        ):
            with self.assertRaises(ValueError):
                p.apply_into(src, out)
        np.testing.assert_array_equal(out, 77)
        original = a.copy()
        for dst in (a[..., 2], a.ravel()[:20].reshape(4, 5)):
            with self.assertRaises(ValueError):
                p.apply_into(a[..., 0], dst)
        np.testing.assert_array_equal(a, original)

    def test_fractional_points_and_storage_types(self):
        coords = np.array([[0.0, 0.5, 1.0], [0.25, 0.5, 1.0]], float)
        for t in ("u1", "i1", "u2", "i2", "u4", "i4", "f4", "f8", "i8", "u8", "?"):
            a = np.zeros((2, 2, 3), dtype=t)
            offset = 2**60 if t in ("i8", "u8") else 0
            a[..., 1] = np.array([[offset, offset + 4], [offset + 8, offset + 12]], dtype=t)
            out = np.empty(3, dtype=t)
            cp.sample_into(a[..., 1], coords, 0 if t == "?" else 1, "nearest", 0, out)
            expected = [False, True, True] if t == "?" else [offset + 1, offset + 6, offset + 12]
            np.testing.assert_array_equal(out, np.asarray(expected, dtype=t))


if __name__ == "__main__":
    unittest.main()
