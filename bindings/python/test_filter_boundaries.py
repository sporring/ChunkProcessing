"""Physical boundaries on complete arrays and independently borrowed slabs."""

import unittest

import numpy as np

import chunkprocessing as cp


class FilterEdges(unittest.TestCase):
    def test_asymmetric(self):
        src = np.array([[[1, 3, 6]]], dtype=np.float32)
        taps = np.array([1, 2, 4], dtype=np.float32)
        weights = taps.reshape(1, 1, 3)
        out = np.empty_like(src)
        window = cp.window(src.shape, [src])
        for mode, left, right in (
            ("zero", 0, 0), ("constant", 10, 10), ("nearest", 1, 6),
            ("reflect", 1, 6), ("mirror", 3, 3), ("periodic", 6, 1),
        ):
            options = dict(boundary=mode, cval=10)
            for api, arg in ((cp, src), (window, 0)):
                self.assertIs(api.convolve_into(arg, weights, out, **options), out)
                np.testing.assert_array_equal(out.ravel(), [5 + left*4, 16, 24 + right])
                api.convolve_axis_into(arg, 2, taps, out, **options)
                np.testing.assert_array_equal(out.ravel(), [5 + left*4, 16, 24 + right])
                api.correlate_into(arg, weights, out, **options)
                np.testing.assert_array_equal(out.ravel(), [14 + left, 31, 15 + right*4])
                fields = np.empty((3, *src.shape), dtype=src.dtype)
                api.gradient3_into(arg, fields, **options)
                np.testing.assert_array_equal(fields[0].ravel(), [(3-left)/2, 2.5, (right-3)/2])
            for method in ("centered", "centered4"):
                cp.gradient_into(src, 0., fields, method=method, **options)
                if method == "centered":
                    np.testing.assert_array_equal(fields[2].ravel(), [(3-left)/2, 2.5, (right-3)/2])
            hessian = np.empty((6, *src.shape), dtype=src.dtype)
            cp.hessian_into(src, 0., hessian, **options)
            np.testing.assert_array_equal(hessian[5].ravel(), [left+1, 1, right-9])
        out.fill(77)
        with self.assertRaises(ValueError):
            cp.convolve_into(src, weights, out, boundary="constant", cval=np.nan)
        self.assertTrue((out == 77).all())

    def test_zero_and_fill(self):
        src = np.ones((3, 3, 3), dtype=np.float64)
        dst = np.empty_like(src)
        cp.gaussian_into(src, 1., dst)
        self.assertLess(dst[0, 0, 0], 0.5)
        for api, arg in ((cp, src), (cp.window(src.shape, [src[:1], src[1:]]), 0)):
            api.gaussian_zyx_into(arg, 1., dst, boundary="constant", cval=1.)
            np.testing.assert_allclose(dst, 1.)
            api.median_into(arg, 1, dst, boundary="constant", cval=8.)
            self.assertEqual(dst[0, 0, 0], 8.)
        cp.median_into(src, 1, dst, boundary="constant", cval=8., policy="propagate")
        self.assertEqual(dst[0, 0, 0], 8.)
        cp.gaussian_into(src, 1., dst, boundary="constant", cval=1., order=(0, 0, 1))
        np.testing.assert_allclose(dst, 0., atol=1e-14)

    def test_partial_signs(self):
        for axis in range(3):
            shape = [1, 1, 1]
            shape[axis] = 9
            for order, expected in enumerate((1, 2, 6, 24, 120, 720), 1):
                src = (np.arange(-4, 5, dtype="f4") ** order).reshape(shape)
                dst = np.empty_like(src)
                cp.derivative_into(src, axis, order, dst)
                self.assertEqual(dst.ravel()[4], expected)
                window = cp.window(src.shape, [src])
                other = np.empty_like(src)
                window.derivative_into(0, axis, order, other)
                np.testing.assert_array_equal(other, dst)

    def test_derivative_axes(self):
        for axis in range(3):
            shape = [1, 1, 1]
            shape[axis] = 3
            src = np.array([1., 3., 6.]).reshape(shape)
            out = np.empty_like(src)
            fields = np.empty((3, *shape))
            for mode, halo in (
                ("zero", [0., 0., 0., 0.]),
                ("constant", [7., 7., 7., 7.]),
                ("reflect", [3., 1., 6., 3.]),
                ("nearest", [1., 1., 6., 6.]),
                ("periodic", [3., 6., 1., 3.]),
                ("mirror", [6., 3., 3., 1.]),
            ):
                p = np.array([*halo[:2], 1., 3., 6., *halo[2:]])
                diff = p[3:6] - p[1:4]
                cp.gradient_into(src, 0., fields, method="centered4", boundary=mode, cval=7.)
                expected = (8 * diff - (p[4:] - p[:-4])) / 12
                np.testing.assert_allclose(fields[axis].ravel(), expected, atol=1e-14)
                cp.gaussian_into(src, 1., out, axes=(axis,), order=1, radius=1,
                                 boundary=mode, cval=7.)
                np.testing.assert_allclose(out.ravel(), diff / (2 + np.exp(.5)), atol=1e-14)

    def test_defaults(self):
        src = np.ones((3, 3, 3), dtype="f4")
        dst = np.empty_like(src)
        for plan in (cp.grey_plan("erosion", src.dtype, size=3), cp.median_plan(src.dtype, 3)):
            plan.apply_into(src, dst)
            self.assertEqual(dst[0, 0, 0], 0.)
            self.assertEqual(dst[1, 1, 1], 1.)
        fields = np.empty((3, *src.shape), dtype=src.dtype)
        cp.gradient_into(src, 0., fields, method="centered")
        np.testing.assert_array_equal(fields[:, 0, 0, 0], [.5, .5, .5])
