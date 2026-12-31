"""Small independent whole-volume fixtures. No SciPy import."""

import json
import unittest
from pathlib import Path

import chunkprocessing as cp
import numpy as np


class Spatial(unittest.TestCase):
    def labels(self, a, k):
        out = np.empty(a.shape, np.int32)
        work = np.full(cp.label_workspace_len(a.shape, k) + 1, 999, np.uint32)
        count = cp.label_into(a, k, out, work[:-1])
        self.assertEqual(work[-1], 999)
        return out, count

    def test_components(self):
        f = json.loads(
            (Path(__file__).resolve().parents[2] / "tests/fixtures/label-bridge.json").read_text()
        )
        a = np.array(f["mask"], np.uint8).reshape(f["shape_zyx"])
        a.flags.writeable = False
        out, n = self.labels(a, 1)
        self.assertEqual(n, 3)
        np.testing.assert_array_equal(out.ravel(), f["labels"])
        a = np.zeros((3, 4, 5), np.float32)
        a[0, 0, 0], a[0, 1, 1], a[1, 2, 2] = np.nan, -1, 1
        for k in (1, 2, 3):
            self.assertEqual(self.labels(a, k)[1], 4 - k)
        self.assertEqual(self.labels(np.zeros_like(a, bool), 3)[1], 0)

    def test_boxes(self):
        for t in (np.int32, np.intp):
            a = np.array([[[3, -1, 1], [0, 4, 3]]], t)
            lo = np.ones((3, 3), np.intp)
            hi = np.ones_like(lo)
            p = np.ones(3, bool)
            result = cp.boxes_into(a, 3, lo, hi, p)
            self.assertIs(result[0], lo)
            np.testing.assert_array_equal(lo, [[0, 0, 2], [0, 0, 0], [0, 0, 0]])
            np.testing.assert_array_equal(hi, [[1, 1, 3], [0, 0, 0], [1, 2, 3]])
            np.testing.assert_array_equal(p, [True, False, True])
            a.fill(0)
            cp.boxes_into(a, 3, lo, hi, p)
            self.assertFalse(hi.any() or p.any())
            cp.boxes_into(a, 0, lo[:0], hi[:0], p[:0])

    def test_boxes_preserve_image_axes(self):
        for dtype in (np.int32, np.intp):
            labels = np.array([[0, -1, 3, 0], [0, 1, 0, 1]], dtype=dtype)
            for image in (labels, labels[None, ...]):
                lo = np.full((2, image.ndim), 99, dtype=np.intp)
                hi = np.full_like(lo, 99)
                present = np.ones(2, dtype=bool)
                cp.boxes_into(image, 2, lo, hi, present)
                np.testing.assert_array_equal(lo[0], [0, 1, 1][-image.ndim:])
                np.testing.assert_array_equal(hi[0], [1, 2, 4][-image.ndim:])
                np.testing.assert_array_equal(present, [True, False])
                self.assertFalse(lo[1].any() or hi[1].any())

    def test_distance(self):
        a = np.ones((2, 3, 19), bool)
        z, y, x = np.indices(a.shape)
        d = np.empty(a.shape)
        self.assertIs(cp.edt_into(a, d), d)
        np.testing.assert_array_equal(d, np.sqrt((z + 1) ** 2 + y * y + x * x))
        a[1, 1, 0] = False
        work = np.full(58, -5.0)
        cp.edt_into(a, d, work)
        self.assertEqual(work[-1], -5)
        np.testing.assert_array_equal(d, np.sqrt((z - 1) ** 2 + (y - 1) ** 2 + x * x))
        a.fill(0)
        cp.edt_into(a, d)
        self.assertFalse(d.any())

    def test_zoom(self):
        a = np.array([[-1, 0, 1]], np.int16)
        out = np.empty((1, 5), a.dtype)
        plan = cp.zoom_plan(a.shape, out.shape, a.dtype)
        self.assertIs(plan.apply_into(a, out), out)
        np.testing.assert_array_equal(out, [[-1, -1, 0, 1, 1]])
        a = np.arange(8, dtype=np.uint16).reshape(1, 1, 8)
        out = np.empty((1, 1, 26), a.dtype)
        cp.zoom_plan(a.shape, out.shape, a.dtype, 0).apply_into(a, out)
        self.assertEqual(out.flat[-1], 0)
        a = np.array([[4.0]])
        out = np.empty((1, 2))
        cp.zoom_plan(a.shape, out.shape, a.dtype, 1, "grid-constant", 0, True).apply_into(a, out)
        np.testing.assert_array_equal(out, [[3, 3]])

    def test_samples(self):
        a = np.arange(8.0).reshape(2, 2, 2)
        c = np.array([[0.5, 1, 0, 0], [0.5, 1, 0, 1], [0.5, 1, -0.5, 1.5]])
        out = np.empty(4)
        for mode, expected in [
            ("nearest", [3.5, 7, 0, 3]),
            ("grid-constant", [3.5, 7, 5, 6.5]),
            ("constant", [3.5, 7, 10, 10]),
        ]:
            for coords in (c, tuple(c)):
                self.assertIs(cp.sample_into(a, coords, 1, mode, 10, out), out)
                np.testing.assert_array_equal(out, expected)

    def test_turns(self):
        a = np.arange(30, dtype=np.uint8).reshape(2, 3, 5)
        for axes in [(0, 1), (2, 0), (-2, -1), np.array([1, 0])]:
            plan = cp.rotate_plan(a.shape, a.dtype, 90, axes)
            out = np.empty(plan.output_shape, a.dtype)
            plan.apply_into(a, out)
            np.testing.assert_array_equal(out, np.rot90(a, axes=sorted(i % 3 for i in axes)))
        out = np.empty_like(a)
        cp.affine_plan(a.shape, a.shape, a.dtype, np.eye(3), [0] * 3).apply_into(a, out)
        np.testing.assert_array_equal(out, a)

    def test_invalid_before_write(self):
        a = np.ones((2, 2, 2), np.uint8)
        out = np.full(a.shape, -1, np.int32)
        for k in (0, 1, 4):
            with self.assertRaises(ValueError):
                cp.label_into(a, k, out, np.empty(4, np.uint32))
        self.assertTrue((out == -1).all())
        work = np.empty(5)
        with self.assertRaises(ValueError):
            cp.edt_into(a, out.astype(float), work)
        with self.assertRaises(ValueError):
            cp.zoom_plan(a.shape, a.shape, a.dtype).apply_into(a, a)
        with self.assertRaises(ValueError):
            cp.zoom_plan(a.shape, a.shape, a.dtype, 3)
        coords = np.zeros((3, 3))
        coords[-1, -1] = np.inf
        dst = np.full(3, 77, a.dtype)
        with self.assertRaises(ValueError):
            cp.sample_into(a, coords, 1, "nearest", 0, dst)
        self.assertTrue((dst == 77).all())
        with self.assertRaises(ValueError):
            cp.sample_into(a, coords[:, :], 1, "nearest", 0, coords[0].view(np.uint8)[:3])
        self.assertTrue((a == 1).all())

    def test_overlapping_outputs(self):
        a = np.ones((2, 2, 2), np.uint8)
        labels = np.full(a.shape, -1, np.int32)
        with self.assertRaises(ValueError):
            cp.label_into(a, 2, labels, labels.view(np.uint32).ravel())
        boxes = np.ones((2, 3), np.intp)
        with self.assertRaises(ValueError):
            cp.boxes_into(labels, 2, boxes, boxes, np.empty(2, bool))
        distances = np.full(a.shape, 44.0)
        with self.assertRaises(ValueError):
            cp.edt_into(a, distances, distances.ravel())
        self.assertTrue((labels == -1).all() and (boxes == 1).all() and (distances == 44).all())

    def test_one_partial(self):
        for t in (np.float32, np.float64):
            a = np.broadcast_to(np.arange(-2, 3, dtype=t), (3, 4, 5)).copy()
            a.flags.writeable = False
            out = np.full_like(a, -7)
            work = np.empty(40, t)
            with self.assertRaises(ValueError):
                cp.gaussian_into(a, 1, out, boundary="reflect", order=(0, 0, 1), scratch=work[:-1])
            self.assertTrue((out == -7).all())
            self.assertIs(cp.gaussian_into(a, 1, out, boundary="reflect", order=(0, 0, 1), radius=1, scratch=work), out)
            tap = np.exp(-0.5) / (1 + 2 * np.exp(-0.5))
            np.testing.assert_allclose(
                out, np.broadcast_to(tap * np.array([1, 2, 2, 2, 1]), a.shape), atol=1e-7
            )
            cp.gaussian_into(a, 1, out, order=1, axes=(-1,), radius=0)
            self.assertFalse(out.any())
            with self.assertRaises(ValueError):
                cp.gaussian_into(a, 1, out, order=(1, 1, 0))
            with self.assertRaises(ValueError):
                cp.grey_plan(
                    "dilation", t, footprint=np.ones((2, 3), bool), axes=(2, 0)
                ).apply_into(a, out)

    def test_mixed_impulse(self):
        a = np.zeros((9, 9, 9), np.uint16)
        a[4, 4, 4] = 1
        out = cp.gaussian_into(a, 1, np.empty(a.shape, np.float32))
        self.assertAlmostEqual(float(out[4, 4, 4]), 0.063494, places=6)

    def test_ordered_gaussian(self):
        for t in (np.uint8, np.uint16):
            a = np.zeros((3, 4, 5), t)
            a[1, 2, 2] = 1
            for dtype in (np.float32, np.float64):
                out = np.empty(a.shape, dtype)
                work = np.full(6, -1, dtype)
                expected = cp.gaussian_into(
                    a.astype(dtype), (0, 0, 1), np.empty_like(out), boundary="mirror"
                )
                expected = cp.gaussian_into(expected, (0.6, 0, 0), np.empty_like(out), boundary="periodic")
                cp.gaussian_into(
                    a, (1, 0.6), out, axes=(-1, 0), boundary=("mirror", "periodic"), scratch=work
                )
                self.assertEqual(work[-1], -1)
                self.assertTrue(0 < out.max() < 1)
                np.testing.assert_array_equal(out, expected)
                for sigma, scratch in ((0, work), (1, work[:4])):
                    with self.assertRaises(ValueError):
                        cp.gaussian_into(a, sigma, out, scratch=scratch)
                    np.testing.assert_array_equal(out, expected)

    def test_axes(self):
        a = np.arange(30, dtype=np.float32).reshape(2, 3, 5)
        out = np.empty_like(a)
        ref = np.empty_like(a)
        cp.gaussian_into(a, (1, 2), out, axes=(0, -1))
        cp.gaussian_into(a, (1, 0, 2), ref)
        np.testing.assert_array_equal(ref, out)
        cp.grey_plan("maximum", a.dtype, size=5, axes=(-1,)).apply_into(a, out)
        cp.grey_plan("maximum", a.dtype, size=(1, 1, 5)).apply_into(a, ref)
        np.testing.assert_array_equal(ref, out)
        cp.median_plan(a.dtype, footprint=np.ones((3, 3), bool), axes=(0, 2)).apply_into(a, out)
        cp.median_plan(a.dtype, size=(3, 1, 3)).apply_into(a, ref)
        np.testing.assert_array_equal(ref, out)
        with self.assertRaises(ValueError):
            cp.gaussian_into(a, 1, out, axes=(1, -2))


if __name__ == "__main__":
    unittest.main()
