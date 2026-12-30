import unittest

import numpy as np
import chunkprocessing as cp


class Drawing(unittest.TestCase):
    def test_points_lines_and_storage(self):
        line = np.array([[[0., 0.], [2., 2.]]])
        line.flags.writeable = False
        for dtype in (np.bool_, np.int8, np.uint8, np.int16, np.uint16,
                      np.int32, np.uint32, np.int64, np.uint64, np.float32, np.float64):
            owner = np.zeros(11, dtype=dtype)
            dst = owner[1:-1].reshape(3, 3)
            self.assertIs(cp.draw_into(line, 1, dst), dst)
            np.testing.assert_array_equal(owner, [0, 1, 1, 0, 1, 1, 1, 0, 1, 1, 0])
            cp.draw_into(np.array([1.5, 0.5]), 0, dst)
            np.testing.assert_array_equal(dst, [[1, 0, 0], [1, 0, 0], [0, 1, 1]])
        dst = np.zeros((1, 2), dtype=np.uint64)
        cp.draw_into(np.array([[0., 0.], [1., 0.]]), 2**64 - 1, dst)
        np.testing.assert_array_equal(dst, np.full_like(dst, 2**64 - 1))

    def test_streamed_mesh(self):
        mesh = np.array([[[4., 2., 7.5], [6., 2., 7.5], [4., 4., 7.5]]])
        dst = np.zeros((3, 3, 3))
        cp.open_backend().draw_into(mesh, 5., dst, origin=(4, 2, 7))
        for z in range(3):
            plane = np.zeros((1, 3, 3))
            cp.draw_into(mesh, 5., plane, origin=(4, 2, 7+z))
            np.testing.assert_array_equal(dst[z], plane[0])
        self.assertEqual(np.count_nonzero(dst), 16)
        cp.draw_into(mesh[:, :2].copy(), -1., dst, origin=(4, 2, 7))
        self.assertEqual(np.count_nonzero(dst == -1.), 6)

    def test_reject_before_write(self):
        dst = np.zeros((2, 2))
        pts = np.array([[0., 0.], [1., 1.]])
        for bad in (pts[:, ::-1], pts.astype('f4'), dst, np.zeros((2, 3)),
                    np.array([[0., 0.], [np.nan, 0.]])):
            with self.assertRaises(ValueError):
                cp.draw_into(bad, 1., dst)
        for origin in ((0,), (-1, 0), (0, 2**52)):
            with self.assertRaises(ValueError):
                cp.draw_into(pts, 1., dst, origin=origin)
        cp.draw_into(pts[:0], 1., dst)
        with self.assertRaises(ValueError):
            cp.draw_into(pts, 1., dst.T)
        dst.flags.writeable = False
        with self.assertRaises(ValueError):
            cp.draw_into(pts, 1., dst)
        np.testing.assert_array_equal(dst, 0)

    def test_order_and_direct_detector_output(self):
        points = np.array([[0., 0., 3.], [1., 1., 0.5]])
        self.assertEqual(cp.z_order(points), (0, 4, False))
        self.assertEqual(cp.sort_by_z_in_place(points), (0, 4, True))
        np.testing.assert_array_equal(points[:, 2], [0.5, 3.])
        points.flags.writeable = False
        with self.assertRaises(ValueError):
            cp.sort_by_z_in_place(points)
        self.assertEqual(cp.z_order(points[:0]), (0, 0, True))
        z, y, x = np.indices((4, 4, 4))
        records = np.empty(6, dtype=cp.critical_point_dtype())
        n, _ = cp.extrema_into((x-1.25)**2+(y-1.25)**2+(z-1.25)**2, records)
        self.assertEqual(n, 1)
        dst = np.zeros((1, 4, 4), dtype=np.int16)
        cp.draw_into(records[:n], 1, dst, origin=(0, 0, 1))
        self.assertEqual(dst.sum(), 1)
        self.assertEqual(dst[0, 1, 1], 1)
        self.assertEqual(cp.z_order(records[:n]), (1, 2, True))
        records[0]["kind"] = 9
        with self.assertRaises(ValueError):
            cp.draw_into(records[:1], 0, dst, origin=(0, 0, 1))
        self.assertEqual(dst.sum(), 1)

    def test_sort_preserves_stationary_records_and_mesh_winding(self):
        points = np.zeros(2, dtype=cp.critical_point_dtype())
        points["position"][:, 2] = [3., 1.]
        points["kind"] = [1, 2]
        points["eigenvalues"] = [[-1., -2., -3.], [7., 4., 1.]]
        mesh = np.array([[[1., 1., 4.], [0., 1., 4.], [2., 2., 4.]],
                         [[3., 3., 7.], [0., 0., 0.], [2., 2., 3.]]])
        for batch in (points, mesh, mesh[:, :2].copy()):
            original = batch.copy()
            self.assertFalse(cp.z_order(batch)[2])
            np.testing.assert_array_equal(batch, original)
            self.assertTrue(cp.sort_by_z_in_place(batch)[2])
            np.testing.assert_array_equal(batch, original[::-1])
