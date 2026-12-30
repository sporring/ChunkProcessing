"""Planar rank is determined by the descriptor, including at the frame."""
import unittest
from unittest.mock import patch

import chunkprocessing as cp
import numpy as np


class Planar(unittest.TestCase):
    def test_dense_label_borrows_complete_x_rows(self):
        src = np.array([[1, 0, 0, 1, 0], [0, 1, 0, 1, 1]], dtype="u1")
        src.flags.writeable = False
        lib = cp._library()
        for connectivity, expected in [
            (1, [[1, 0, 0, 2, 0], [0, 3, 0, 2, 2]]),
            (2, [[1, 0, 0, 2, 0], [0, 1, 0, 2, 2]]),
        ]:
            for image in (src, src[None], src.reshape(2, 1, 5)):
                labels = np.full(image.shape, -1, dtype="i4")
                parents = np.empty(
                    cp.label_workspace_len(image.shape, connectivity), "u4"
                )
                with patch.object(
                    lib, "cp_v1_label_u8", wraps=lib.cp_v1_label_u8
                ) as call:
                    count = cp.label_into(image, connectivity, labels, parents)
                self.assertEqual(call.call_count, 1)
                args = call.call_args.args
                self.assertEqual(
                    args[:3], (1, 2, 5) if image.ndim == 2 else image.shape
                )
                self.assertEqual(
                    (args[3], args[7], args[9]),
                    (image.ctypes.data, labels.ctypes.data, parents.ctypes.data),
                )
                self.assertEqual(count, np.max(expected))
                np.testing.assert_array_equal(labels.reshape(src.shape), expected)
        with self.assertRaises(ValueError):
            cp.label_into(src, 3, labels.reshape(src.shape), parents)

    def test_derivatives_and_tensor(self):
        y, x = np.indices((7, 9), dtype=np.float32)
        a = x + 2*y
        a.flags.writeable = False
        dx, dy, tmp = [np.empty_like(a) for _ in range(3)]
        self.assertIs(cp.gradient2_into(a, (dx, dy))[0], dx)
        np.testing.assert_array_equal(dx[1:-1, 1:-1], 1)
        np.testing.assert_array_equal(dy[1:-1, 1:-1], 2)
        cp.derivative_into(a, 0, 1, tmp)
        self.assertEqual(tmp[3, 4], 2)
        cp.sobel2_into(a, tmp)
        self.assertAlmostEqual(tmp[3, 4], np.sqrt(20), places=5)
        cp.hessian2_into(x*x + x*y + 2*y*y, (dx, dy, tmp))
        self.assertEqual([v[3, 4] for v in (dx, dy, tmp)], [2, 1, 4])
        cp.laplacian_into(x*x+y*y, tmp)
        self.assertEqual(tmp[3, 4], 4)
        scale = (0., 0)
        n = cp.structure_tensor_workspace_len(a.shape, 0, 7, scale, scale)
        work = np.empty(n, 'f4')
        cp.structure_tensor_into(a, scale, scale, work, (dx, dy, tmp))
        self.assertEqual([v[3, 4] for v in (dx, dy, tmp)], [1, 2, 4])
        dst = np.full_like(a, 33)
        for action in (lambda: cp.gradient2_into(a, (dst, dst)),
                       lambda: cp.gradient3_into(a, (dst, dx, dy)),
                       lambda: cp.gradient2_into(a[None], (dst[None], dx[None])),
                       lambda: cp.derivative_into(a, 2, 1, dst),
                       lambda: cp.structure_tensor_into(a, scale, scale, work[:-1], (dst, dx, dy))):
            with self.assertRaises((ValueError, RuntimeError)):
                action()
            self.assertTrue(np.all(dst == 33))

    def test_filters(self):
        a = np.arange(25, dtype='f4').reshape(5, 5)
        out = np.empty_like(a)
        k = np.array([[1., 0., 0.]], 'f4')
        for fn, v in [(cp.correlate_into, 11), (cp.convolve_into, 13)]:
            self.assertIs(fn(a, k, out), out)
            self.assertEqual(out[2, 2], v)
        cp.convolve_axis_into(a, 1, k.ravel(), out)
        self.assertEqual(out[2, 2], 13)
        for fn, v in [(cp.maximum_into, 18), (cp.minimum_into, 6)]:
            fn(a, out)
            self.assertEqual(out[2, 2], v)
        cp.median_into(a, 1, out)
        self.assertEqual(out[2, 2], 12)
        cp.box_into(a, (1, 1), out)
        self.assertAlmostEqual(out[2, 2], 12, places=5)
        dst = np.empty((3, 3), 'f4')
        cp.crop_into(a, (1, 1), dst)
        np.testing.assert_array_equal(dst, a[1:-1, 1:-1])
        cp.resize_into(a, dst)
        np.testing.assert_array_equal(dst, a[::2, ::2])
        cp.affine_into(a, [[1,0,1],[0,1,1]], 0., dst)
        np.testing.assert_array_equal(dst, a[1:-1, 1:-1])
        with self.assertRaises(ValueError):
            cp.convolve_into(a, k[None], out)

    def test_objects(self):
        a = np.array([[0,7,0,0],[7,7,7,7]], 'u1')
        dst = np.empty_like(a)
        labels = np.empty(a.size, 'u4')
        parents = np.empty(5, 'u4')
        sizes = np.empty(5, 'u8')
        for src, out in [(a, dst),(a[None], dst[None])]:
            cp.edit_into(src, 1, labels, parents, sizes, out, fill=9)
            np.testing.assert_array_equal(dst, [[9,7,0,0],[7,7,7,7]] if src.ndim == 2 else a)
        n, m = cp.signed_distance_workspace(a.shape, 2, 4)
        d = np.empty(a.shape, 'f4')
        cp.signed_distance_into(a, 4, np.empty(n), np.empty(m), d)
        self.assertEqual(d[1, 1], -np.sqrt(np.float32(2)))
        self.assertEqual(d[0, 0], 1)
        a.fill(1)
        cp.signed_distance_into(a, 4, np.empty(n), np.empty(m), d)
        self.assertTrue(np.isnan(d).all())

    def test_points(self):
        y,x = np.indices((6,7))
        a = (x-2.25)**2 + 2*(y-2.5)**2
        out = np.zeros(40, dtype=cp.critical_point_dtype(2))
        n, nxt = cp.extrema_into(a, out)
        self.assertEqual((n,nxt), (1,None))
        np.testing.assert_array_equal(out['position'][0], [2.25,2.5])
        np.testing.assert_array_equal(out['eigenvalues'][0], [4,2])
        np.testing.assert_array_equal(cp.hessian_at(a, (2.25,2.5)), [2,0,4])
        peaks = np.zeros((6,7), 'f4')
        peaks[3,2] = 7
        pts = np.empty((42,2), np.uintp)
        self.assertEqual(cp.fast_extrema_into(peaks,'maximum',1,pts), (1,None))
        np.testing.assert_array_equal(pts[0], [2,3])
        self.assertEqual(cp.scale_extrema_into(peaks, peaks/2, None,1,pts), (1,None))
        z = np.zeros((4,6,7), 'f4')
        z[2] = peaks
        xyz = np.empty((168,3), np.uintp)
        self.assertEqual(cp.fast_extrema_into(z,'maximum',1,xyz), (1,None))
        np.testing.assert_array_equal(xyz[0], [2,3,2])

    def test_fields(self):
        x,y,z = [np.full((2,4), n, 'f4') for n in (3,4,0)]
        a,b = np.empty_like(x), np.empty_like(x)
        cp.magnitude2_into((x,y),a)
        np.testing.assert_array_equal(a,5)
        cp.squared_magnitude2_into((x,y),a)
        np.testing.assert_array_equal(a,25)
        cp.dot2_into((x,y),(2.,-1.),a)
        np.testing.assert_array_equal(a,2)
        cp.project2_into((x,y),((0,1),(1,0)),(a,b))
        np.testing.assert_array_equal(a,y)
        np.testing.assert_array_equal(b,x)
        cp.harris_response2_into((x,z,y),0.,a)
        np.testing.assert_array_equal(a,12)
        cp.forstner_response2_into((x,z,y),b)
        np.testing.assert_allclose(b,12/7)
        with self.assertRaises((ValueError,RuntimeError)):
            cp.magnitude2_into((x,y),x)

    def test_fft(self):
        a = np.arange(15,dtype='f4').reshape(3,5)
        for real in (True,False):
            src = a if real else a.astype('c8')
            out = np.empty((3,3) if real else a.shape, 'c8')
            dst = np.empty_like(src)
            with cp.fft_plan(a.shape,real=real) as p:
                p.forward_into(src,out)
                np.testing.assert_allclose(out,(np.fft.rfft2 if real else np.fft.fft2)(src), atol=2e-5)
                p.inverse_into(out,dst)
                np.testing.assert_allclose(dst,src,atol=2e-5)

    def test_strips_and_disks(self):
        y, x = np.indices((7, 9), dtype=np.float32)
        a = x + 2*y
        w = cp.window(a.shape, [a[:3].copy(), a[3:].copy()])
        dx, dy = np.empty_like(a[2:4]), np.empty_like(a[2:4])
        w.gradient2_into(2, (dx, dy))
        np.testing.assert_array_equal(dx[:,1:-1], 1)
        np.testing.assert_array_equal(dy, 2)
        mask = np.ones((7, 9), np.uint8)
        out = np.empty_like(mask)
        cp.disk_into(mask, "minimum", 1, out)
        np.testing.assert_array_equal(out[1:-1,1:-1], 1)
        self.assertEqual(out[0,4], 0)
        packed, dest, scratch = [cp.PackedMask.empty(mask.shape) for _ in range(3)]
        cp.pack_mask_into(mask.view(np.bool_), packed)
        cp.packed_zonohedral_into(packed, "erode", 1, dest, scratch=scratch)
        cp.unpack_mask_into(dest, out.view(np.bool_))
        self.assertEqual(out[3,4], 1)
        np.testing.assert_array_equal(out, (y < 6) & (x > 0))

    def test_box_workspace_volume(self):
        src = np.ones((5, 6, 7), np.float32)
        dst = np.full_like(src, -1)
        with self.assertRaises(ValueError):
            cp.box_into(src, 2, dst, scratch=np.empty(6*6*7-1, np.float32))
        self.assertTrue((dst == -1).all())
        cp.box_into(src, 2, dst)
        self.assertAlmostEqual(dst[2, 2, 2], 1)
        self.assertAlmostEqual(dst[0, 0, 0], 27/125)

    def test_strip_support_and_guards(self):
        image = np.arange(11*9, dtype=np.float32).reshape(11, 9)
        image[5, 5] += 30
        strips = (image[1:4].copy(), image[4:6].copy(), image[6:10].copy())
        for part in strips:
            part.flags.writeable = False
        window = cp.window(image.shape, strips, first_y=1)
        guarded = np.full((3, 5, 9), -10, np.float32)
        scale = (0.75, 1)
        whole = tuple(np.empty_like(image) for _ in range(3))
        rows = tuple(a[1:-1] for a in guarded)
        size = cp.structure_tensor_workspace_len(image.shape, 4, 3, scale, scale)
        work = np.empty(size, np.float32)
        n = cp.structure_tensor_workspace_len(image.shape, 0, 11, scale, scale)
        cp.structure_tensor_into(image, scale, scale, np.empty(n, np.float32), whole)
        window.structure_tensor_into(4, scale, scale, work, rows)
        for actual, expected in zip(rows, whole):
            np.testing.assert_array_equal(actual, expected[4:7])
        cp.hessian2_into(image, whole)
        window.hessian2_into(4, rows)
        for actual, expected in zip(rows, whole):
            np.testing.assert_array_equal(actual, expected[4:7])
        np.testing.assert_array_equal(guarded[:, (0, -1)], -10)
        before = guarded.copy()
        with self.assertRaises((ValueError, RuntimeError)):
            window.gradient2_into(1, rows[:2])  # missing row zero
        np.testing.assert_array_equal(before, guarded)
        np.testing.assert_array_equal(np.concatenate(strips), image[1:10])
        with self.assertRaises(ValueError):
            cp.window(image.shape, strips, first_z=1)

    def test_mask_seams(self):
        mask = np.ones((8, 11), np.uint8)
        mask[:3, 2] = 0
        mask[3:7, 5] = 0
        window = cp.window(mask.shape, (mask[:1].copy(), mask[1:5].copy(), mask[5:].copy()))
        dst = np.empty_like(mask)
        count = cp.label_workspace_len(mask.shape, 1)
        window.edit_into(3, np.empty(mask.size, np.uint32), np.empty(count, np.uint32),
                         np.empty(count, np.uint64), dst, fill=7)
        expected = mask.copy()
        expected[:3, 2] = 7
        np.testing.assert_array_equal(dst, expected)
        dist = np.empty(mask.shape, np.float32)
        n, m = cp.signed_distance_workspace(mask.shape, 8, 2)
        cp.signed_distance_into(mask, 2, np.empty(n), np.empty(m), dist)
        rows = np.empty_like(dist[4:6])
        n, m = cp.signed_distance_workspace(mask.shape, 2, 2)
        window.signed_distance_into(4, 2, np.empty(n), np.empty(m), rows)
        np.testing.assert_array_equal(rows, dist[4:6])
