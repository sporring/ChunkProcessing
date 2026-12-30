import unittest

import numpy as np
import chunkprocessing as cp


class Stationary(unittest.TestCase):
    def test_quadratic(self):
        z, y, x = np.indices((6, 6, 6))
        field = (x - 2.25)**2 + 2*(y - 2.5)**2 + 3*(z - 3.75)**2
        for dtype in ("f4", "f8"):
            src = field.astype(dtype)
            out = np.zeros(8, dtype=cp.critical_point_dtype())
            out["kind"] = 99
            start = 0
            points = []
            while start is not None:
                n, start = cp.extrema_into(src, out[1:7], start)
                points.extend(out[1:1+n].copy())
            self.assertEqual(len(points), 1)
            self.assertEqual(points[0]["kind"], 2)
            np.testing.assert_array_equal(points[0]["position"], [2.25, 2.5, 3.75])
            np.testing.assert_array_equal(points[0]["eigenvalues"], [6, 4, 2])
            self.assertEqual(out[0]["kind"], 99)
            self.assertEqual(out[-1]["kind"], 99)
            h = cp.hessian_at(src, points[0]["position"])
            np.testing.assert_array_equal(h, [2, 0, 0, 4, 0, 6])
            self.assertEqual(cp.determinant(h), 48)
            self.assertEqual(cp.trace(h), 12)
            np.testing.assert_array_equal(src, field)
            with self.assertRaises(ValueError):
                cp.extrema_into(src, out[:5])
            with self.assertRaises(ValueError):
                cp.extrema_into(src[:, :, ::-1], out)
            with self.assertRaises(ValueError):
                cp.hessian_at(src, [0, 0, 0])

    def test_intersections_and_transforms(self):
        a = np.array([[[0., 0.], [2., 1.]]])
        b = np.array([[[1., -1.], [1., 1.]]])
        dst = np.empty((1, 2))
        self.assertEqual(cp.intersect_lines_into(a, b, dst), (1, None))
        np.testing.assert_array_equal(dst[0], [1, 0.5])
        with self.assertRaises(ValueError):
            cp.intersect_lines_into(a, b, a[0])
        t = np.array([[[0.,0.,0.],[2.,0.,0.],[0.,2.,0.]]])
        u = np.array([[[0.5,0.,-1.],[0.5,0.,1.],[0.5,3.,0.]]])
        lines = np.empty((1,2,3))
        self.assertEqual(cp.intersect_surfaces_into(t,u,lines),(1,None))
        np.testing.assert_array_equal(lines[0], [[0.5,0.,0.],[0.5,1.5,0.]])
        points = np.empty((1,3))
        self.assertEqual(cp.intersect_line_surface_into(u[:,:2],t,points),(1,None))
        np.testing.assert_array_equal(points, [[0.5,0.,0.]])
        m = np.eye(3,4)
        m[0,3] = 4.
        self.assertIs(cp.transform_in_place(lines,m),lines)
        np.testing.assert_array_equal(lines[0,:,0], [4.5,4.5])
        self.assertEqual(cp.determinant(np.eye(3)),1.)
        with self.assertRaises(ValueError):
            cp.transform_in_place(m.ravel()[:9].reshape(3,3),m)
        a.flags.writeable = False
        with self.assertRaises(ValueError):
            cp.transform_in_place(a,np.eye(2,3))

    def test_plane_seams_and_aliasing(self):
        z, y, x = np.indices((6, 5, 6))
        for dtype in ("u1", "i1", "u2", "i2", "u4", "i4", "f4", "f8"):
            src = ((x-2)**2 + (y-2)**2 + (z-3)**2).astype(dtype)
            out = np.empty(24, dtype=cp.critical_point_dtype())
            self.assertEqual(cp.extrema_into(src, out), (1, None))
            expected = out[:1].copy()
            np.testing.assert_array_equal(expected["position"], [[2., 2., 3.]])
            for layer in (1, 2, 3):
                planes = [a[None].copy() for a in src[layer-1:layer+3]]
                window = cp.window(src.shape, planes, first_z=layer-1)
                n, next_cell = window.extrema_into(layer, out)
                self.assertIsNone(next_cell)
                self.assertEqual(n, int(layer == 3))
                if n:
                    np.testing.assert_array_equal(out[:n], expected)
                    h = window.hessian_at((2, 2, 3))
                    np.testing.assert_array_equal(h, [2, 0, 0, 2, 0, 2])
            thick = cp.window(src.shape, [src[:3], src[3:]])
            self.assertEqual(thick.extrema_into(3, out), (1, None))
            np.testing.assert_array_equal(out[:1], expected)
            with self.assertRaises(ValueError):
                cp.window(src.shape, planes[:3], first_z=2).extrema_into(3, out)
        alias = src.ravel()[:42].view(cp.critical_point_dtype())
        before = src.copy()
        with self.assertRaises(ValueError):
            cp.extrema_into(src, alias)
        np.testing.assert_array_equal(before, src)

    def test_pair_resume(self):
        a = np.array([[[0., 0.], [1., 1.]]])
        b = np.array([[[0.25, 0.], [0.25, 1.]], [[0.75, 0.], [0.75, 1.]]])
        dst = np.empty((1, 2))
        self.assertEqual(cp.intersect_lines_into(a, b, dst), (1, 1))
        np.testing.assert_array_equal(dst, [[0.25, 0.25]])
        self.assertEqual(cp.intersect_lines_into(a, b, dst, 1), (1, None))
        np.testing.assert_array_equal(dst, [[0.75, 0.75]])

    def test_multiple_roots_against_independent_barycentric_systems(self):
        # Build each tetrahedron by advancing the three axes in every order.
        # Solve all four barycentric equations directly with LAPACK.
        from itertools import permutations

        src = np.random.default_rng(77).normal(size=(6, 7, 8))
        g = np.stack(np.gradient(src)[::-1], axis=-1)
        expected = []
        counts = []
        for cell in np.ndindex(tuple(n - 3 for n in src.shape)):
            before = len(expected)
            for axes in permutations(range(3)):
                vertices = np.tile(np.array(cell) + 1, (4, 1))
                for i, axis in enumerate(axes):
                    vertices[i + 1:, axis] += 1
                system = np.vstack((g[tuple(vertices.T)].T, np.ones(4)))
                weights = np.linalg.solve(system, [0., 0., 0., 1.])
                if np.all(weights >= 0):
                    expected.append(weights @ vertices[:, ::-1])
            counts.append(len(expected) - before)
        self.assertGreater(max(counts), 1)
        dst = np.empty(6, dtype=cp.critical_point_dtype())
        batches = []
        first = 0
        while first is not None:
            n, first = cp.extrema_into(src, dst, first)
            batches.append(dst[:n].copy())
        actual = np.concatenate(batches)
        self.assertEqual(len(actual), len(expected))
        positions = sorted(map(tuple, actual["position"]))
        np.testing.assert_allclose(positions, sorted(map(tuple, expected)), atol=1e-12, rtol=0)
        for hit in actual:
            a, b, c, d, e, f = cp.hessian_at(src, hit["position"])
            values = np.linalg.eigvalsh([[a,b,c],[b,d,e],[c,e,f]])
            np.testing.assert_allclose(hit["eigenvalues"], values[::-1], atol=1e-12, rtol=0)
