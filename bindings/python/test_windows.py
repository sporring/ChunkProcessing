"""Public dense and independently owned ZYX inputs."""
import unittest
import numpy as np
import chunkprocessing as cp


class Windows(unittest.TestCase):
    def test_periodic_filters(self):
        a = np.array([9, 2, 7, 5, 4], np.float32).reshape(5, 1, 1)
        owners = [p.copy() for p in np.split(a, 5)]
        w = cp.window(a.shape, owners)
        expected = np.array([4, 7, 5, 5, 5], a.dtype)
        out = np.empty_like(a)
        cp.median_into(a, 1, out, boundary="periodic")
        np.testing.assert_array_equal(out.ravel(), expected)
        w.median_into(0, 1, out[:1], boundary="periodic")
        self.assertEqual(out.item(0), 4)
        sigmas = (float(1 / np.sqrt(2 * np.log(2))), 0, 0)
        cp.gaussian_into(a, sigmas, out, radius=1, boundary="periodic")
        expected = (np.roll(a, 1) + 2 * a + np.roll(a, -1)) / 4
        np.testing.assert_allclose(out, expected)
        out.fill(77)
        w.gaussian_zyx_into(0, sigmas, out[:1], radius=1, boundary="periodic")
        self.assertEqual(out.item(0), expected.item(0))
        out.fill(77)
        with self.assertRaises(ValueError):
            cp.window(a.shape, owners[:2]).median_into(0, 1, out[:1], boundary="periodic")
        self.assertTrue(np.all(out == 77))

    def test_resize_labels_and_lifetime(self):
        src = np.array([0, 10, 20, 30], np.uint16).reshape(4, 1, 1)
        owners = [src[:1].copy(), src[1:3].copy(), src[3:].copy()]
        for a in owners:
            a.flags.writeable = False
        for parts in ([src], owners):
            w = cp.window(src.shape, parts)
            out = np.full((9, 1, 1), 99, src.dtype)
            self.assertIs(w.resize_into((7, 1, 1), 1, out[2:-2]).base, out)
            np.testing.assert_array_equal(out.ravel(), [99, 99, 5, 10, 15, 20, 25, 99, 99])
        clip = cp.open_backend().window(src.shape, owners[1:2], first_z=1)
        clip.resize_into((7, 1, 1), 2, out[3:6])
        with self.assertRaises(ValueError):
            clip.maximum_into(1, out[:1])
        self.assertEqual(out[0, 0, 0], 99)
        with self.assertRaises(ValueError):
            cp.window(src.shape, [src]).minimum_into(0, src)
        with self.assertRaises(ValueError):
            cp.window(src.shape, [src[::-1]]).minimum_into(0, out[:4])
        with self.assertRaises(ValueError):
            cp.window(src.shape, [src]).minimum_into(0, out[:4].reshape(2, 1, 2))
        a = np.array([[1, 0, 1], [1, 1, 1]], bool).reshape(2, 1, 3)
        labels = np.zeros(a.shape, np.int32)
        parents = np.zeros(4, np.uint32)
        w = cp.window(a.shape, [a[:1].copy(), a[1:].copy()])
        self.assertEqual(w.label_into(1, labels, parents), 1)
        np.testing.assert_array_equal(labels, a)
        with self.assertRaises(ValueError):
            cp.window(a.shape, [a[:1]]).label_into(1, labels, parents)
        np.testing.assert_array_equal(labels, a)

    def test_numerical_pairs(self):
        for dtype in (np.uint8, np.int8, np.uint16, np.int16, np.uint32, np.int32,
                      np.float32, np.float64):
            a = (np.arange(100) % 17).reshape(5, 4, 5).astype(dtype)
            w = cp.window(a.shape, [a[:2].copy(), a[2:3].copy(), a[3:].copy()])
            weights = np.arange(3, dtype=np.float64 if dtype == np.float64 else np.float32).reshape(3, 1, 1)
            for op, args, kw in [
                ("maximum_into", (), {}), ("minimum_into", (), {}),
                ("median_into", (1,), {"scratch":np.empty(27, dtype)}),
                ("gaussian_zyx_into", ((1., 1., 1.),), {"radius":(1, 1, 1), "scratch":np.empty(40, dtype)}),
                ("correlate_into", (weights,), {}), ("convolve_into", (weights,), {}),
                ("threshold_into", (9,), {}),
            ]:
                with self.subTest(op=op, dtype=dtype):
                    ref = np.empty(a.shape, bool if op == "threshold_into" else dtype)
                    b = np.empty_like(ref[1:-1])
                    getattr(cp, op)(a, *args, ref, **kw)
                    self.assertIs(getattr(w, op)(1, *args, b, **kw), b)
                    np.testing.assert_array_equal(b, ref[1:-1])
        a = np.arange(75, dtype=np.float32).reshape(3, 5, 5)
        w = cp.window(a.shape, [a[:1], a[1:]])
        for op, n in [("gradient3_into", 3), ("hessian3_into", 6),
                      ("laplacian_into", 1), ("sobel3_into", 1)]:
            ref = [np.empty_like(a) for _ in range(n)]
            out = [np.empty_like(a[1:2]) for _ in range(n)]
            getattr(cp, op)(a, ref if n > 1 else ref[0])
            getattr(w, op)(1, out if n > 1 else out[0])
            for x, y in zip(ref, out):
                np.testing.assert_array_equal(x[1:2], y)
        with self.assertRaises(ValueError):
            w.gradient3_into(1, [out[0]] * 3)
        cp.derivative_into(a, 2, 1, ref[0])
        self.assertEqual(ref[0][1, 2, 2], 1)
        cp.crop_into(a, (1, 0, 0), out[0])
        np.testing.assert_array_equal(out[0], a[1:2])

    def test_many_owners(self):
        a = np.arange(70, dtype=np.uint16).reshape(-1, 1, 1)
        owners = [p.copy() for p in np.split(a, len(a))]
        out = np.empty_like(a)
        w = cp.window(a.shape, owners)
        w.maximum_into(0, out)
        np.testing.assert_array_equal(out[:-1], a[1:])
        self.assertEqual(out[-1, 0, 0], 69)
        owners[0].resize((1, 1), refcheck=False)
        with self.assertRaises(ValueError):
            w.maximum_into(0, out)

    def test_exact_wide_and_mask(self):
        for dtype in (np.int64, np.uint64, np.bool_):
            level = (1 << 60) if dtype != np.bool_ else False
            a = np.array([level, level + 1, level], dtype).reshape(3, 1, 1)
            if dtype == np.bool_:
                a.view(np.uint8)[1] = 128
            w = cp.window(a.shape, [a[:1], a[1:]])
            dst = np.empty_like(a)
            bits = np.empty(a.shape, bool)
            w.threshold_into(0, level, bits)
            np.testing.assert_array_equal(bits.ravel(), [False, True, False])
            w.maximum_into(0, dst)
            np.testing.assert_array_equal(dst, level + 1)
            w.median_into(0, 1, dst)
            np.testing.assert_array_equal(dst, level)
            self.assertEqual(w.label_into(1, np.empty(a.shape, np.int32), np.empty(3, np.uint32)), 1)
            if dtype == np.bool_:
                w.resize_into(a.shape, 0, dst, mode="nearest")
                np.testing.assert_array_equal(dst.view(np.uint8).ravel(), [0, 1, 0])

    def test_scales_distance_and_edits(self):
        a = np.arange(60, dtype=np.float32).reshape(5, 3, 4)
        w = cp.window(a.shape, [a[:2], a[2:]])
        scale = (0.8, 1)
        n = cp.structure_tensor_workspace_len(a.shape, 0, 5, scale, scale)
        work = np.empty(n, np.float32)
        ref = [np.empty_like(a) for _ in range(6)]
        out = [np.full_like(a[1:3], 99) for _ in range(6)]
        cp.structure_tensor_into(a, scale, scale, work, ref)
        m = cp.structure_tensor_workspace_len(a.shape, 1, 2, scale, scale)
        with self.assertRaises(ValueError):
            w.structure_tensor_into(1, scale, scale, work[:m-1], out)
        for field in out:
            np.testing.assert_array_equal(field, 99)
        w.structure_tensor_into(1, scale, scale, work[:m], out)
        for x, y in zip(ref, out):
            np.testing.assert_array_equal(x[1:3], y)
        identity = np.eye(3, 4)
        cp.affine_into(a, identity, -2, ref[0])
        w.affine_into(1, identity, -2, out[0])
        np.testing.assert_array_equal(ref[0][1:3], out[0])
        self.assertEqual(out[0][0, 0, -1], -2)
        taps = np.array([2, 1, -3], np.float32)
        for axis in range(3):
            cp.convolve_axis_into(a, axis, taps, ref[0])
            w.convolve_axis_into(1, axis, taps, out[0])
            np.testing.assert_array_equal(ref[0][1:3], out[0])
        mask = np.zeros(a.shape, np.uint8)
        mask[2, 1, 2] = 1
        w = cp.window(mask.shape, [mask[:2], mask[2:]])
        scratch = [np.empty(n) for n in cp.signed_distance_workspace(a.shape, 5, 2)]
        cp.signed_distance_into(mask, 2, *scratch, ref[0])
        w.signed_distance_into(1, 2, *scratch, out[0])
        np.testing.assert_array_equal(ref[0][1:3], out[0])
        self.assertEqual(out[0][1, 1, 2], -1)
        length = cp.label_workspace_len(a.shape, 1)
        loans = [np.empty(a.size, np.uint32), np.empty(length, np.uint32), np.empty(length, np.uint64)]
        dst = np.empty_like(mask)
        cp.edit_into(mask, 1, *loans, dst)
        np.testing.assert_array_equal(dst, 0)
        w.edit_into(0, *loans, dst)
        np.testing.assert_array_equal(dst, mask)


    def test_fill_holes_across_slab_boundary(self):
        mask = np.full((4, 3, 5), 37, np.uint8)
        mask[1:3, 1, 2] = 0
        mask[0, 0, 0] = 0
        expected = mask.copy()
        expected[1:3, 1, 2] = 7
        length = cp.label_workspace_len(mask.shape, 1)
        loans = [np.empty(mask.size, np.uint32), np.empty(length, np.uint32), np.empty(length, np.uint64)]
        dst = np.empty_like(mask)
        cp.edit_into(mask, 2, *loans, dst, fill=7)
        np.testing.assert_array_equal(dst, expected)
        slabs = [mask[:2].copy(), mask[2:].copy()]
        w = cp.window(mask.shape, slabs)
        dst.fill(99)
        w.edit_into(2, *loans, dst, fill=7)
        np.testing.assert_array_equal(dst, expected)
        np.testing.assert_array_equal(np.concatenate(slabs), mask)


if __name__ == "__main__":
    unittest.main()
