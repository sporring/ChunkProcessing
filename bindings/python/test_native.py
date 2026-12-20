"""Run against the explicit release library. No qim3d import needed."""

import gc
import json
import os
import unittest
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import _native as cp
import chunkprocessing as volume
import numpy as np

FIXTURES = Path(__file__).resolve().parents[2] / "tests" / "fixtures"
LIB = cp.load(os.environ["CHUNKPROCESSING_LIB"])


class TestNative(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(LIB, "expected the v1 library")

    def test_strict_direct_bool(self):
        case = json.loads((FIXTURES / "threshold-u16.json").read_text())
        x = np.array(case["input"], dtype=np.uint16).reshape(case["shape_zyx"])
        x.flags.writeable = False
        expected = np.array(case["qim3d_bool"]).reshape(x.shape)
        raw = np.full(x.size + 2, 77, dtype=np.uint8)
        out = raw[1:-1].view(np.bool_).reshape(x.shape)
        with patch.object(LIB, "cp_v1_threshold", wraps=LIB.cp_v1_threshold) as call:
            self.assertIs(cp.threshold(LIB, x, case["threshold"], out), out)
            self.assertEqual(call.call_args.args[0], x.ctypes.data)
            self.assertEqual(call.call_args.args[4], out.ctypes.data)
        np.testing.assert_array_equal(out, expected, strict=True)
        np.testing.assert_array_equal(raw[1:-1], expected.astype("u1").ravel())
        self.assertEqual(raw[[0, -1]].tolist(), [77, 77])
        np.testing.assert_array_equal(x.ravel(), case["input"])
        np.testing.assert_array_equal(cp.threshold(LIB, x, 256), expected, strict=True)
        self.assertEqual(cp.threshold(LIB, x[:0], 256).size, 0)

    def test_fallback_and_invalid_destinations(self):
        x = np.arange(6, dtype=np.uint16).reshape(2, 3)
        out = np.ones_like(x, dtype=bool)
        self.assertIsNone(cp.load(FIXTURES / "absent"))
        self.assertIs(cp.threshold(None, x, 3, out), NotImplemented)
        for a in (
            x.T,
            x[:, ::-1],
            x.astype(">u2" if np.little_endian else "<u2"),
            x.astype("f4"),
            x.view(np.ma.MaskedArray),
        ):
            self.assertIs(cp.threshold(LIB, a, 3, out), NotImplemented)
        for level in (-1, 2.5, 65536):
            self.assertIs(cp.threshold(LIB, x, level, out), NotImplemented)
        self.assertTrue(out.all())
        for bad in (out.T, out.view("u1"), out[:, ::-1], out.ravel()[:2]):
            with self.assertRaises(ValueError):
                cp.threshold(LIB, x, 3, bad)
        out.flags.writeable = False
        with self.assertRaises(ValueError):
            cp.threshold(LIB, x, 3, out)
        with self.assertRaisesRegex(ValueError, "overlap"):
            cp.threshold(LIB, x, 3, x.view("?").ravel()[:6].reshape(x.shape))
        np.testing.assert_array_equal(x.ravel(), np.arange(6))

    def test_maximum(self):
        x = np.zeros((3, 5, 7), dtype=np.uint16)
        x[1, 2, 3] = 65535
        expected = np.zeros_like(x)
        expected[:, 1:4, 2:5] = 65535
        guard = np.full(x.size + 2, 55, dtype=x.dtype)
        dst = guard[1:-1].reshape(x.shape)
        self.assertIs(cp.maximum(LIB, x, 3, output=dst), dst)
        np.testing.assert_array_equal(dst, expected, strict=True)
        np.testing.assert_array_equal(cp.maximum(LIB, x, 3), expected, strict=True)
        self.assertEqual(guard[[0, -1]].tolist(), [55, 55])
        for lib, src, size in [
            (None, x, 3),
            (LIB, x, 5),
            (LIB, x.T, 3),
            (LIB, x.astype("f4"), 3),
            (LIB, x[None], 3),
        ]:
            self.assertIs(cp.maximum(lib, src, size), NotImplemented)
        with self.assertRaises(ValueError):
            cp.maximum(LIB, x, 3, output=x)
        with self.assertRaises(ValueError):
            cp.maximum(LIB, x, 3, output=dst[:, :, ::-1])
        self.assertEqual(np.count_nonzero(x), 1)

    def test_batch_is_one_call(self):
        for case in json.loads((FIXTURES / "maximum.json").read_text()):
            shape = case["shape_zyx"]
            if "input" in case:
                src = np.array(case["input"], dtype="u2").reshape(shape)
                expected = np.array(case["expected"], dtype="u2").reshape(shape)
            else:
                src = np.zeros(shape, dtype="u2")
                src[tuple(case["impulse_zyx"])] = case["value"]
                expected = np.zeros_like(src)
                expected[tuple(map(slice, *case["expected_box_zyx"]))] = case["value"]
            out = np.empty_like(src)
            src.flags.writeable = False
            with patch.object(
                LIB, "cp_v1_maximum_volume_u16", wraps=LIB.cp_v1_maximum_volume_u16
            ) as call:
                self.assertIs(cp.maximum(LIB, src, 3, output=out), out)
                call.assert_called_once_with(
                    *shape, src.ctypes.data, src.size, out.ctypes.data, out.size
                )
            np.testing.assert_array_equal(out, expected)
            with (
                patch.object(LIB, "cp_v1_maximum_volume_u16", return_value=3),
                self.assertRaises(RuntimeError),
            ):
                cp.maximum(LIB, src, 3, output=out)

    def test_full_volume_only(self):
        self.assertFalse(hasattr(cp, "maximum_u16_slabs_into"))
        self.assertFalse(hasattr(cp, "convolve_plane_into"))
        self.assertFalse(any("slab" in name or "plane" in name for name in volume.__all__))
        a = np.arange(60, dtype="u2").reshape(3, 4, 5)
        a.flags.writeable = False
        for fn, name, extreme in [
            (volume.maximum_u16_into, "cp_v1_maximum_volume_u16", max),
            (volume.minimum_u16_into, "cp_v1_minimum_volume_u16", min),
        ]:
            out = np.empty_like(a)
            with patch.object(LIB, name, wraps=getattr(LIB, name)) as call:
                self.assertIs(fn(a, out), out)
                call.assert_called_once_with(
                    *a.shape, a.ctypes.data, a.size, out.ctypes.data, out.size
                )
            for z, y, x in np.ndindex(a.shape):
                region = a[max(0, z - 1) : z + 2, max(0, y - 1) : y + 2, max(0, x - 1) : x + 2]
                self.assertEqual(out[z, y, x], extreme(region.flat))
            with self.assertRaises(ValueError):
                fn(list(a), out)
        mask = np.empty(a.shape, dtype=bool)
        self.assertIs(volume.threshold_u16_into(a, 33, mask), mask)
        np.testing.assert_array_equal(mask, a > 33)
        self.assertEqual(volume.threshold_u16_into(a[:0], 33, mask[:0]).size, 0)
        np.testing.assert_array_equal(cp.minimum(LIB, a, 3), out)

    def test_volume_median(self):
        for dtype in ("u1", "u2", "i4", "f4"):
            for dims in [(5, 1, 1), (1, 5, 1), (1, 1, 5)]:
                src = np.array([7, 1, 6, 9, 2], dtype=dtype).reshape(dims)
                src.flags.writeable = False
                storage = np.full(7, 77, dtype=dtype)
                out = storage[1:-1].reshape(dims)
                scratch = np.full(4, 99, dtype=dtype)
                for mode, first in [("reflect", 7), ("zero", 1)]:
                    self.assertIs(volume.median_into(src, 1, out, mode=mode, scratch=scratch), out)
                    np.testing.assert_array_equal(storage, [77, first, 6, 6, 6, 2, 77])
                    self.assertEqual(scratch[-1], 99)
                before = storage.copy()
                for bad in (scratch[:2], out.ravel(), scratch[::-1]):
                    with self.assertRaises(ValueError):
                        volume.median_into(src, 1, out, scratch=bad)
                    np.testing.assert_array_equal(storage, before)
            a = np.full((1, 1, 1), 7, dtype=dtype)
            b = np.zeros_like(a)
            volume.median_into(a, 31, b, scratch=np.empty(1, dtype=dtype))
            self.assertEqual(b.item(), 7)
        a = np.arange(27, dtype="u2").reshape(3, 3, 3)
        out = np.empty_like(a)
        volume.median_into(a, 2, out)
        padded = np.pad(a, 2, mode="symmetric")
        for z, y, x in np.ndindex(a.shape):
            self.assertEqual(out[z, y, x], np.median(padded[z : z + 5, y : y + 5, x : x + 5]))

    def test_volume_resize(self):
        row = np.arange(1, 4, dtype="f4").reshape(1, 1, 3)
        for mode in ("linear", "nearest"):
            dst = np.empty((1, 3, 3), dtype="f4")
            self.assertIs(volume.resize_into(row, dst, mode=mode), dst)
            np.testing.assert_array_equal(dst, np.broadcast_to(row, dst.shape))
            volume.resize_into(np.full((1, 1, 1), 7, dtype="f4"), dst, mode=mode)
            self.assertTrue((dst == 7).all())
            with self.assertRaises(ValueError):
                volume.resize_into(row, row, mode=mode)

    def test_volume_gaussian(self):
        for case in json.loads((FIXTURES / "gaussian-3d.json").read_text()):
            src = np.array(case["input"], dtype=case["dtype"]).reshape(case["shape_zyx"])
            dst = np.full_like(src, 77)
            work = np.empty(2 * src.shape[1] * src.shape[2], dtype=src.dtype)
            with self.assertRaises(ValueError):
                volume.gaussian_zyx_into(src, 1.0, dst, scratch=work[:-1])
            self.assertTrue((dst == 77).all())
            self.assertIs(
                volume.gaussian_zyx_into(
                    src, case["sigma_zyx"], dst, radius=case["radius_zyx"], scratch=work
                ),
                dst,
            )
            expected = np.array(case["qim3d"], dtype=src.dtype).reshape(src.shape)
            if src.dtype == np.uint16:
                np.testing.assert_array_equal(dst, expected)
            else:
                np.testing.assert_allclose(dst, expected, rtol=1e-6, atol=1e-6)
            volume.gaussian_zyx_into(src, 0.0, dst)
            np.testing.assert_array_equal(dst, src)
        a = np.array([0x80000000, 0x7FA12345], dtype="u4").view("f4").reshape(1, 1, 2)
        b = np.empty_like(a)
        volume.gaussian_zyx_into(a, -0.0, b)
        np.testing.assert_array_equal(a.view("u4"), b.view("u4"))

    def test_dense_convolution(self):
        cases = json.loads((FIXTURES / "convolution-3d.json").read_text())
        case = next(c for c in cases if c["id"] == "asymmetric")
        x = np.array(case["input"], dtype="f4").reshape(case["shape_zyx"])
        k = np.array(case["weights"], dtype="f4").reshape(case["kernel_shape_zyx"])
        expected = np.array(case["expected"], dtype="f4").reshape(x.shape)
        raw = np.full(x.size + 2, -77, dtype="f4")
        out = raw[1:-1].reshape(x.shape)
        with patch.object(
            LIB, "cp_v1_correlate_volume_f32", wraps=LIB.cp_v1_correlate_volume_f32
        ) as call:
            self.assertIs(volume.correlate_f32_into(x, k, out), out)
            call.assert_called_once()
        np.testing.assert_array_equal(out, expected, strict=True)
        self.assertEqual(raw[[0, -1]].tolist(), [-77, -77])
        np.testing.assert_array_equal(x.ravel(), case["input"])

    def test_disjoint_parallel_calls_do_not_retain_arrays(self):
        def run(seed):
            a = np.full((7, 13, 19), seed, dtype="u2")
            dst = np.empty_like(a)
            scratch = np.empty(27, dtype=a.dtype)
            volume.median_into(a, 1, dst, scratch=scratch)
            self.assertTrue((dst == seed).all())
            self.assertTrue((a == seed).all())
            return weakref.ref(a), weakref.ref(dst), weakref.ref(scratch)

        with ThreadPoolExecutor(max_workers=4) as pool:
            refs = list(pool.map(run, range(16)))
        gc.collect()
        self.assertTrue(all(ref() is None for group in refs for ref in group))

    def test_all_volume_calls_borrow_original_arrays(self):
        src = np.arange(60, dtype="u2").reshape(3, 4, 5)
        dst = np.full_like(src, 99)
        work = np.full(40, 77, dtype="u2")
        for fn, name, args in [
            (volume.gaussian_zyx_into, "cp_v1_gaussian_volume_u16", (1.0,)),
            (volume.median_into, "cp_v1_median_volume_u16", (1,)),
        ]:
            with patch.object(LIB, name, wraps=getattr(LIB, name)) as call:
                self.assertIs(fn(src, *args, dst, scratch=work), dst)
                call.assert_called_once()
                self.assertEqual(call.call_args.args[3], src.ctypes.data)
                self.assertEqual(
                    call.call_args.args[-4:],
                    (dst.ctypes.data, dst.size, work.ctypes.data, work.size),
                )
            before = dst.copy()
            with self.assertRaisesRegex(ValueError, "overlap"):
                fn(src, *args, dst, scratch=src.ravel())
            np.testing.assert_array_equal(dst, before)
        a = src.astype("f4")
        b = np.empty((1, 2, 3), dtype="f4")
        with patch.object(
            LIB, "cp_v1_resize_volume_f32", wraps=LIB.cp_v1_resize_volume_f32
        ) as call:
            self.assertIs(volume.resize_into(a, b), b)
            call.assert_called_once_with(
                *a.shape, a.ctypes.data, a.size, *b.shape, True, b.ctypes.data, b.size
            )
        np.testing.assert_array_equal(src.ravel(), np.arange(60))

    def test_invalid_volumes(self):
        a = np.ones((3, 2, 3), dtype="f4")
        dst = np.full_like(a, -77)
        k = np.ones((3, 1, 1), dtype="f4")
        for bad in (
            a[:, :, ::-1],
            a.T,
            a.astype("f8"),
            list(a),
            a.view(np.dtype("f4", metadata={"units": "mm"})),
        ):
            with self.assertRaises(ValueError):
                volume.correlate_f32_into(bad, k, dst)
        for kernel in (k[:2], np.full_like(k, np.nan), dst[:1, :1, :]):
            with self.assertRaises(ValueError):
                volume.correlate_f32_into(a, kernel, dst)
        with self.assertRaisesRegex(ValueError, "overlap"):
            volume.correlate_f32_into(a, k, a)
        for sigma in (-1, float("nan"), (1, 2)):
            with self.assertRaises(ValueError):
                volume.gaussian_zyx_into(a, sigma, dst)
        self.assertTrue((dst == -77).all() and (a == 1).all())


if __name__ == "__main__":
    unittest.main()
