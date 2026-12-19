"""Run against the explicit release library. No qim3d import needed."""
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

import _native as cp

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
        for a in (x.T, x[:, ::-1], x.astype(">u2" if np.little_endian else "<u2"),
                  x.astype("f4"), x.view(np.ma.MaskedArray)):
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
        for lib, src, size in [(None, x, 3), (LIB, x, 5), (LIB, x.T, 3),
                               (LIB, x.astype("f4"), 3), (LIB, x[None], 3)]:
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
            with patch.object(LIB, "cp_v1_maximum_volume_u16",
                              wraps=LIB.cp_v1_maximum_volume_u16) as call:
                self.assertIs(cp.maximum(LIB, src, 3, output=out), out)
                call.assert_called_once_with(*shape, src.ctypes.data, src.size,
                                             out.ctypes.data, out.size)
            np.testing.assert_array_equal(out, expected)
            with patch.object(LIB, "cp_v1_maximum_volume_u16", return_value=3):
                with self.assertRaises(RuntimeError):
                    cp.maximum(LIB, src, 3, output=out)

    def test_slabs(self):
        for shape in [(1, 1, 1), (5, 1, 3), (6, 3, 1), (7, 3, 5)]:
            x = np.zeros(shape, dtype="u2")
            for split in range(1, len(x) + 1):
                for i in (split - 1, min(split, len(x) - 1)):
                    x.fill(0)
                    x[i, 0, 0] = 65535
                    expected = np.zeros_like(x)
                    expected[max(0, i - 1):i + 2, :2, :2] = 65535
                    slabs = [(0, x[:split].copy())]
                    if split < len(x):
                        slabs.append((split, x[split:].copy()))
                    for z in range(0, len(x), 2):
                        out = np.empty_like(x[z:z + 2])
                        self.assertIs(cp.maximum_u16_slabs_into(LIB, shape, slabs, z, out), out)
                        np.testing.assert_array_equal(out, expected[z:z + 2])
                    np.testing.assert_array_equal(np.concatenate([a for _, a in slabs]), x)

    def test_bad_slabs(self):
        x = np.arange(30, dtype="u2").reshape(5, 2, 3)
        p = x[:1]
        out = np.full_like(p, 77)
        for slabs in [[], [(0, p)], [(2, p), (1, p)], [(0, p), (2, p)],
                      [(1, x[1:])], [(0, x[:2])], [(0, x), (5, p)],
                      [(0, x[:, :, ::-1])], [(0, x.astype("f4"))],
                      [(0, x[:0])], [(0, x[:2]), (2, out)], [(2**64, x)]]:
            with self.assertRaises(ValueError):
                cp.maximum_u16_slabs_into(LIB, x.shape, slabs, 1, out)
            self.assertTrue((out == 77).all())
        for shape, z in [(x.shape, -1), (x.shape, 2**64), ((5, 2, 2), 1),
                         ((0, 2, 3), 0), ((2**64, 2, 3), 1)]:
            with self.assertRaises(ValueError):
                cp.maximum_u16_slabs_into(LIB, shape, [(0, x)], z, out)
        out.flags.writeable = False
        with self.assertRaises(ValueError):
            cp.maximum_u16_into(LIB, p, out)
        self.assertTrue((out == 77).all())

    def test_streaming_maximum(self):
        def run(depth, block):
            shape = (depth, 5, 7)
            dst = np.empty((block, *shape[1:]), dtype="u2")
            live = {}
            peak = 0
            original = LIB.cp_v1_maximum_slabs_u16

            def check_addresses(d, h, w, start, table, count, ptr, length):
                self.assertEqual(ptr, dst.ctypes.data)
                self.assertEqual([table[i].data for i in range(count)],
                                 [a.ctypes.data for a in live.values()])
                return original(d, h, w, start, table, count, ptr, length)

            with patch.object(LIB, "cp_v1_maximum_slabs_u16", check_addresses):
                for z in range(0, depth, block):
                    for i in list(live):
                        if i < z - 1:
                            del live[i]
                    for i in range(max(z - 1, 0), min(depth, z + block + 1)):
                        if i not in live:
                            live[i] = np.full((1, *shape[1:]), i, dtype="u2")
                    peak = max(peak, dst.nbytes + sum(a.nbytes for a in live.values()))
                    out = dst[:depth - z]
                    cp.maximum_u16_slabs_into(LIB, shape, list(live.items()), z, out)
                    for j in range(len(out)):
                        self.assertTrue((out[j] == min(z + j + 1, depth - 1)).all())
            return peak

        for depth in (13, 131, 1301):
            for block in (1, 4):
                self.assertEqual(run(depth, block), (2 * block + 2) * 5 * 7 * 2)

    def test_split_and_dense(self):
        cases = json.loads((FIXTURES / "convolution-3d.json").read_text())
        case = next(c for c in cases if c["id"] == "asymmetric")
        x = np.array(case["input"], dtype="f4").reshape(case["shape_zyx"])
        k = np.array(case["weights"], dtype="f4").reshape(case["kernel_shape_zyx"])
        expected = np.array(case["expected"], dtype="f4").reshape(x.shape)
        for src in (x, [p.copy() for p in x]):
            raw = np.full(x.size + 2, -77, dtype="f4")
            out = raw[1:-1].reshape(x.shape)
            for z, dst in enumerate(out):
                window = [(i, src[i]) for i in range(len(x)) if abs(z - i) <= 1]
                self.assertIs(cp.convolve_plane_into(LIB, len(x), z, window, k, dst), dst)
            np.testing.assert_array_equal(out, expected, strict=True)
            np.testing.assert_array_equal(src, x)
            self.assertEqual(raw[[0, -1]].tolist(), [-77, -77])
        np.testing.assert_array_equal(x.ravel(), case["input"])

    def test_invalid_window(self):
        a = np.ones((2, 3), dtype="f4")
        dst = np.full_like(a, -77)
        k = np.ones((3, 1, 1), dtype="f4")
        for indices in ([0, 2], [0, 2, 1], [1, 1, 2]):
            with self.assertRaises(ValueError):
                cp.convolve_plane_into(LIB, 3, 1, [(i, a) for i in indices], k, dst)
        for bad in (a[:, ::-1], a.T, a.astype("f8")):
            with self.assertRaises(ValueError):
                cp.convolve_plane_into(LIB, 1, 0, [(0, bad)], k, dst)
        with self.assertRaisesRegex(ValueError, "overlap"):
            cp.convolve_plane_into(LIB, 1, 0, [(0, a)], k, a)
        self.assertTrue((dst == -77).all() and (a == 1).all())


if __name__ == "__main__":
    unittest.main()
