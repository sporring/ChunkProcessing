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
LIB = cp.load_matched(os.environ["CHUNKPROCESSING_LIB"])


class TestNative(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(LIB, "expected the v1 library")

    def test_float_median_preserves_total_order_bits(self):
        shape = (5, 6, 19)
        rng = np.random.default_rng(42)
        bits = rng.choice(
            np.array(
                [0, 0x80000000, 0xFF800001, 0x7FC00007, 0xFFFFFFFF, 0x7F800000, 1],
                dtype=np.uint32,
            ),
            size=shape,
        )
        src = bits.view(np.float32)
        src.flags.writeable = False
        for r in (1, 2, 3):
            k = 2 * r + 1
            for mode in ("zero", "reflect"):
                padded = np.pad(
                    bits, r, mode="constant" if mode == "zero" else "symmetric"
                )
                cubes = np.lib.stride_tricks.sliding_window_view(padded, (k, k, k))
                # Sort encodings as signed integers with negative payloads reversed.
                signed = cubes.view(np.int32)
                order = np.where(signed < 0, signed ^ 0x7FFFFFFF, signed)
                middle = np.sort(order.reshape(*shape, -1), axis=-1)[..., k**3 // 2]
                expected = np.where(middle < 0, middle ^ 0x7FFFFFFF, middle)
                dst = np.empty_like(src)
                work = np.full(k**3 + 2, 177, dtype=np.float32)
                self.assertIs(
                    volume.median_into(src, r, dst, boundary=mode, scratch=work[1:]), dst
                )
                np.testing.assert_array_equal(dst.view(np.int32), expected)
                self.assertEqual((work[0], work[-1]), (177, 177))

    def test_preferred_median_workspace(self):
        shape = (4, 5, 67)
        rng = np.random.default_rng(42)
        query = volume.median_preferred_scratch_len
        for dtype, lengths in [("u1", (27, 16384, 16384)), ("u2", (27, 32768, 65536))]:
            src = rng.integers(
                0, np.iinfo(dtype).max, shape, dtype=dtype, endpoint=True
            )
            saved = src.copy()
            src.flags.writeable = False
            for r, n in enumerate(lengths, 1):
                self.assertEqual(query(shape, dtype, r), n)
                k = 2 * r + 1
                for mode in ("zero", "reflect"):
                    padded = np.pad(
                        src, r, mode="constant" if mode == "zero" else "symmetric"
                    )
                    windows = np.lib.stride_tricks.sliding_window_view(
                        padded, (k, k, k)
                    )
                    expected = np.sort(windows.reshape(*shape, -1), axis=-1)[
                        ..., k**3 // 2
                    ]
                    pool = np.full(n + 2, 177, dtype=dtype)
                    dst = np.empty_like(src)
                    self.assertIs(
                        volume.median_into(src, r, dst, boundary=mode, scratch=pool[1:]),
                        dst,
                    )
                    np.testing.assert_array_equal(dst, expected)
                    self.assertEqual((pool[0], pool[-1]), (177, 177))
                    if r > 1:
                        self.assertTrue(np.any(pool[1 + k**3 : -1] != 177))
                        middle = pool[: src.size].reshape(shape)
                        with self.assertRaises(ValueError):
                            volume.median_into(src, r, middle, boundary=mode, scratch=pool)
            np.testing.assert_array_equal(src, saved)
        self.assertEqual(query((1, 9, 7), "u2", 3), 49)
        self.assertEqual(query(shape, "f4", 3), 343)
        for args in [
            (shape, "u1", -1),
            (shape, "u1", 2**32),
            ((0, 1, 1), "u2", 2),
            (shape, "c8", 2),
        ]:
            with self.assertRaises(ValueError):
                query(*args)

    def test_large_median_support(self):
        src = np.arange(65, dtype=np.int16).reshape(65, 1, 1)
        dst = np.full_like(src, -1)
        scratch = np.full(66, -1, dtype=src.dtype)
        with self.assertRaises(ValueError):
            volume.median_into(src, 32, dst, scratch=scratch[:64])
        self.assertTrue(np.all(dst == -1))
        for mode, padding in (("zero", "constant"), ("reflect", "symmetric")):
            padded = np.pad(src.ravel(), 32, mode=padding)
            expected = [sorted(padded[i : i + 65])[32] for i in range(65)]
            self.assertIs(volume.median_into(src, 32, dst, boundary=mode, scratch=scratch), dst)
            np.testing.assert_array_equal(dst.ravel(), expected)
            self.assertEqual(scratch[-1], -1)
        for radius in (2**32, 2**32 - 1):
            with self.assertRaises(ValueError):
                volume.median_into(src.reshape(5, 13, 1), radius, dst.reshape(5, 13, 1))

    def test_strict_direct_bool(self):
        case = json.loads((FIXTURES / "threshold-u16.json").read_text())
        x = np.array(case["input"], dtype=np.uint16).reshape(case["shape_zyx"])
        x.flags.writeable = False
        expected = np.array(case["qim3d_bool"]).reshape(x.shape)
        raw = np.full(x.size + 2, 77, dtype=np.uint8)
        out = raw[1:-1].view(np.bool_).reshape(x.shape)
        with patch.object(LIB, "cp_v1_threshold", wraps=LIB.cp_v1_threshold) as call:
            self.assertIs(volume.threshold_into(x, case["threshold"], out), out)
            self.assertEqual(call.call_args.args[0], x.ctypes.data)
            self.assertEqual(call.call_args.args[4], out.ctypes.data)
        np.testing.assert_array_equal(out, expected, strict=True)
        np.testing.assert_array_equal(raw[1:-1], expected.astype("u1").ravel())
        self.assertEqual(raw[[0, -1]].tolist(), [77, 77])
        np.testing.assert_array_equal(x.ravel(), case["input"])
        np.testing.assert_array_equal(volume.threshold_into(x, 256, out), expected, strict=True)
        self.assertEqual(volume.threshold_into(x[:0], 256, out[:0]).size, 0)

    def test_fallback_and_invalid_destinations(self):
        x = np.arange(6, dtype=np.uint16).reshape(2, 3)
        out = np.ones_like(x, dtype=bool)
        with self.assertRaises(volume.BackendUnavailableError):
            volume.open_backend(FIXTURES / "absent").threshold_into(x, 3, out)
        with self.assertRaises(ValueError):
            volume.threshold_into(x, 3, None)
        f = x.astype("f4")
        np.testing.assert_array_equal(volume.threshold_into(f, 3, out), f > 3)
        out.fill(True)
        for a in (
            x.T,
            x[:, ::-1],
            x.astype(">u2" if np.little_endian else "<u2"),
            x.astype("f2"),
            x.view(np.ma.MaskedArray),
        ):
            with self.assertRaises(ValueError):
                volume.threshold_into(a, 3, out)
        for level in (-1, 2.5, 65536):
            with self.assertRaises(ValueError):
                volume.threshold_into(x, level, out)
        self.assertTrue(out.all())
        for bad in (out.T, out.view("u1"), out[:, ::-1], out.ravel()[:2]):
            with self.assertRaises(ValueError):
                volume.threshold_into(x, 3, bad)
        out.flags.writeable = False
        with self.assertRaises(ValueError):
            volume.threshold_into(x, 3, out)
        with self.assertRaisesRegex(ValueError, "overlap"):
            volume.threshold_into(x, 3, x.view("?").ravel()[:6].reshape(x.shape))
        np.testing.assert_array_equal(x.ravel(), np.arange(6))

    def test_maximum(self):
        x = np.zeros((3, 5, 7), dtype=np.uint16)
        x[1, 2, 3] = 65535
        expected = np.zeros_like(x)
        expected[:, 1:4, 2:5] = 65535
        guard = np.full(x.size + 2, 55, dtype=x.dtype)
        dst = guard[1:-1].reshape(x.shape)
        self.assertIs(volume.maximum_into(x, dst), dst)
        np.testing.assert_array_equal(dst, expected, strict=True)
        np.testing.assert_array_equal(volume.open_backend().maximum_into(x, dst), expected, strict=True)
        self.assertEqual(guard[[0, -1]].tolist(), [55, 55])
        with self.assertRaises(volume.BackendUnavailableError):
            volume.open_backend(FIXTURES / "absent").maximum_into(x, dst)
        with self.assertRaises(TypeError):
            volume.maximum_into(x, dst, size=5)
        for src in (x.T, x.astype("f4"), x[None]):
            with self.assertRaises(ValueError):
                volume.maximum_into(src, dst)
        with self.assertRaises(ValueError):
            volume.maximum_into(x, x)
        with self.assertRaises(ValueError):
            volume.maximum_into(x, dst[:, :, ::-1])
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
                self.assertIs(volume.maximum_into(src, out), out)
                call.assert_called_once_with(
                    *shape, src.ctypes.data, src.size, out.ctypes.data, out.size
                )
            np.testing.assert_array_equal(out, expected)
            with (
                patch.object(LIB, "cp_v1_maximum_volume_u16", return_value=3),
                self.assertRaises(RuntimeError),
            ):
                volume.maximum_into(src, out)

    def test_full_volume_only(self):
        self.assertFalse(hasattr(cp, "maximum_u16_slabs_into"))
        self.assertFalse(hasattr(cp, "convolve_plane_into"))
        self.assertFalse(any("slab" in name or "plane" in name for name in volume.__all__))
        a = np.arange(60, dtype="u2").reshape(3, 4, 5)
        a.flags.writeable = False
        for fn, name, extreme in [
            (volume.maximum_into, "cp_v1_maximum_volume_u16", max),
            (volume.minimum_into, "cp_v1_minimum_volume_u16", min),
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
        self.assertIs(volume.threshold_into(a, 33, mask), mask)
        np.testing.assert_array_equal(mask, a > 33)
        self.assertEqual(volume.threshold_into(a[:0], 33, mask[:0]).size, 0)
        np.testing.assert_array_equal(volume.open_backend().minimum_into(a, np.empty_like(a)), out)

    def test_volume_median(self):
        for dtype in ("u1", "u2", "i4", "f4"):
            for dims in [(5, 1, 1), (1, 5, 1), (1, 1, 5)]:
                src = np.array([7, 1, 6, 9, 2], dtype=dtype).reshape(dims)
                src.flags.writeable = False
                storage = np.full(7, 77, dtype=dtype)
                out = storage[1:-1].reshape(dims)
                scratch = np.full(4, 99, dtype=dtype)
                for mode, first in [("reflect", 7), ("zero", 1)]:
                    self.assertIs(volume.median_into(src, 1, out, boundary=mode, scratch=scratch), out)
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
        for kwargs, padding in [({}, "constant"), ({"boundary": "reflect"}, "symmetric")]:
            volume.median_into(a, 2, out, **kwargs)
            padded = np.pad(a, 2, mode=padding)
            for z, y, x in np.ndindex(a.shape):
                patch = padded[z : z + 5, y : y + 5, x : x + 5]
                self.assertEqual(out[z, y, x], np.median(patch))

    def test_qim3d_private_median_explicit_reflection(self):
        src = np.array([7, 1, 6, 9, 2], dtype="u2").reshape(1, 1, 5)
        dst = np.empty_like(src)
        self.assertIs(cp.median_into(LIB, src, 1, dst, boundary="reflect"), dst)
        np.testing.assert_array_equal(dst.ravel(), [7, 6, 6, 6, 2])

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
                    src, case["sigma_zyx"], dst, boundary="reflect", radius=case["radius_zyx"], scratch=work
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

    def test_fused_binary64_accumulation(self):
        e = 2.0**-27
        x = np.array([1.0, 1.0 + e, 0.0]).reshape(1, 1, 3)
        k = np.array([-1.0, 1.0 - e, 0.0]).reshape(x.shape)
        dst = np.empty_like(x)
        self.assertIs(volume.correlate_into(x, k, dst), dst)
        self.assertEqual(dst[0, 0, 1], -e * e)
        src = np.full((1, 1, 1), 255, dtype="u2")
        out = np.empty_like(src)
        self.assertIs(volume.gaussian_into(src, 3.0, out, boundary="reflect"), out)
        self.assertEqual(out.item(), 255)

    def test_dense_float32_fused_convolution(self):
        pair = json.loads((FIXTURES / "plane-arithmetic.json").read_text())
        x = np.array(pair["pair_input"], dtype="f4").reshape(1, 1, 5)
        k = np.array(pair["pair_weights"], dtype="f4").reshape(x.shape)
        for call in (volume.open_backend().correlate_into, volume.correlate_into):
            out = np.zeros_like(x)
            self.assertIs(call(x, k, out), out)
            self.assertEqual(out.view("u4")[0, 0, 2], pair["pair_f32_center_bits"])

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
            self.assertIs(volume.correlate_into(x, k, out), out)
            call.assert_called_once()
        np.testing.assert_array_equal(out, expected, strict=True)
        self.assertEqual(raw[[0, -1]].tolist(), [-77, -77])
        self.assertIs(volume.convolve_into(x, k, out), out)
        np.testing.assert_array_equal(out.ravel(), case["convolution"])
        self.assertEqual(raw[[0, -1]].tolist(), [-77, -77])
        np.testing.assert_array_equal(x.ravel(), case["input"])

    def test_orientation_and_typed_accumulation(self):
        for axis in range(3):
            shape = [1, 1, 1]
            shape[axis] = 3
            x = np.array([10, 20, 30], dtype="u2").reshape(shape)
            k = np.array([1, 2, 3], dtype="f4")
            out = np.empty_like(x)
            volume.convolve_into(x, k.reshape(shape), out)
            np.testing.assert_array_equal(out.ravel(), [40, 100, 120])
            volume.convolve_axis_into(x, axis, k, out)
            np.testing.assert_array_equal(out.ravel(), [40, 100, 120])
            volume.correlate_into(x, k.reshape(shape), out)
            np.testing.assert_array_equal(out.ravel(), [80, 140, 80])
        x = np.full((1, 1, 1), 5, dtype="u1")
        for call in (volume.convolve_into, volume.correlate_into):
            out = np.empty_like(x)
            call(x, np.full(x.shape, 0.1, dtype="f4"), out)
            self.assertEqual(out.item(), 0)

    def test_disjoint_parallel_calls_do_not_retain_arrays(self):
        def run(seed):
            a = np.full((7, 13, 19), seed, dtype="u2")
            dst = np.empty_like(a)
            scratch = np.empty(27, dtype=a.dtype)
            volume.median_into(a, 1, dst, boundary="reflect", scratch=scratch)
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
            (volume.gaussian_zyx_into, "cp_v1_gaussian_mode_volume_u16", (1.0,)),
            (volume.median_into, "cp_v1_median_volume_u16", (1,)),
        ]:
            with patch.object(LIB, name, wraps=getattr(LIB, name)) as call:
                kw = {"boundary": "reflect"} if name == "cp_v1_gaussian_volume_u16" else {}
                self.assertIs(fn(src, *args, dst, scratch=work, **kw), dst)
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

    def test_numeric_matrix(self):
        f = json.loads((FIXTURES / "scalar-types.json").read_text())
        for dtype in ("u1", "i1", "u2", "i2", "u4", "i4", "f4", "f8"):
            with self.subTest(dtype=dtype):
                src = np.array(f["input"], dtype=dtype).reshape(f["shape_zyx"])
                src.flags.writeable = False
                storage = np.full(src.size + 2, 77, dtype=dtype)
                out = storage[1:-1].reshape(src.shape)
                work = np.full(11, 99, dtype=dtype)
                k = np.array(f["weights"], dtype="f8" if dtype == "f8" else "f4").reshape(1, 1, 3)
                for fn, args, key, kwargs in [
                    (volume.minimum_into, (), "minimum", {}),
                    (volume.maximum_into, (), "maximum", {}),
                    (volume.median_into, (1,), "median_zero", {"scratch": work}),
                    (volume.median_into, (1,), "median", {"boundary": "reflect", "scratch": work}),
                    (volume.resize_into, (), "input", {}),
                    (volume.correlate_into, (k,), "correlation", {}),
                    (volume.gaussian_into, (0,), "input", {}),
                ]:
                    out.fill(44)
                    self.assertIs(fn(src, *args, out, **kwargs), out)
                    np.testing.assert_array_equal(storage, [77, *f[key], 77])
                    self.assertEqual(work[-1], 99)
                    with self.assertRaises(ValueError):
                        fn(
                            src,
                            *args,
                            src.copy().view("u1") if dtype != "u1" else src.astype("i1"),
                            **kwargs,
                        )
                mask = np.empty(src.shape, dtype=bool)
                self.assertIs(volume.threshold_into(src, f["level"], mask), mask)
                np.testing.assert_array_equal(mask.view("u1").ravel(), f["strict"])
                volume.gaussian_into(src, 1, out, boundary="reflect", radius=1, scratch=work)
                expected = np.array([7, 1, 6, 9, 2], dtype="f8")
                a = np.exp(-0.5) / (1 + 2 * np.exp(-0.5))
                smooth = expected + a * (np.diff(np.pad(expected, 1, mode="edge"), n=2))
                if dtype[0] == "f":
                    np.testing.assert_allclose(
                        out.ravel(), smooth, rtol=1e-6 if dtype == "f4" else 1e-14
                    )
                else:
                    # Positive constant singleton passes may round below an integer.
                    volume.gaussian_into(src, (0, 0, 1), out, boundary="reflect", radius=1)
                    np.testing.assert_array_equal(out.ravel(), np.trunc(smooth))
                np.testing.assert_array_equal(src.ravel(), f["input"])
                self.assertEqual(work[-1], 99)

    def test_precision_and_saturation(self):
        for dtype in ("u1", "i1", "u2", "i2", "u4", "i4"):
            info = np.iinfo(dtype)
            src = np.array([info.min, info.max, 1, 3, 5], dtype=dtype).reshape(1, 1, 5)
            dst = np.empty_like(src)
            k = np.full((1, 1, 1), 2, dtype="f4")
            volume.correlate_into(src, k, dst)
            np.testing.assert_array_equal(dst.ravel(), [info.min, info.max, 2, 6, 10])
            k.fill(0.5)
            volume.correlate_into(src, k, dst)
            np.testing.assert_array_equal(
                dst.ravel(), [info.min // 2, (info.max + 1) // 2, 0, 2, 2]
            )
            row = np.array([info.max - 3, info.max], dtype=dtype).reshape(1, 1, 2)
            result = np.empty((1, 1, 3), dtype=dtype)
            volume.resize_into(row, result)
            self.assertEqual(result[0, 0, 1], info.max - 1)
            for level in (info.min - 1, info.max + 1, 0.1):
                with self.assertRaises(ValueError):
                    volume.threshold_into(src, level, np.empty_like(src, dtype=bool))
        x = np.array([[[-7, -1, -6]]], dtype="i2")
        out = np.empty_like(x)
        volume.gaussian_into(x, (0, 0, 1), out, boundary="reflect", radius=1)
        np.testing.assert_array_equal(out.ravel(), [-5, -4, -4])
        for dtype in ("f4", "f8"):
            x = np.array([[[-0.0, 0.0, np.nan]]], dtype=dtype)
            out = np.empty_like(x)
            volume.minimum_into(x, out)
            self.assertTrue(np.signbit(out[0, 0, 1]))
            volume.maximum_into(x, out)
            self.assertTrue(np.isnan(out[0, 0, 1]))
            volume.median_into(x, 1, out)
            self.assertFalse(np.signbit(out[0, 0, 1]))
            self.assertEqual(out[0, 0, 1], 0)
            mask = np.ones_like(x, dtype=bool)
            volume.threshold_into(x, -1, mask)
            np.testing.assert_array_equal(mask.ravel(), [True, True, False])
            for bad in (float("nan"), float("inf"), 2**2000):
                with self.assertRaises(ValueError):
                    volume.threshold_into(x, bad, mask)
        x = np.array([[[1.0 + 2.0**-42]]])
        out = np.empty_like(x)
        volume.correlate_into(x, x, out)
        self.assertEqual(out.item(), x.item() ** 2)
        with self.assertRaises(ValueError):
            volume.correlate_into(x, x.astype("f4"), out)
        with self.assertRaises(ValueError):
            volume.gaussian_into(x, 1, out, scratch=x.ravel())

    def test_bool_raw_bytes(self):
        x = np.array([0, 2, 255, 0, 0], dtype="u1").view("?").reshape(1, 1, 5)
        dst = np.empty_like(x)
        for fn, args, kwargs, expected in [
            (volume.threshold_into, (False,), {}, [0, 1, 1, 0, 0]),
            (volume.threshold_into, (True,), {}, [0, 0, 0, 0, 0]),
            (volume.maximum_into, (), {}, [1, 1, 1, 1, 0]),
            (volume.minimum_into, (), {}, [0, 0, 0, 0, 0]),
            (volume.resize_into, (), {"mode": "nearest"}, [0, 1, 1, 0, 0]),
            (volume.median_into, (1,), {}, [0, 1, 1, 0, 0]),
            (volume.median_into, (0,), {}, [0, 1, 1, 0, 0]),
        ]:
            self.assertIs(fn(x, *args, dst, **kwargs), dst)
            np.testing.assert_array_equal(dst.view("u1").ravel(), expected)
        for fn, args in [
            (volume.resize_into, ()),
            (volume.gaussian_into, (0,)),
            (volume.correlate_into, (np.ones((1, 1, 1), dtype="f4"),)),
        ]:
            with self.assertRaises(ValueError):
                fn(x, *args, dst)
        np.testing.assert_array_equal(x.view("u1").ravel(), [0, 2, 255, 0, 0])
        for dtype in ("i8", "u8", "f2", "c8", object):
            with self.assertRaises(ValueError):
                volume.maximum_into(x.astype(dtype), dst)

    def test_dispatch_preserves_buffers_and_rejects_bad_levels(self):
        for dtype, kind in (("i1", "i8"), ("u4", "u32"), ("f8", "f64")):
            src = np.arange(24, dtype=dtype).reshape(2, 3, 4)
            src.flags.writeable = False
            dst = np.empty_like(src)
            mask = np.empty(src.shape, dtype=bool)
            for op, fn in [("minimum", volume.minimum_into), ("maximum", volume.maximum_into)]:
                name = f"cp_v1_{op}_volume_{kind}"
                with patch.object(LIB, name, wraps=getattr(LIB, name)) as call:
                    self.assertIs(fn(src, dst), dst)
                    call.assert_called_once_with(
                        *src.shape, src.ctypes.data, src.size, dst.ctypes.data, dst.size
                    )
            name = "cp_v1_threshold_array_" + kind
            with patch.object(LIB, name, wraps=getattr(LIB, name)) as call:
                self.assertIs(volume.threshold_into(src, src.dtype.type(12), mask), mask)
                call.assert_called_once_with(
                    src.ctypes.data, src.size, 12, 0, mask.ctypes.data, mask.size
                )
            np.testing.assert_array_equal(mask, src > 12)
            self.assertIs(volume.threshold_into(src[:0], 0, mask[:0]).base, mask)
            for bad in (src.T, src[:, :, ::-1], src.view(np.dtype(dtype, metadata={"tag": 1}))):
                with self.assertRaises(ValueError):
                    volume.threshold_into(bad, 0, mask)
            np.testing.assert_array_equal(mask, src > 12)
        src = np.array([1.0, 2.0], dtype="f4")
        out = np.ones(2, dtype=bool)
        with self.assertRaises(ValueError):
            volume.threshold_into(src, 1e50, out)
        self.assertTrue(out.all())
        for dtype in ("u2", "f4"):
            with self.assertRaises(ValueError):
                volume.threshold_into(src.astype(dtype), 1, None)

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
                volume.correlate_into(bad, k, dst)
        for kernel in (k[:2], np.full_like(k, np.nan), dst[:1, :1, :]):
            with self.assertRaises(ValueError):
                volume.correlate_into(a, kernel, dst)
        with self.assertRaisesRegex(ValueError, "overlap"):
            volume.correlate_into(a, k, a)
        for sigma in (-1, float("nan"), (1, 2)):
            with self.assertRaises(ValueError):
                volume.gaussian_zyx_into(a, sigma, dst)
        self.assertTrue((dst == -77).all() and (a == 1).all())


if __name__ == "__main__":
    unittest.main()
