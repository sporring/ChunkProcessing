"""Independent whole-volume DFT checks for the matched native build."""

import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import chunkprocessing as cp
import numpy as np


def direct(x, inverse=False):
    a = x.astype(np.complex128)
    for axis, n in enumerate(a.shape):
        phase = np.outer(np.arange(n), np.arange(n)) * (2j * np.pi / n)
        weights = np.exp(phase if inverse else -phase)
        a = np.moveaxis(np.tensordot(weights, a, axes=(1, axis)), 0, axis)
    return a / x.size if inverse else a


class FFT(unittest.TestCase):
    def test_interleaved_storage(self):
        fixture = Path(__file__).resolve().parents[2] / "tests/fixtures/fft-layout.json"
        case = json.loads(fixture.read_text())
        d, h, w = case["shape_zyx"]
        lib = cp._library()
        for real in (True, False):
            c = w // 2 + 1 if real else w
            x = np.zeros((d, h, w), np.float32 if real else np.complex64)
            x[0, 1, 0] = 1
            x[1, 0, 1] = 2 if real else 2 + 1j
            # Start one float into the storage to exercise four-byte alignment.
            raw = np.full(2 * d * h * c + 2, -97, np.float32)
            f = raw[1:-1].view(np.complex64).reshape(d, h, c)
            self.assertEqual(f.strides, (8 * h * c, 8 * c, 8))
            expected = case["packed_f32" if real else "full_f32"]
            with (
                cp.fft_plan(x.shape, real=real) as p,
                patch.object(lib, "cp_v1_fft_execute", wraps=lib.cp_v1_fft_execute) as execute,
            ):
                p.forward_into(x, f)
                self.assertEqual(
                    execute.call_args.args[2:6],
                    (x.ctypes.data, x.nbytes // 4, raw.ctypes.data + 4, len(expected)),
                )
                np.testing.assert_allclose(raw[1:-1], expected, atol=1e-5)
                np.testing.assert_allclose(f, direct(x)[..., :c], atol=1e-5)
                y = np.empty_like(x)
                if real:
                    p.inverse_consume(f, y)
                else:
                    p.inverse_into(f, y)
                self.assertEqual(execute.call_args.args[2], raw.ctypes.data + 4)
                np.testing.assert_allclose(y, x, atol=1e-5)
                np.testing.assert_array_equal(raw[[0, -1]], -97)
                for bad in (f.astype(np.complex128), f.byteswap().view(f.dtype.newbyteorder())):
                    with self.assertRaises(ValueError):
                        p.forward_into(x, bad)
                self.assertEqual(execute.call_count, 2)

    def test_xyz(self):
        for shape in [(1, 1, 1), (2, 1, 2), (3, 5, 4), (3, 5, 5), (7, 2, 11)]:
            for real in (True, False):
                rng = np.random.default_rng(42)
                x = rng.random(shape, dtype=np.float32) - 0.5
                if not real:
                    x = x + 1j * rng.random(shape, dtype=np.float32)
                x.flags.writeable = False
                expected = direct(x)
                if real:
                    expected = expected[..., : shape[2] // 2 + 1]
                before = x.copy()
                f = np.empty(expected.shape, np.complex64)
                y = np.empty_like(x)
                with cp.fft_plan(shape, real=real) as p:
                    work = np.full(p.workspace_len() + 2, -9, np.float32)
                    self.assertIs(p.forward_into(x, f, work[1:-1]), f)
                    np.testing.assert_array_equal(x, before)
                    np.testing.assert_array_equal(work[[0, -1]], -9)
                    np.testing.assert_allclose(f, expected, rtol=1e-5, atol=1e-5)
                    saved = f.copy()
                    f.flags.writeable = False
                    self.assertIs(p.inverse_into(f, y), y)
                    np.testing.assert_array_equal(f, saved)
                    np.testing.assert_allclose(y, x, rtol=1e-5, atol=1e-5)
                    if real:
                        with self.assertRaises(ValueError):
                            p.inverse_consume(f, y)
                        w = np.empty(p.workspace_len(True, consume=True), np.float32)
                        self.assertEqual(p.workspace_len(True), w.size + 2 * f.size)
                        self.assertIs(p.inverse_consume(saved, y, w), y)
                        np.testing.assert_allclose(y, x, rtol=1e-5, atol=1e-5)
                    else:
                        p.inverse_into(x, y)
                        np.testing.assert_allclose(y, direct(x, True), rtol=1e-5, atol=1e-5)
                with self.assertRaises(RuntimeError):
                    p.forward_into(x, saved)

    def test_batched_preserving_inverse(self):
        for shape in (
            (1, 256, 512),
            (64, 32, 35),
            (256, 121, 33),
            (17, 7, 32),
            (513, 3, 5),
            (1, 512, 512),
        ):
            x = np.random.default_rng(42).standard_normal(shape, dtype=np.float32)
            f = np.fft.rfftn(x.astype(np.float64)).astype(np.complex64)
            saved = f.copy()
            f.flags.writeable = False
            with cp.fft_plan(shape) as plan:
                y = np.full_like(x, -19)
                w = np.full(plan.workspace_len(True) + 2, -11, dtype=np.float32)
                with self.assertRaises(ValueError):
                    plan.inverse_into(f, y, w[1:-2])
                np.testing.assert_array_equal(y, -19)
                plan.inverse_into(f, y, w[1:-1])
                np.testing.assert_array_equal(f, saved)
                np.testing.assert_array_equal(w[[0, -1]], -11)
                np.testing.assert_allclose(y, x, rtol=1e-5, atol=1e-5)
                z = np.empty_like(x)
                plan.inverse_consume(saved, z)
                np.testing.assert_array_equal(y, z)

    def test_reuse_and_edges(self):
        shape = (5, 3, 8)
        with cp.fft_plan(shape) as p:

            def transform(i):
                a = np.zeros(shape, np.float32)
                a[i, 1, 7] = 1
                b = np.empty((5, 3, 5), np.complex64)
                p.forward_into(a, b)
                np.testing.assert_allclose(b, direct(a)[..., :5], atol=1e-5)

            with ThreadPoolExecutor(3) as pool:
                list(pool.map(transform, range(5)))
            a = np.ones(shape, np.float32)
            f = np.empty((5, 3, 5), np.complex64)
            p.forward_into(a, f)
            self.assertAlmostEqual(f.flat[0].real, a.size, places=4)
            np.testing.assert_allclose(f.ravel()[1:], 0, atol=1e-5)
            a[..., ::2] = -1
            p.forward_into(a, f)
            self.assertAlmostEqual(f[0, 0, -1].real, -a.size, places=4)

    def test_in_place(self):
        shape = (3, 5, 7)
        data = np.zeros(shape, np.complex64)
        with cp.fft_plan(shape, real=False) as p:
            p.forward_in_place(data)
            np.testing.assert_array_equal(data, 0)
            data[1, 3, 6] = 2 - 3j
            original = data.copy()
            work = np.empty(max(p.workspace_len(), p.workspace_len(True)), np.float32)
            with self.assertRaises(ValueError):
                p.forward_in_place(data, data.view(np.float32).ravel())
            with self.assertRaises(ValueError):
                p.inverse_in_place(data, work[: p.workspace_len(True) - 1])
            np.testing.assert_array_equal(data, original)
            self.assertIs(p.forward_in_place(data, work), data)
            np.testing.assert_allclose(data, direct(original), rtol=1e-5, atol=1e-5)
            self.assertIs(p.inverse_in_place(data, work), data)
            np.testing.assert_allclose(data, original, rtol=1e-5, atol=1e-5)
            data.flags.writeable = False
            with self.assertRaises(ValueError):
                p.forward_in_place(data)
        with cp.fft_plan(shape) as p, self.assertRaises(ValueError):
            p.forward_in_place(original)

    def test_invalid(self):
        for shape in [(0, 2, 4), (2,), (1, 2, 3, 4), (2**62, 3, 7)]:
            with self.assertRaises(ValueError):
                cp.fft_plan(shape)
        # Rank two now has a public contract. A depth-one array is still a different rank.
        with cp.fft_plan((2, 4)) as p:
            with self.assertRaises(ValueError):
                p.forward_into(np.zeros((1, 2, 4), 'f4'), np.empty((2, 3), 'c8'))
        with cp.fft_plan((3, 2, 5)) as p:
            x = np.zeros((3, 2, 5), np.float32)
            f = np.full((3, 2, 3), 9, np.complex64)
            for bad in (x.astype(float), x[:, :, ::-1], x[:, :, :-1]):
                with self.assertRaises(ValueError):
                    p.forward_into(bad, f)
            with self.assertRaises(ValueError):
                p.forward_into(x, f, np.empty(p.workspace_len() - 1, np.float32))
            with self.assertRaises(ValueError):
                p.forward_into(f.view(np.float32).ravel()[:30].reshape(x.shape), f)
            with self.assertRaises(ValueError):
                p.inverse_into(f, x, np.empty(p.workspace_len(True) - 1, np.float32))
            np.testing.assert_array_equal(f, 9)
            np.testing.assert_array_equal(x, 0)


if __name__ == "__main__":
    unittest.main()
