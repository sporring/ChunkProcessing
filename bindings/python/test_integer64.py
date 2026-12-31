"""Exact integer fixtures independent of floating image libraries."""

import ctypes as c
import math
import unittest
from fractions import Fraction
from itertools import product

import chunkprocessing as cp
import numpy as np

B = 2**53
TYPES = (np.int64, np.uint64)


def interpolate(image, point):
    axes = []
    for n, value in zip(image.shape, point):
        q = Fraction.from_float(float(value))
        i = math.floor(q)
        f = q - i
        axes.append([(i, 1 - f), (min(i + 1, n - 1), f)])
    y = sum(
        int(image[tuple(i for i, _ in taps)]) * math.prod(f for _, f in taps)
        for taps in product(*axes)
    )
    return (1 if y >= 0 else -1) * int(abs(y) + Fraction(1, 2))


class Integer64(unittest.TestCase):
    def test_rounding_witnesses(self):
        for t, n in ((np.int64, 62), (np.uint64, 63)):
            v = 2**n + 2 ** (n - 24) + 1
            pair = np.array([v - 1, v], t)
            self.assertEqual(int(pair.astype(np.float32)[1]), 2**n + 2 ** (n - 23))
            self.assertEqual(int(pair.astype(np.float64).astype(np.float32)[1]), 2**n)
            mask = np.empty(2, bool)
            cp.threshold_into(pair, v - 1, mask)
            self.assertEqual(mask.tolist(), [False, True])

    def test_select(self):
        for t in TYPES:
            lo, hi = int(np.iinfo(t).min), int(np.iinfo(t).max)
            src = np.array([B + 1, B, B + 2], t).reshape(1, 1, 3)
            src.flags.writeable = False
            guard = np.full(5, 37, t)
            dst = guard[1:-1].reshape(src.shape)
            mask = np.empty_like(src, dtype=bool)
            self.assertIs(cp.threshold_into(src, B, mask), mask)
            np.testing.assert_array_equal(mask.ravel(), [1, 0, 1])
            for v in (lo, hi - 1, hi, B + 1):
                a = np.array([lo, B + 1, hi], t)
                self.assertEqual(
                    cp.threshold_into(a, t(v), mask.ravel()).tolist(),
                    [int(x) > v for x in a],
                )
            for invalid in (lo - 1, hi + 1, True, float(B)):
                with self.assertRaises(ValueError):
                    cp.threshold_into(src, invalid, mask)
            self.assertIs(cp.maximum_into(src, dst), dst)
            self.assertEqual(dst.ravel().tolist(), [B + 1, B + 2, B + 2])
            self.assertIs(cp.minimum_into(src, dst), dst)
            self.assertEqual(dst.ravel().tolist(), [B] * 3)
            cp.median_into(src, 1, dst, boundary="reflect", scratch=np.empty(3, t))
            self.assertEqual(dst.ravel().tolist(), [B + 1, B + 1, B + 2])
            with self.assertRaises(ValueError):
                cp.median_into(src, 1, dst, scratch=np.empty(2, t))
            with self.assertRaises(ValueError):
                cp.maximum_into(dst, dst)
            with self.assertRaises(ValueError):
                cp.gaussian_into(src, 1.0, dst)
            with self.assertRaises(ValueError):
                cp.median_into(src, 1, dst, scratch=dst.ravel())
            self.assertEqual(guard.tolist(), [37, B + 1, B + 1, B + 2, 37])

    def test_nonzero(self):
        for t in TYPES:
            high = np.iinfo(t).max
            low = np.iinfo(t).min if t == np.int64 else high
            for src in (
                np.array([[low, 0, high], [high, B + 1, 0]], t),
                np.array([[[low, 0], [0, 0]], [[0, 0], [0, high]]], t),
            ):
                src.flags.writeable = False
                parents = np.empty(cp.label_workspace_len(src.shape, 1), np.uint32)
                out = np.empty_like(src, dtype=np.int32)
                for k in range(1, src.ndim + 1):
                    count = cp.label_into(src, k, out, parents)
                    self.assertEqual(count, 1 if k == src.ndim else 2)
                    expected = (src != 0).astype(np.int32)
                    if count == 2:
                        expected[(0, 2) if src.ndim == 2 else (1, 1, 1)] = 2
                    np.testing.assert_array_equal(out, expected)
                with self.assertRaises(ValueError):
                    cp.label_into(src, 1, out, parents[:-1])
                d = np.empty(src.shape)
                self.assertIs(cp.edt_into(src, d, np.empty(3 * max(src.shape))), d)
                for i in np.ndindex(src.shape):
                    self.assertAlmostEqual(
                        d[i], min(math.dist(i, j) for j in np.argwhere(src == 0))
                    )
            src = np.array([[high, 0, low], [1, 1, 1]], t)
            labels = np.empty_like(src, dtype=np.int32)
            self.assertEqual(cp.label_into(src, 1, labels, np.empty(4, np.uint32)), 1)
            np.testing.assert_array_equal(labels, src != 0)

    def test_points(self):
        for t in TYPES:
            u = np.iinfo(t).max
            x = np.array([[u - 1, u]], t)
            p = np.array([[0.0] * 6, [0, np.nextafter(0.5, 0), 0.5, 1, -0.01, 2]])
            out = np.empty(6, t)
            self.assertIs(cp.sample_into(x, p, 0, "constant", 0, out), out)
            self.assertEqual(out.tolist(), [u - 1, u - 1, u, u, 0, 0])
            cp.sample_into(x, p, 1, "nearest", 0, out)
            self.assertEqual(out.tolist(), [u - 1, u - 1, u, u, u - 1, u])
            for order, mode, fill, prefilter in [
                (1, "grid-constant", 0, False),
                (1, "constant", 1, False),
                (3, "constant", 0, True),
            ]:
                with self.assertRaises(ValueError):
                    cp.sample_into(x, p, order, mode, fill, out, prefilter=prefilter)
            with self.assertRaises(ValueError):
                cp.sample_into(x, p, 1, "constant", 0, p[0].view(t))
            for y in (np.nextafter(0.0, 1.0), 2.0**-200, 2.0**-65, 0.0):
                cp.sample_into(
                    np.array([[0, 1], [0, 0]], t),
                    np.array([[y], [0.5]]),
                    1,
                    "constant",
                    0,
                    out[:1],
                )
                self.assertEqual(out[0], int(y == 0))

    def test_small_deltas_at_large_offsets(self):
        for t in TYPES:
            for origin in (int(np.iinfo(t).min), int(np.iinfo(t).max) - 2**32):
                src = np.array(
                    [origin + j for j in (0, 1, 1, 0, 2**32, 0, 0, 2**32 - 1)], t
                ).reshape(2, 2, 2)
                x = np.array(
                    [0.0, 0.5, np.nextafter(0.5, 0), np.nextafter(0.5, 1), 0.7]
                )
                coords = np.array(list(product(x, repeat=3))).T.copy()
                expected = [interpolate(src, q) for q in coords.T]
                out = np.empty(coords.shape[1], t)
                cp.sample_into(src, coords, 1, "constant", 0, out)
                self.assertEqual(out.tolist(), expected)
                for start in range(0, len(out), 17):
                    stop = start + 17
                    cp.sample_into(
                        src,
                        tuple(c[start:stop] for c in coords),
                        1,
                        "constant",
                        0,
                        out[start:stop],
                    )
                self.assertEqual(out.tolist(), expected)

    def test_fraction_reference(self):
        rng = np.random.default_rng(42)
        for t in TYPES:
            for shape in [(2, 3), (3, 4, 5), (10, 10, 10)]:
                if shape[0] == 10:
                    src = np.arange(1000, dtype=t).reshape(shape)
                else:
                    src = rng.bit_generator.random_raw(shape).view(t)
                src.flags.writeable = False
                coords = rng.random((len(shape), 5, 8)) * (
                    np.array(shape)[:, None, None] - 1
                )
                coords[:, 0, 0] = np.nextafter(0.0, 1.0)
                coords[:, 0, 1] = 0.5
                coords[:, 0, 2] = [2.0**-450, 2.0**-64, 0.5][: len(shape)]
                coords[:, 0, 3] = np.array(shape) - 1
                expected = [
                    interpolate(src, q) for q in coords.reshape(len(shape), -1).T
                ]
                out = np.empty((5, 8), t)
                cp.sample_into(src, coords, 1, "constant", 0, out)
                self.assertEqual(out.ravel().tolist(), expected)

    def test_sparse_private_abi(self):
        # Ordered state belongs to the .NET host. Exercise its native symbols only.
        rng = np.random.default_rng(8)
        for t, suffix in zip(TYPES, ("i64", "u64")):
            func = getattr(cp._library(), "cp_v1_equalize_keys_" + suffix)
            func.argtypes = [c.c_void_p, c.c_uint64] * 6
            func.restype = c.c_int32
            low, high = map(int, (np.iinfo(t).min, np.iinfo(t).max))
            keys = [low, B, B + 1, high]
            for counts in ([2, 1, 0, 4], [2**62, 3, 2**62, 2**63 - 4]):
                total = sum(counts)
                prefix = [sum(counts[:i]) for i in range(5)]
                ranks = [0] * 4
                src = keys * 4 + rng.bit_generator.random_raw(160).view(t).tolist()
                expected = []
                for x in src:
                    if x in keys:
                        k = keys.index(x)
                        mass = Fraction(prefix[k])
                        if counts[k]:
                            mass += ranks[k] + Fraction(1, 2)
                            ranks[k] = (ranks[k] + 1) % counts[k]
                    else:
                        k = sum(x > key for key in keys) - 1
                        f = Fraction(x - keys[k], keys[k + 1] - keys[k])
                        mass = sum(
                            w * (prefix[j] + Fraction(counts[j], 2))
                            for w, j in [(1 - f, k), (f, k + 1)]
                        )
                    expected.append(round(low + (high - low) * mass / total))
                out = np.empty(len(src), t)
                state = np.zeros(4, np.uint64)
                arrays = [
                    np.array(src, t),
                    np.array(keys, t),
                    np.array(counts, np.uint64),
                    np.array(prefix, np.uint64),
                    state,
                    out,
                ]
                self.assertEqual(
                    func(*(v for a in arrays for v in (a.ctypes.data, a.size))), 0
                )
                self.assertEqual(out.tolist(), expected)
                self.assertEqual(state.tolist(), ranks)


if __name__ == "__main__":
    unittest.main()
