"""Independent Float64 LAPACK checks for the planar Float32 eigensolver."""

import unittest

import chunkprocessing as cp
import numpy as np


def matrices():
    cases = [
        [0] * 6,
        [1, 0, 0, 1, 0, 1],
        [-4, 0, 0, 2, 0, 1],
        [1, 2, 3, 4, 6, 9],  # rank one
        [1, 0, 1, 1, 1, 2],  # rank two
        [5, 1, 1, 4, -1, 6],
        [-5, 1, 1, -4, -1, -6],
        [1, 2, 3, -1, 0, 2],
        [3, 1, 1, 3, 1, 3],
        [3, -1, -1, 3, -1, 3],
        [3, 1, 1, 3, 1, 3.000001],
        [1, 1e-8, 0, 1, 0, 1],
        [1, -1, 0, 1, 0, 0],
    ]
    rng = np.random.default_rng(216)
    random = rng.standard_normal((1024, 6))
    # Rotated close pairs on either side of the numerical fallback.
    q, _ = np.linalg.qr(rng.standard_normal((256, 3, 3)))
    vals = np.column_stack((np.ones(256), 1 - np.logspace(-9, -1, 256), -np.ones(256)))
    near = (q * vals[:, None, :]) @ q.transpose(0, 2, 1)
    i, j = np.triu_indices(3)
    base = np.vstack((cases, random, near[:, i, j]))
    return np.concatenate([base * s for s in [1, 1e-42, 1e-20, 1e32]]).astype(np.float32)


def check_eigen(a, result):
    i, j = np.triu_indices(3)
    matrix = np.zeros((len(a), 3, 3), np.float64)
    matrix[:, i, j] = matrix[:, j, i] = a
    expected, basis = np.linalg.eigh(matrix)
    expected = expected[:, ::-1]
    basis = basis.transpose(0, 2, 1)[:, ::-1]
    scale = abs(matrix).max(axis=(1, 2))
    bounds = 3e-6 * scale + 4 * float(np.finfo(np.float32).smallest_subnormal)
    result = result.astype(np.float64)
    values = result[:, :3]
    rows = result[:, 3:].reshape(-1, 3, 3)
    assert np.all(np.diff(values, axis=1) <= 0)
    assert np.all(abs(expected - values) <= bounds[:, None])
    assert np.all(abs(rows @ matrix - rows * values[:, :, None]) <= bounds[:, None, None])
    transpose = rows.transpose(0, 2, 1)
    assert np.all(abs((transpose * values[:, None, :]) @ rows - matrix) <= bounds[:, None, None])
    assert np.max(abs(rows @ transpose - np.eye(3))) <= 2e-6
    pivots = np.argmax(abs(rows), axis=2)
    assert np.all(np.take_along_axis(rows, pivots[:, :, None], axis=2) > 0)
    # Group only contiguous near-ties. Basis orientation is free within each group.
    close = -np.diff(expected, axis=1) <= 1e-5 * scale[:, None]
    for b0, b1 in [(False, False), (False, True), (True, False), (True, True)]:
        mask = (close[:, 0] == b0) & (close[:, 1] == b1)
        if not mask.any():
            continue
        start = 0
        for end, merge in enumerate((b0, b1, False), 1):
            if merge:
                continue
            u, v = rows[mask, start:end], basis[mask, start:end]
            if end - start == 1:
                error = np.minimum(np.linalg.norm(u - v, axis=2), np.linalg.norm(u + v, axis=2))
            else:
                error = abs(u.transpose(0, 2, 1) @ u - v.transpose(0, 2, 1) @ v)
            assert np.max(error) <= 3e-5
            start = end


class Eigen(unittest.TestCase):
    def test_reference(self):
        a = matrices()
        src = tuple(x.copy().reshape(1, 1, -1) for x in a.T)
        for x in src:
            x.flags.writeable = False
        out = np.empty((12, *src[0].shape), np.float32)
        self.assertIs(cp.symmetric_eigensystem3_into(src, out), out)
        check_eigen(a, out.reshape(12, -1).T)
        np.testing.assert_array_equal(out[3:, 0, 0, 0].reshape(3, 3), np.eye(3))
        np.testing.assert_array_equal(out[3:, 0, 0, 2].reshape(3, 3), np.eye(3)[[1, 2, 0]])
        for start, end in [(0, 1), (1, 32), (32, 257), (257, len(a))]:
            part = [x[..., start:end] for x in src]
            for k in range(4):
                res = [np.empty_like(part[0]) for _ in range(3)]
                if k:
                    self.assertIs(cp.symmetric_eigenvector3_into(part, k - 1, res), res)
                else:
                    self.assertIs(cp.symmetric_eigenvalues3_into(part, res), res)
                np.testing.assert_array_equal(res, out[3 * k : 3 * k + 3, ..., start:end])
        np.testing.assert_array_equal(np.array(src).reshape(6, -1).T, a)

    def test_cluster_on_large_offset(self):
        # Nearly equal roots on a matrix close to identity. Forming a rounded
        # trace before subtracting the offset can spoil orthogonality.
        a = np.array(
            [
                [1.0000103, 9.8610755e-5, -1.3042093e-5, 0.99999166, 1.4302584e-5, 1.0000981],
                [1.0000021, -8.196925e-7, -9.723346e-6, 1.0000099, -1.0201379e-6, 0.99999791],
            ],
            dtype=np.float32,
        )
        out = np.empty((12, 1, 1, len(a)), np.float32)
        cp.symmetric_eigensystem3_into(a.T.copy().reshape(6, 1, 1, -1), out)
        check_eigen(a, out.reshape(12, -1).T)

    def test_exceptions(self):
        a = np.zeros((6, 2, 3, 5), np.float32)
        for i in range(6):
            a[i].flat[i] = [np.nan, np.inf, -np.inf][i % 3]
        a[:, 1, 0, 0] = np.finfo(np.float32).max
        out = np.empty((12, 2, 3, 5), np.float32)
        cp.symmetric_eigensystem3_into(a, out)
        self.assertTrue(np.all(np.isnan(out.reshape(12, -1)[:, :6])))
        self.assertTrue(np.isposinf(out[0, 1, 0, 0]))
        self.assertTrue(np.isfinite(out[3:, 1, 0, 0]).all())
        for idx in [-1, 3, 2**32, 1.5, True]:
            with self.assertRaises(ValueError):
                cp.symmetric_eigenvector3_into(a, idx, out[:3])
        for bad in [out[:2], [out[0]] * 3, a[:3], out[:3, ..., ::-1], out[:3].astype(float)]:
            with self.assertRaises(ValueError):
                cp.symmetric_eigenvalues3_into(a, bad)
        for bad in [a[:5], a.astype(float), a[..., ::-1], list(a[:5]) + [a[0, :1]]]:
            with self.assertRaises(ValueError):
                cp.symmetric_eigenvalues3_into(bad, out[:3])


if __name__ == "__main__":
    unittest.main()
