"""Exact optional differential check. Use matching local release libraries."""
import ctypes as c
import os

import numpy as np


class Plane(c.Structure):
    _fields_ = [("data", c.c_void_p), ("len", c.c_uint64), ("z", c.c_uint64)]


def libraries():
    native = c.CDLL(os.environ["LOWLEVEL"]).sp_convolve_uint16_slices
    native.argtypes = [c.POINTER(c.c_void_p)] * 2 + [c.c_void_p] + [c.c_int] * 8
    native.restype = None
    cp = c.CDLL(os.environ["CHUNKPROCESSING_LIB"]).cp_v1_convolve_u16
    u, p = c.c_uint64, c.c_void_p
    cp.argtypes = [u, u, u, u, c.POINTER(Plane), u, u, u, u, p, u, p, u]
    cp.restype = c.c_int32
    return native, cp


def check():
    native, cp = libraries()
    rng = np.random.default_rng(42)
    checked = 0

    def compare(src, weights):
        nonlocal checked
        d, h, w = src.shape
        kz, ky, kx = weights.shape
        expected, actual = np.empty_like(src), np.empty_like(src)
        planes = [a.copy() for a in src]
        pointers = (c.c_void_p * d)(*(a.ctypes.data for a in planes))
        outputs = (c.c_void_p * d)(*(a.ctypes.data for a in expected))
        native(pointers, outputs, weights.ctypes.data, w, h, d, kx, ky, kz, 0, d)
        kernel = np.flip(weights).copy()  # C++ takes sampling-order coefficients.
        for z, dst in enumerate(actual):
            indices = range(max(0, z - kz // 2), min(d, z + kz // 2 + 1))
            table = (Plane * len(indices))(*(Plane(pointers[i], h * w, i) for i in indices))
            status = cp(d, h, w, z, table, len(table), kz, ky, kx,
                        kernel.ctypes.data, weights.size, dst.ctypes.data, dst.size)
            if status:
                raise RuntimeError(status)
        np.testing.assert_array_equal(actual, expected, strict=True,
                                      err_msg=f"{src.shape}, kernel {weights.shape}")
        checked += actual.size
        return actual

    for taps in ([-0.5, 1/7, 0], [0.5], [-0.5, 1, 0],
                 [3.4e38], [-3.4e38], [3.4e38, -3.4e38, 0]):
        compare(np.array([[[1, 7, 10, 0, 3, 5, 1, 65535]]], dtype="u2"),
                np.array([[taps]], dtype="f4"))
    for shape in [(1, 1, 1), (3, 5, 2), (13, 12, 263)]:
        src = rng.integers(65536, size=shape, dtype="u2")
        for k in [(3, 5, 7), (1, 1, 13), *((i, i, i) for i in (3, 5, 7, 9, 11))]:
            taps = rng.uniform(-1, 1, k).astype("f4") / np.float32(np.sqrt(np.prod(k)))
            compare(src, taps)
        for axis in (2, 1, 0):
            k = [1, 1, 1]
            k[axis] = 5
            src = compare(src, np.array([1, 4, 6, 4, 1], dtype="f4").reshape(k) / 16)
    print(f"Native UInt16 comparison passed for {checked} samples")


if __name__ == "__main__":
    check()
