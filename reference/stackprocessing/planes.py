"""Opt-in differential checks with StackProcessing's installed lowlevel exports."""

import ctypes as c
import os

import numpy as np
from u16 import Plane

cp = c.CDLL(os.environ["CHUNKPROCESSING_LIB"])
sp = c.CDLL(os.environ["LOWLEVEL"])
p, u, i, f = c.c_void_p, c.c_uint64, c.c_int32, c.c_double
TYPES = [("u1", "u8"), ("i1", "i8"), ("u2", "u16"), ("i2", "i16"), ("i4", "i32"), ("f4", "f32")]


def call(lib, name, types, args):
    fn = getattr(lib, name)
    fn.argtypes = types
    fn.restype = i

    def run():
        if status := fn(*args):
            raise RuntimeError(name, status)

    return run


def geometry(op, a, b, shape, mode, params):
    h, w = a.shape
    oh, ow = shape
    actual = np.empty(shape, dtype=a.dtype)
    expected = np.empty_like(actual)
    code = 1 + next(j for j, (dtype, _) in enumerate(TYPES) if a.dtype == dtype)
    kind = TYPES[code - 1][1]
    src = a.ctypes.data
    dst = expected.ctypes.data
    if op == "euler2d":
        native = call(
            sp,
            "sp_euler_2d",
            [p, p, i, i, i] + [f] * 5 + [i, i],
            (src, dst, code, w, h, *params, mode),
        )
        signature = [u, u] + [f] * 5 + [c.c_uint8, i]
        args = (h, w, *params, mode)
    else:
        pair = op == "resize_pair"
        inputs = [src, b.ctypes.data] if pair else [src]
        name = "sp_resize_3d_pair_slice" if pair else "sp_resample_2d"
        native = call(
            sp,
            name,
            [p] * (len(inputs) + 1) + [i] * 5 + [f] * len(params) + [i],
            (*inputs, dst, code, w, h, ow, oh, *params, mode),
        )
        signature = [u] * 4 + [f] * len(params) + [i]
        args = (h, w, oh, ow, *params, mode)
    if op == "resize_pair":
        args += (src, a.size, b.ctypes.data, b.size)
        signature += [p, u, p, u]
    else:
        args += (src, a.size)
        signature += [p, u]
    candidate = call(
        cp, "cp_v1_" + op + "_" + kind, signature + [p, u], (*args, actual.ctypes.data, actual.size)
    )

    def verify():
        message = f"{op} {a.dtype} {a.shape} to {shape} {mode} {params}"
        if code == 6:
            np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6, err_msg=message)
        else:
            np.testing.assert_array_equal(actual, expected, strict=True, err_msg=message)

    # Closures keep the borrowed arrays live across repeated calls.
    return native, candidate, verify, (a, b, actual, expected)


def distance(masks, z, batch, r):
    d, h, w = masks.shape
    end = z + batch
    first = max(0, z - r)
    last = min(d, end + r)
    real = [a.copy() for a in masks[first:last]]
    zero = np.zeros((h, w), dtype="u1")
    padded = [zero] * max(0, r - z) + real + [zero] * max(0, end + r - d)
    actual = [np.empty((h, w), dtype="f4") for _ in range(batch)]
    expected = [np.empty_like(x) for x in actual]
    inputs = (p * len(padded))(*(a.ctypes.data for a in padded))
    outputs = (p * batch)(*(a.ctypes.data for a in expected))
    native = call(
        sp,
        "sp_signed_distance_band_uint8_slices",
        [p, p] + [i] * 5 + [c.c_float],
        (inputs, outputs, w, h, len(padded), r, batch, r),
    )
    src = (Plane * len(real))(
        *(Plane(a.ctypes.data, a.size, first + j) for j, a in enumerate(real))
    )
    dst = (Plane * batch)(*(Plane(a.ctypes.data, a.size, z + j) for j, a in enumerate(actual)))
    field = np.empty((min(d, batch + 2 * r), h, w), dtype="f8")
    line = np.empty(3 * max(field.shape), dtype="f8")
    candidate = call(
        cp,
        "cp_v1_signed_distance_slab",
        [u, u, u, c.c_uint32, p, u, p, u, p, u, p, u],
        (
            d,
            h,
            w,
            r,
            src,
            len(src),
            dst,
            batch,
            field.ctypes.data,
            field.size,
            line.ctypes.data,
            line.nbytes,
        ),
    )

    def verify():
        for a, b in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
            np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-6, equal_nan=True)

    return native, candidate, verify, (real, zero, actual, expected, field, line)


def check():
    rng = np.random.default_rng(42)
    counts = {"geometry": 0, "distance": 0}

    def compare(name, case):
        old, new, verify, _ = case
        old()
        new()
        verify()
        counts[name] += 1

    for dtype, _ in TYPES:
        for h, w in [(1, 1), (1, 7), (7, 1), (5, 9), (24, 31)]:
            if dtype == "f4":
                a, b = rng.uniform(-50, 50, (2, h, w)).astype(dtype)
            else:
                limits = np.iinfo(dtype)
                a, b = rng.integers(limits.min, limits.max, (2, h, w), endpoint=True, dtype=dtype)
            for mode in [0, 1]:
                for sx, sy in [(1.0, 1.0), (0.5, 0.75), (1.2, 0.7), (1 / 3, 1.9)]:
                    target = (h + 2, w + 3)
                    compare("geometry", geometry("resample2d", a, b, target, mode, (sx, sy)))
                    for t in (0.0, 0.17, 0.5, 0.9, 1.0):
                        compare(
                            "geometry",
                            geometry(
                                "resize_pair", a, a if t == 0.9 else b, target, mode, (sx, sy, t)
                            ),
                        )
                for inverse in (0, 1):
                    for angle, dx, dy in [
                        (0.0, 0.0, 0.0),
                        (0.0, -0.5, 0.5),
                        (0.37, 0.2, -0.75),
                        (-0.61, 0.0, 0.0),
                        (np.pi / 2, 0.0, 0.0),
                    ]:
                        compare(
                            "geometry",
                            geometry(
                                "euler2d", a, b, (h, w), mode, (0.5, w / 3, angle, dx, dy, inverse)
                            ),
                        )
    for shape in [(1, 1, 1), (3, 2, 7), (9, 7, 5), (11, 19, 37)]:
        random = rng.integers(0, 2, size=shape, dtype="u1")
        point = np.zeros_like(random)
        point[tuple(n // 2 for n in shape)] = 1
        for data in [random, point, np.zeros_like(random), np.full_like(random, 255)]:
            for r in (1, 2, 4, 9):
                for batch in (1, 3, 7):
                    for z in range(0, len(data), batch):
                        compare("distance", distance(data, z, min(batch, len(data) - z), r))
    print("StackProcessing plane comparisons passed", counts)


if __name__ == "__main__":
    check()
