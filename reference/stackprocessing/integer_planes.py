"""Opt-in comparison of fixed and axis planes against a local lowlevel build."""

import ctypes as c
import os
import sys

import numpy as np
from u16 import Plane


def check_fused(src, taps, axis, actual, expected):
    """Check every C++ discrepancy with scalar FMA at the specified precision."""
    differing = np.argwhere(actual != expected)
    if not len(differing):
        return 0
    lib = c.CDLL("ucrtbase.dll" if sys.platform == "win32" else None)
    wide = src.dtype == np.int32
    real = c.c_double if wide else c.c_float
    fma = lib.fma if wide else lib.fmaf
    fma.argtypes = [real] * 3
    fma.restype = real
    if axis is not None:
        shape = [1, 1, 1]
        shape["zyx".index(axis)] = taps.size
        taps = taps.reshape(shape)
    limits = None if src.dtype.kind == "f" else np.iinfo(src.dtype)
    radius = np.array(taps.shape) // 2
    for pos in differing:
        total = 0.0
        start = pos - radius
        lo = np.maximum(0, start)
        hi = np.minimum(src.shape, pos + radius + 1)
        samples = src[tuple(map(slice, lo, hi))]
        weights = taps[tuple(map(slice, lo - start, hi - start))]
        for value, weight in zip(samples.flat, weights.flat, strict=True):
            total = fma(float(value), float(weight), total)
        # Probe coefficients and inputs keep all partials finite.
        fused = total if limits is None else min(limits.max, max(limits.min, round(total)))
        if actual[tuple(pos)] != fused:
            raise AssertionError((src.dtype, axis, pos, actual[tuple(pos)], fused))
    return len(differing)


def compare(lowlevel, cp, src, taps, axis=None):
    depth, height, width = src.shape
    kind = src.dtype.name
    suffix = "i" if src.dtype.kind == "i" else "u"
    suffix += str(8 * src.itemsize)
    u, p = c.c_uint64, c.c_void_p
    if axis is None:
        operation = kind
        symbol = f"cp_v1_convolve_{suffix}"
        kz, ky, kx = taps.shape
        extra = (kx, ky, kz)
        args = (kz, ky, kx)
        types = [u] * 3
    else:
        operation = f"{kind}_{axis}"
        symbol = f"cp_v1_convolve_axis_{suffix}"
        kz = taps.size if axis == "z" else 1
        extra = (taps.size,)
        args = ("xyz".index(axis),)
        types = [c.c_int32]
    native = getattr(lowlevel, f"sp_convolve_{operation}_slices")
    native.argtypes = [c.POINTER(p)] * 2 + [p] + [c.c_int] * (5 + len(extra))
    native.restype = None
    rust = getattr(cp, symbol)
    rust.argtypes = [u] * 4 + [c.POINTER(Plane), u] + types + [p, u, p, u]
    rust.restype = c.c_int32
    planes = [a.copy() for a in src]
    pointers = (p * depth)(*(a.ctypes.data for a in planes))
    expected, actual = np.empty_like(src), np.empty_like(src)
    outputs = (p * depth)(*(a.ctypes.data for a in expected))
    native(pointers, outputs, taps.ctypes.data, width, height, depth, *extra, 0, depth)
    kernel = np.flip(taps).copy()  # C++ takes sampling-order coefficients.
    for z, dst in enumerate(actual):
        indices = range(max(0, z - kz // 2), min(depth, z + kz // 2 + 1))
        table = (Plane * len(indices))(*(Plane(pointers[i], dst.size, i) for i in indices))
        status = rust(
            depth,
            height,
            width,
            z,
            table,
            len(table),
            *args,
            kernel.ctypes.data,
            taps.size,
            dst.ctypes.data,
            dst.size,
        )
        if status:
            raise RuntimeError(status)
    changes = check_fused(src, taps, axis, actual, expected)
    delta = np.abs(actual.astype("i8") - expected).max() if changes else 0
    return actual, changes, delta


def check_type(lowlevel, cp, rng, dtype):
    counts = [0, 0]
    changed = [0, 0]
    largest = [0, 0]
    limits = np.iinfo(dtype)

    def run(src, taps, axis=None):
        result, differences, delta = compare(lowlevel, cp, src, taps, axis)
        i = int(axis is not None)
        changed[i] += differences
        counts[i] += result.size
        largest[i] = max(largest[i], delta)
        return result

    for shape in [(1, 1, 1), (3, 17, 1), (7, 5, 3), (5, 9, 131), (67, 2, 9)]:
        src = rng.integers(limits.min, limits.max + 1, shape, dtype=dtype)
        src.flat[0] = limits.max
        src.flat[-1] = limits.min
        for kernel in [(1, 1, 1), (3, 3, 5), (3, 1, 9), (1, 3, 13), (13, 3, 3), (65, 1, 1)]:
            weights = rng.uniform(-0.2, 0.3, kernel).astype("f4")
            run(src, weights)
        if dtype != "i2":
            for n in (1, 3, 5, 7, 9, 11, 13, 17, 65, 129):
                taps = rng.uniform(-0.2, 0.3, n).astype("f4")
                out = src
                for axis in "xyz":
                    out = run(out, taps, axis)
    # Exact half after a split product, just above it with a fused addition.
    for n in (5, 7, 9, 13, 17, 65):
        taps = np.zeros(n, dtype="f4")
        for offset in (0, 1, 2):
            taps.fill(0)
            taps[offset : offset + 2] = [-0.5, 1 / 7]
            line = np.full((1, 1, n), 7, dtype=dtype)
            line.flat[0] = 1
            run(line, taps.reshape(1, 1, n))
            if dtype != "i2":
                run(line, taps, "x")
                run(line.reshape(1, n, 1), taps, "y")
    print(limits.dtype.name, "fixed and axis samples", *counts,
          "verified differences", *changed, "max absolute differences", *largest)


def main():
    lowlevel = c.CDLL(os.environ["LOWLEVEL"])
    cp = c.CDLL(os.environ["CHUNKPROCESSING_LIB"])
    rng = np.random.default_rng(20261219)
    for dtype in ("u1", "i1", "u2", "i2", "i4"):
        check_type(lowlevel, cp, rng, dtype)


if __name__ == "__main__":
    main()
