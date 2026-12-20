"""Private full-array calls for the experimental qim3d adapter."""

import ctypes as c
from functools import lru_cache
from pathlib import Path
from sys import float_info

import numpy as np


@lru_cache(maxsize=1)
def _load(path):
    lib = c.CDLL(path)  # Synchronous calls release the GIL. No Python callbacks.
    lib.cp_v1_abi.argtypes = []
    lib.cp_v1_abi.restype = c.c_uint32
    if lib.cp_v1_abi() != 1:
        return None
    u, p, flag = c.c_uint64, c.c_void_p, c.c_uint8
    image = [u, u, u, p, u]
    dst = [p, u]
    signatures = {
        "threshold": [p, u, c.c_uint16, flag, p, u],
        "maximum_volume_u16": image + dst,
        "minimum_volume_u16": image + dst,
        "resize_volume_f32": image + [u, u, u, flag] + dst,
        "correlate_volume_f32": image + image + dst,
    }
    for kind in ("u8", "u16", "i32", "f32"):
        signatures["median_volume_" + kind] = image + [c.c_uint32, flag] + dst + dst
    for kind in ("u16", "f32"):
        signatures["gaussian_volume_" + kind] = image + [p, p] + dst + dst
    for name, args in signatures.items():
        fn = getattr(lib, "cp_v1_" + name, None)
        if fn is not None:  # Older v1 libraries still support the threshold probe.
            fn.argtypes = args
            fn.restype = c.c_int32
    return lib if hasattr(lib, "cp_v1_threshold") else None


def load(path):
    if not path or c.sizeof(c.c_void_p) != 8:
        return None
    try:
        return _load(str(Path(path).resolve()))
    except (OSError, AttributeError):
        return None


def _check(status):
    if status == 1:
        raise ValueError("Invalid array, kernel or workspace")
    if status == 2:
        raise ValueError("Writable arrays overlap other storage")
    if status:
        raise RuntimeError("Native execution failed. Discard output.")


def _dense(a, dtype):
    return (
        type(a) is np.ndarray
        and a.dtype == dtype
        and a.dtype.metadata is None
        and a.flags.aligned
        and a.flags.c_contiguous
        and min(a.strides, default=0) >= 0
    )


def _volume(a, dtype):
    return _dense(a, dtype) and a.ndim == 3 and a.size > 0


def _validate(src, out, dtype, *, resize=False):
    if (
        not _volume(src, dtype)
        or not _volume(out, dtype)
        or not out.flags.writeable
        or (not resize and src.shape != out.shape)
    ):
        raise ValueError("Expected contiguous ZYX arrays and a writable destination")


def threshold(lib, x, level, out=None):
    if (
        lib is None
        or not _dense(x, np.uint16)
        or not 1 <= x.ndim <= 4
        or type(level) is not int
        or not 0 <= level <= 65535
    ):
        return NotImplemented
    if out is None:
        out = np.empty(x.shape, dtype=np.bool_)
    if not _dense(out, np.bool_) or out.shape != x.shape or not out.flags.writeable:
        raise ValueError("Need a matching writable contiguous bool destination")
    _check(lib.cp_v1_threshold(x.ctypes.data, x.size, level, 0, out.ctypes.data, out.size))
    return out


def _extrema(fn, src, out):
    _validate(src, out, np.uint16)
    _check(fn(*src.shape, src.ctypes.data, src.size, out.ctypes.data, out.size))
    return out


def maximum_u16_into(lib, src, out):
    return _extrema(lib.cp_v1_maximum_volume_u16, src, out)


def minimum_u16_into(lib, src, out):
    return _extrema(lib.cp_v1_minimum_volume_u16, src, out)


def maximum(lib, volume, size, *, output=None):
    if (
        not hasattr(lib, "cp_v1_maximum_volume_u16")
        or type(size) is not int
        or size != 3
        or not _volume(volume, np.uint16)
    ):
        return NotImplemented
    return maximum_u16_into(lib, volume, np.empty_like(volume) if output is None else output)


def minimum(lib, volume, size, *, output=None):
    if (
        not hasattr(lib, "cp_v1_minimum_volume_u16")
        or type(size) is not int
        or size != 3
        or not _volume(volume, np.uint16)
    ):
        return NotImplemented
    return minimum_u16_into(lib, volume, np.empty_like(volume) if output is None else output)


def correlate_f32_into(lib, src, weights, out):
    _validate(src, out, np.float32)
    if not _volume(weights, np.float32):
        raise ValueError("Expected contiguous Float32 ZYX weights")
    _check(
        lib.cp_v1_correlate_volume_f32(
            *src.shape,
            src.ctypes.data,
            src.size,
            *weights.shape,
            weights.ctypes.data,
            weights.size,
            out.ctypes.data,
            out.size,
        )
    )
    return out


def resize_into(lib, src, out, *, mode="linear"):
    _validate(src, out, np.float32, resize=True)
    if type(mode) is not str or mode not in ("nearest", "linear"):
        raise ValueError("Expected nearest or linear")
    _check(
        lib.cp_v1_resize_volume_f32(
            *src.shape,
            src.ctypes.data,
            src.size,
            *out.shape,
            mode == "linear",
            out.ctypes.data,
            out.size,
        )
    )
    return out


_TYPES = {np.dtype(t): k for t, k in [("u1", "u8"), ("u2", "u16"), ("i4", "i32"), ("f4", "f32")]}


def _workspace(src, scratch, length):
    if scratch is None:
        if not length:
            return None
        return np.empty(length, dtype=src.dtype)
    if (
        not _dense(scratch, src.dtype)
        or not scratch.flags.writeable
        or scratch.ndim != 1
        or scratch.size < length
    ):
        raise ValueError("Expected a writable flat workspace of the required dtype and length")
    return scratch if scratch.size else None


def median_into(lib, src, radius, out, *, mode="reflect", scratch=None):
    if (
        type(src) is not np.ndarray
        or src.dtype not in _TYPES
        or type(radius) is not int
        or not 0 <= radius <= 31
        or type(mode) is not str
        or mode not in ("reflect", "zero")
    ):
        raise ValueError("Invalid median dtype, radius or boundary")
    _validate(src, out, src.dtype)
    fn = getattr(lib, "cp_v1_median_volume_" + _TYPES[src.dtype])
    work = _workspace(src, scratch, (2 * radius + 1) ** sum(n > 1 for n in src.shape))
    _check(
        fn(
            *src.shape,
            src.ctypes.data,
            src.size,
            radius,
            mode == "reflect",
            out.ctypes.data,
            out.size,
            work.ctypes.data,
            work.size,
        )
    )
    return out


def _triple(value):
    values = tuple(value) if type(value) in (tuple, list) else (value,) * 3
    if len(values) != 3:
        raise ValueError("Expected a scalar or ZYX triple")
    return values


def gaussian_zyx_into(lib, src, sigma, out, *, radius=None, scratch=None):
    if type(src) is not np.ndarray or src.dtype not in (np.uint16, np.float32):
        raise ValueError("Expected UInt16 or Float32")
    _validate(src, out, src.dtype)
    values = _triple(sigma)
    if any(type(s) not in (int, float) or not 0 <= s <= float_info.max for s in values):
        raise ValueError("Expected finite nonnegative sigmas")
    sigmas = (c.c_double * 3)(*values)
    radii = None
    if radius is not None:
        sizes = _triple(radius)
        if any(type(r) is not int or not 0 <= r < 2**63 for r in sizes):
            raise ValueError("Invalid radius")
        radii = (c.c_uint64 * 3)(*sizes)
    fn = getattr(lib, "cp_v1_gaussian_volume_" + _TYPES[src.dtype])
    planes = max(0, sum(s > 0 for s in values) - 1)
    work = _workspace(src, scratch, planes * src.shape[1] * src.shape[2])
    _check(
        fn(
            *src.shape,
            src.ctypes.data,
            src.size,
            sigmas,
            radii,
            out.ctypes.data,
            out.size,
            None if work is None else work.ctypes.data,
            0 if work is None else work.size,
        )
    )
    return out
