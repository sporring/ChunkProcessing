"""Private full-array calls for the experimental qim3d adapter."""

import ctypes as c
import math
from functools import lru_cache
from pathlib import Path
from sys import float_info

import numpy as np

_TYPES = {
    np.dtype(name): kind
    for name, kind in [
        ("u1", "u8"),
        ("i1", "i8"),
        ("u2", "u16"),
        ("i2", "i16"),
        ("u4", "u32"),
        ("i4", "i32"),
        ("f4", "f32"),
        ("f8", "f64"),
        ("?", "mask"),
    ]
}


_LIMITS = {
    dtype: (np.iinfo(dtype).min, np.iinfo(dtype).max) for dtype in _TYPES if dtype.kind in "iu"
}


def _kind(src, *, masks=True):
    if (
        type(src) is not np.ndarray
        or src.dtype not in _TYPES
        or (not masks and src.dtype == np.bool_)
    ):
        raise ValueError("Unsupported scalar image dtype")
    return _TYPES[src.dtype]


def _threshold_name(kind):
    if kind == "u16":
        return "threshold"
    return "threshold_array_" + kind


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
    signatures = {}
    for dtype, kind in _TYPES.items():
        signatures["maximum_volume_" + kind] = image + dst
        signatures["minimum_volume_" + kind] = image + dst
        signatures["resize_volume_" + kind] = image + [u, u, u, flag] + dst
        signatures["median_volume_" + kind] = image + [c.c_uint32, flag] + dst + dst
        if kind != "mask":
            signatures[_threshold_name(kind)] = [
                p,
                u,
                np.ctypeslib.as_ctypes_type(dtype),
                flag,
                p,
                u,
            ]
            signatures["correlate_volume_" + kind] = image + image + dst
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


def threshold_into(lib, src, level, out):
    if type(src) is np.ndarray and src.dtype == np.uint16 and type(level) is int:
        if out is None or threshold(lib, src, level, out) is NotImplemented:
            raise ValueError("Invalid UInt16 threshold input or level")
        return out
    kind = _kind(src)
    if not _dense(src, src.dtype) or not 1 <= src.ndim <= 4:
        raise ValueError("Expected a dense image of rank 1–4")
    if not _dense(out, np.bool_) or out.shape != src.shape or not out.flags.writeable:
        raise ValueError("Expected a matching writable bool destination")
    if kind == "mask":
        if not isinstance(level, (bool, int, np.bool_, np.integer)) or level not in (0, 1):
            raise ValueError("Expected a Boolean level")
        # Raw true bytes can be any nonzero value. No byte compares above 255.
        kind, level = "u8", 255 if level else 0
    elif src.dtype.kind in "iu":
        low, high = _LIMITS[src.dtype]
        if not isinstance(level, (int, np.integer)) or not low <= int(level) <= high:
            raise ValueError("Expected an integer level in the source range")
        level = int(level)
    else:
        if not isinstance(level, (float, int, np.floating, np.integer)):
            raise ValueError("Expected a floating level")
        try:
            level = float(level)
        except OverflowError as e:
            raise ValueError("Level out of range") from e
        if not math.isfinite(level) or abs(level) > float(np.finfo(src.dtype).max):
            raise ValueError("Expected a finite level in the source range")
    fn = getattr(lib, "cp_v1_" + _threshold_name(kind))
    _check(fn(src.ctypes.data, src.size, level, 0, out.ctypes.data, out.size))
    return out


def _extrema(lib, op, src, out, dtype=None):
    kind = _kind(src)
    _validate(src, out, src.dtype if dtype is None else dtype)
    fn = getattr(lib, "cp_v1_" + op + "_volume_" + kind)
    _check(fn(*src.shape, src.ctypes.data, src.size, out.ctypes.data, out.size))
    return out


def maximum_into(lib, src, out):
    return _extrema(lib, "maximum", src, out)


def minimum_into(lib, src, out):
    return _extrema(lib, "minimum", src, out)


def maximum_u16_into(lib, src, out):
    return _extrema(lib, "maximum", src, out, np.uint16)


def minimum_u16_into(lib, src, out):
    return _extrema(lib, "minimum", src, out, np.uint16)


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
    if not _volume(src, np.float32):
        raise ValueError("Expected Float32 input")
    return correlate_into(lib, src, weights, out)


def correlate_into(lib, src, weights, out):
    kind = _kind(src, masks=False)
    _validate(src, out, src.dtype)
    if not _volume(weights, np.float64 if kind == "f64" else np.float32):
        raise ValueError("Expected matching contiguous ZYX weights")
    fn = getattr(lib, "cp_v1_correlate_volume_" + kind)
    _check(
        fn(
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
    kind = _kind(src)
    _validate(src, out, src.dtype, resize=True)
    if type(mode) is not str or mode not in ("nearest", "linear"):
        raise ValueError("Expected nearest or linear")
    if kind == "mask" and mode != "nearest":
        raise ValueError("Boolean resize requires nearest sampling")
    fn = getattr(lib, "cp_v1_resize_volume_" + kind)
    _check(
        fn(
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
    """qim3d omits mode for reflection. The standalone wrapper passes its own default."""
    if (
        type(src) is not np.ndarray
        or src.dtype not in _TYPES
        or type(radius) is not int
        or not 0 <= radius < 2**32
        or type(mode) is not str
        or mode not in ("reflect", "zero")
    ):
        raise ValueError("Invalid median dtype, radius or boundary")
    _validate(src, out, src.dtype)
    fn = getattr(lib, "cp_v1_median_volume_" + _TYPES[src.dtype])
    length = (2 * radius + 1) ** sum(n > 1 for n in src.shape)
    if length > np.iinfo(np.intp).max // src.itemsize:
        raise ValueError("Median workspace size overflow")
    work = _workspace(src, scratch, length)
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
    kind = _kind(src, masks=False)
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
    fn = getattr(lib, "cp_v1_gaussian_volume_" + kind)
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
