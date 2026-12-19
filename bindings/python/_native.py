"""Private CPU probe. Keep the GIL and array owners for the whole call."""
import ctypes as c
from pathlib import Path

import numpy as np


class _Plane(c.Structure):
    _fields_ = [("data", c.c_void_p), ("length", c.c_uint64), ("z", c.c_uint64)]


def load(path):
    if c.sizeof(c.c_void_p) != 8 or c.sizeof(_Plane) != 24:
        return None
    try:
        lib = c.PyDLL(str(Path(path).resolve()))
        lib.cp_v1_abi.argtypes = []
        lib.cp_v1_abi.restype = c.c_uint32
        if lib.cp_v1_abi() != 1:
            return None
        u, p = c.c_uint64, c.c_void_p
        lib.cp_v1_threshold.argtypes = [p, u, c.c_uint16, c.c_uint8, p, u]
        lib.cp_v1_threshold.restype = c.c_int32
        lib.cp_v1_convolve.argtypes = [u, u, u, u, c.POINTER(_Plane), u, u, u, u, p, u, p, u]
        lib.cp_v1_convolve.restype = c.c_int32
        if hasattr(lib, "cp_v1_maximum_volume_u16"):
            lib.cp_v1_maximum_u16.argtypes = [u, u, u, u, c.POINTER(_Plane), u, p, u]
            lib.cp_v1_maximum_u16.restype = c.c_int32
            lib.cp_v1_maximum_volume_u16.argtypes = [u, u, u, p, u, p, u]
            lib.cp_v1_maximum_volume_u16.restype = c.c_int32
            lib.cp_v1_maximum_slabs_u16.argtypes = [u, u, u, u, c.POINTER(_Plane), u, p, u]
            lib.cp_v1_maximum_slabs_u16.restype = c.c_int32
        return lib
    except (OSError, AttributeError):
        return None


def _check(status):
    if status == 1:
        raise ValueError("Invalid span, kernel or plane window")
    if status == 2:
        raise ValueError("Destination overlaps input")
    if status:
        raise RuntimeError("Native execution failed. Discard output.")


def _dense(a, dtype):
    return (type(a) is np.ndarray and a.dtype == dtype and a.flags.aligned
            and a.flags.c_contiguous)


def threshold(lib, x, level, out=None):
    if (lib is None or not _dense(x, np.uint16) or not 1 <= x.ndim <= 4
            or type(level) is not int or not 0 <= level <= 65535):
        return NotImplemented
    if out is None:
        out = np.empty(x.shape, dtype=np.bool_)
    if not _dense(out, np.bool_) or out.shape != x.shape or not out.flags.writeable:
        raise ValueError("Need a matching writable contiguous bool destination")
    _check(lib.cp_v1_threshold(x.ctypes.data, x.size, level, 0, out.ctypes.data, out.size))
    return out


def maximum(lib, volume, size, *, output=None):
    """Private centered size-three UInt16 path. The caller handles fallback."""
    if (not hasattr(lib, "cp_v1_maximum_volume_u16") or type(size) is not int or size != 3
            or not _dense(volume, np.uint16) or volume.ndim != 3 or not volume.size):
        return NotImplemented
    if output is None:
        output = np.empty_like(volume)
    return maximum_u16_into(lib, volume, output)


def _volume(a):
    return _dense(a, np.uint16) and a.ndim == 3 and a.size > 0


def maximum_u16_into(lib, src, out):
    """One synchronous call over a dense volume, including singleton axes."""
    if (not _volume(src) or not _volume(out) or src.shape != out.shape
            or not out.flags.writeable):
        raise ValueError("Need matching uint16 volumes and a writable destination")
    _check(lib.cp_v1_maximum_volume_u16(*src.shape, src.ctypes.data, src.size,
                                        out.ctypes.data, out.size))
    return out


def maximum_u16_slabs_into(lib, shape_zyx, slabs, z_start, out):
    """Borrow ordered (global Z, ZYX array) slabs, including clipped halos."""
    if (type(shape_zyx) not in (tuple, list) or len(shape_zyx) != 3
            or any(type(d) is not int or not 0 < d < 2**64 for d in shape_zyx)
            or type(z_start) is not int or not 0 <= z_start < shape_zyx[0]
            or type(slabs) not in (tuple, list) or not 0 < len(slabs) <= shape_zyx[0]
            or not _volume(out) or not out.flags.writeable
            or out.shape[1:] != tuple(shape_zyx[1:])):
        raise ValueError("Invalid maximum output, slab list or coordinates")
    table = (_Plane * len(slabs))()
    for i, pair in enumerate(slabs):
        if type(pair) not in (tuple, list) or len(pair) != 2:
            raise ValueError("Expected (global Z, ZYX array)")
        z, a = pair
        if (type(z) is not int or not 0 <= z < shape_zyx[0]
                or not _volume(a) or a.shape[1:] != out.shape[1:]):
            raise ValueError("Invalid input slab")
        # slabs retains every array owner through the synchronous call.
        table[i] = _Plane(a.ctypes.data, a.size, z)
    _check(lib.cp_v1_maximum_slabs_u16(*shape_zyx, z_start, table, len(table),
                                       out.ctypes.data, out.size))
    return out


def convolve_plane_into(lib, depth, z, window, weights, out):
    """window holds (global Z, native float32 XY plane) pairs in ascending Z."""
    if lib is None:
        return NotImplemented
    if (type(depth) is not int or type(z) is not int or not 0 <= z < depth < 2**64
            or not _dense(weights, np.float32) or weights.ndim != 3
            or not _dense(out, np.float32) or out.ndim != 2 or not out.flags.writeable
            or type(window) not in (list, tuple) or not 1 <= len(window) <= 11):
        raise ValueError("Invalid convolution buffers or coordinates")
    table = (_Plane * len(window))()
    owners = []
    for i, (index, plane) in enumerate(window):
        if (type(index) is not int or not 0 <= index < depth
                or not _dense(plane, np.float32) or plane.shape != out.shape):
            raise ValueError("Invalid XY plane")
        owners.append(plane)  # ctypes.data alone does not retain an array
        table[i] = _Plane(plane.ctypes.data, plane.size, index)
    _check(lib.cp_v1_convolve(depth, *out.shape, z, table, len(table), *weights.shape,
                              weights.ctypes.data, weights.size, out.ctypes.data, out.size))
    return out
