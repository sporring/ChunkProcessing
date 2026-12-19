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
        if hasattr(lib, "cp_v1_maximum_u16"):
            lib.cp_v1_maximum_u16.argtypes = [u, u, u, u, c.POINTER(_Plane), u, p, u]
            lib.cp_v1_maximum_u16.restype = c.c_int32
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
    if (not hasattr(lib, "cp_v1_maximum_u16") or type(size) is not int or size != 3
            or not _dense(volume, np.uint16) or volume.ndim != 3 or not volume.size):
        return NotImplemented
    if output is None:
        output = np.empty_like(volume)
    if (not _dense(output, np.uint16) or output.shape != volume.shape
            or not output.flags.writeable or np.shares_memory(volume, output)):
        raise ValueError("Need a matching disjoint writable contiguous uint16 destination")
    depth, height, width = volume.shape
    area = height * width
    stride = area * volume.itemsize
    src, dst = volume.ctypes.data, output.ctypes.data
    table = (_Plane * 3)()
    for z in range(depth):
        neighbors = range(max(0, z - 1), min(depth, z + 2))
        for i, index in enumerate(neighbors):
            table[i] = _Plane(src + index * stride, area, index)
        _check(lib.cp_v1_maximum_u16(depth, height, width, z, table, len(neighbors),
                                   dst + z * stride, area))
    return output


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
