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
        border = [flag, c.c_double]
        signatures["neighborhood_volume_" + kind] = image + [flag, p, u] + border + dst + dst
        signatures["rectangle_volume_" + kind] = signatures["neighborhood_volume_" + kind]
        if kind in ("u32", "i32"):
            signatures["sobel_saturate_volume_" + kind] = image + [flag] + dst
        if kind in ("f32", "f64"):
            signatures["analysis_volume_" + kind] = (
                image + [flag, flag, c.c_double, c.c_double, p, u, u] + dst
            )
        if kind != "mask":
            signatures["sobel_volume_" + kind] = image + [flag] + dst
            signatures["gaussian_mode_volume_" + kind] = image + [p, p] + border + dst + dst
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


_MODES = ("reflect", "mirror", "nearest", "wrap", "constant")
_OPERATIONS = (
    "median",
    "minimum",
    "maximum",
    "dilation",
    "opening",
    "closing",
    "white_tophat",
    "black_tophat",
)


def _boundary(mode, cval, dtype=None):
    if type(mode) is not str or mode not in _MODES:
        raise ValueError("Invalid boundary mode")
    if not isinstance(cval, (int, float, np.integer, np.floating, np.bool_)):
        raise ValueError("Expected a finite constant")  # noqa: TRY004 - adapter contract
    try:
        value = float(cval)
    except OverflowError as e:
        raise ValueError("Constant out of range") from e
    if not math.isfinite(value):
        raise ValueError("Expected a finite constant")
    if dtype is not None:
        if dtype.kind == "f":
            if abs(value) > float(np.finfo(dtype).max):
                raise ValueError("Constant out of range")
        else:
            lo, hi = _LIMITS.get(dtype, (0, 1))
            if not value.is_integer() or not lo <= value <= hi:
                raise ValueError("Expected a constant in the source type")
    return _MODES.index(mode), value


def _spatial(src, out, dtype, output_dtype=None):
    if not (
        _dense(src, dtype)
        and src.size
        and src.ndim in (2, 3)
        and _dense(out, dtype if output_dtype is None else output_dtype)
        and out.shape == src.shape
        and out.flags.writeable
    ):
        raise ValueError("Expected matching contiguous YX or ZYX arrays and writable output")
    return (1,) + src.shape if src.ndim == 2 else src.shape


def _span(work):
    return (None, 0) if work is None else (work.ctypes.data, work.size)


def gaussian_zyx_into(lib, src, sigma, out, *, radius=None, scratch=None, mode="reflect", cval=0):
    kind = _kind(src, masks=False)
    shape = _spatial(src, out, src.dtype)
    border = _boundary(mode, cval)

    def triple(value):
        if src.ndim == 3:
            return _triple(value)
        pair = tuple(value) if type(value) in (tuple, list) else (value, value)
        if len(pair) != 2:
            raise ValueError("Expected a scalar or YX pair")
        return (0, *pair)

    values = triple(sigma)
    if any(type(s) not in (int, float) or not 0 <= s <= float_info.max for s in values):
        raise ValueError("Expected finite nonnegative sigmas")
    sigmas = (c.c_double * 3)(*values)
    radii = None
    if radius is not None:
        sizes = triple(radius)
        if any(type(r) is not int or not 0 <= r < 2**63 for r in sizes):
            raise ValueError("Invalid radius")
        radii = (c.c_uint64 * 3)(*sizes)
    if mode == "reflect":
        fn = getattr(lib, "cp_v1_gaussian_volume_" + kind)
        border = ()
    else:
        fn = getattr(lib, "cp_v1_gaussian_mode_volume_" + kind)
    planes = max(0, sum(s > 0 for s in values) - 1)
    work = _workspace(src, scratch, planes * shape[1] * shape[2])
    _check(
        fn(
            *shape,
            src.ctypes.data,
            src.size,
            sigmas,
            radii,
            *border,
            out.ctypes.data,
            out.size,
            None if work is None else work.ctypes.data,
            0 if work is None else work.size,
        )
    )
    return out


gaussian_into = gaussian_zyx_into


def sobel_magnitude_into(lib, src, out, work=None, *, directional="wrap"):
    kind = _kind(src, masks=False)
    promoted = src.dtype if src.dtype.kind == "f" else np.dtype(f"f{2 * src.itemsize}")
    shape = _spatial(src, out, src.dtype, promoted)
    if work is not None:
        _workspace(src, work, 0)
        if np.shares_memory(work, src) or np.shares_memory(work, out):
            raise ValueError("Workspace overlaps an image")
    if directional == "wrap":
        fn = getattr(lib, "cp_v1_sobel_volume_" + kind)
    elif directional == "saturate" and kind in ("i32", "u32"):
        fn = getattr(lib, "cp_v1_sobel_saturate_volume_" + kind)
    else:
        raise ValueError("Invalid Sobel directional storage policy")
    _check(fn(*shape, src.ctypes.data, src.size, src.ndim, out.ctypes.data, out.size))
    return out


def _integers(value):
    if isinstance(value, (tuple, list)):
        if len(value) not in (2, 3):
            raise ValueError("Expected a YX or ZYX tuple")
        values = tuple(value)
    else:
        values = (value,)
    if not 1 <= len(values) <= 3 or any(
        isinstance(i, bool) or not isinstance(i, (int, np.integer)) for i in values
    ):
        raise ValueError("Expected integers")
    return tuple(map(int, values))


class _Neighborhood:
    def __init__(self, lib, op, dtype, size, footprint, origin, mode, cval):
        self._lib = lib
        self._op = op
        if dtype is None:
            raise ValueError("Missing neighborhood dtype")
        try:
            self.dtype = np.dtype(dtype)
        except TypeError as e:
            raise ValueError("Invalid neighborhood dtype") from e
        if self.dtype.metadata is not None or self.dtype not in _TYPES:
            raise ValueError("Unsupported neighborhood dtype")
        if self.dtype.kind == "b" and op in (6, 7):
            raise ValueError("Boolean subtraction is not supported")
        self._border = _boundary(mode, cval, self.dtype)
        if (size is None) == (footprint is None):
            raise ValueError("Specify exactly one of size or footprint")
        self._origin = _integers(origin)
        self._cache = {}
        if footprint is not None:
            if (
                type(footprint) is not np.ndarray
                or footprint.dtype != np.bool_
                or footprint.ndim not in (2, 3)
                or not footprint.size
            ):
                raise ValueError("Expected a Boolean YX or ZYX footprint")
            size = footprint.shape
        self._size = _integers(size)
        if any(not 0 < n < 2**31 for n in self._size):
            raise ValueError("Invalid neighborhood size")
        rank = max(len(self._size), len(self._origin))
        if rank > 1:
            self._prepare(rank, footprint)

    def _prepare(self, rank, footprint=None):
        if rank in self._cache:
            return self._cache[rank]
        sizes = self._size * rank if len(self._size) == 1 else self._size
        origin = self._origin * rank if len(self._origin) == 1 else self._origin
        if len(sizes) != rank or len(origin) != rank:
            raise ValueError("Neighborhood rank mismatch")
        anchor = tuple(n // 2 + o for n, o in zip(sizes, origin))
        if any(not 0 <= a < n for a, n in zip(anchor, sizes)):
            raise ValueError("Origin outside footprint")
        if self._op and max(sizes) > 3 and (footprint is None or footprint.all()):
            # A compact rectangular plan never enumerates the active voxels.
            if rank == 2:
                sizes = (1, *sizes)
                anchor = (0, *anchor)
            descriptor = np.array((sizes, anchor), dtype=np.int32)
            descriptor.flags.writeable = False
            info = (None, descriptor, None, 0)
            self._cache[rank] = info
            return info
        count = math.prod(sizes)
        if count > np.iinfo(np.intp).max // 12:
            raise ValueError("Neighborhood size overflow")
        # Dispatch existing reflected cubes before allocating any offset table.
        fast = None
        if (
            self._border[0] == 0
            and not any(origin)
            and len(set(sizes)) == 1
            and sizes[0] % 2
            and (footprint is None or footprint.all())
        ):
            if self._op == 0:
                fast = median_into
            elif sizes[0] == 3 and self._op in (1, 2, 3):
                fast = minimum_into if self._op == 1 else maximum_into
        offsets = None
        planes = 0
        if fast is None:
            if footprint is not None:
                active = np.nonzero(footprint)
                count = active[0].size
                if not count:
                    raise ValueError("Empty footprint")
            offsets = np.zeros((count, 3), dtype=np.int32)
            axes = (0, 2) if rank == 2 else (0, 1, 2)
            for i, axis in enumerate(axes):
                if footprint is None:
                    grid = offsets[:, axis].reshape(sizes)
                    grid[:] = (np.arange(sizes[i], dtype=np.int32) - anchor[i]).reshape(
                        (-1,) + (1,) * (rank - i - 1)
                    )
                else:
                    offsets[:, axis] = active[i] - anchor[i]
            offsets.flags.writeable = False
            if self._op >= 4:
                planes = min(count, 1 + int(np.ptp(offsets[:, 0])))
        info = fast, offsets, count, planes
        self._cache[rank] = info
        return info

    def workspace(self, shape):
        shape = _integers(shape)
        if (
            len(shape) not in (2, 3)
            or min(shape) <= 0
            or math.prod(shape) > np.iinfo(np.intp).max // self.dtype.itemsize
        ):
            raise ValueError("Invalid image shape")
        fast, _, count, planes = self._prepare(len(shape))
        if count is None:
            return 6 * max(shape)
        if fast is median_into:
            return self._size[0] ** sum(v > 1 for v in shape)
        if self._op == 0:
            return count
        if planes >= shape[0]:
            return min(count, max(1, math.prod(shape[:-1]) - 1)) * shape[-1]
        return planes * math.prod(shape[1:])

    def apply_into(self, src, out, work=None):
        shape = _spatial(src, out, self.dtype)
        length = self.workspace(src.shape)
        fast, offsets, count, _ = self._cache[src.ndim]
        scratch = _workspace(src, work, length)
        if fast is not None:
            a, b = (src, out) if src.ndim == 3 else (src[None], out[None])
            if fast is median_into:
                fast(self._lib, a, self._size[0] // 2, b, mode="reflect", scratch=scratch)
            else:
                if scratch is not None and (
                    np.shares_memory(scratch, src) or np.shares_memory(scratch, out)
                ):
                    raise ValueError("Workspace overlaps an image")
                fast(self._lib, a, b)
            return out
        if count is not None and src.ndim == 2:
            shape = (src.shape[0], 1, src.shape[1])
        op = "rectangle" if count is None else "neighborhood"
        fn = getattr(self._lib, f"cp_v1_{op}_volume_" + _TYPES[self.dtype])
        _check(
            fn(
                *shape,
                src.ctypes.data,
                src.size,
                self._op,
                offsets.ctypes.data,
                offsets.size,
                *self._border,
                out.ctypes.data,
                out.size,
                *_span(scratch),
            )
        )
        return out


def median_plan(lib, dtype, size=None, footprint=None, origin=0, mode="reflect", cval=0):
    return _Neighborhood(lib, 0, dtype, size, footprint, origin, mode, cval)


def grey_plan(lib, kind, dtype, footprint=None, origin=0, mode="reflect", cval=0, *, size=None):
    if kind == "erosion":
        kind = "minimum"
    if kind not in _OPERATIONS[1:]:
        raise ValueError("Unknown grayscale operation")
    return _Neighborhood(lib, _OPERATIONS.index(kind), dtype, size, footprint, origin, mode, cval)


def _components(out, leading, shape, dtype):
    if type(out) is np.ndarray:
        if out.shape != leading + shape:
            raise ValueError("Wrong component shape")
        parts = [out[i] for i in np.ndindex(leading)]
    elif type(out) in (tuple, list) and len(out) == math.prod(leading):
        parts = list(out)
    else:
        raise ValueError("Wrong number of component arrays")
    if any(not _dense(v, dtype) or v.shape != shape or not v.flags.writeable for v in parts):
        raise ValueError("Expected writable disjoint ZYX components")
    return parts


def _scale(value):
    if type(value) not in (int, float) or not 0 <= value <= float_info.max:
        raise ValueError("Expected a finite nonnegative scale")
    return float(value)


class _Analysis:
    def __init__(self, lib, dtype, kind, method, sigma, rho=0):
        self._lib = lib
        try:
            self.dtype = np.dtype(dtype)
        except TypeError as e:
            raise ValueError("Invalid analysis dtype") from e
        if (
            dtype is None
            or self.dtype.metadata is not None
            or self.dtype not in (np.dtype("f4"), np.dtype("f8"))
        ):
            raise ValueError("Expected Float32 or Float64")
        methods = ("centered", "gaussian", "centered4")
        if method not in methods:
            raise ValueError("Unknown differentiation method")
        self._kind = kind
        self._method = methods.index(method)
        self._sigma = _scale(sigma)
        self._rho = _scale(rho)
        if method == "gaussian" and not self._sigma:
            raise ValueError("Sampled derivatives require positive sigma")

    def workspace(self, shape):
        dims = _integers(shape)
        if len(dims) != 3 or min(dims) < 1:
            raise ValueError("Expected positive ZYX dimensions")
        d, h, w = dims
        planes = (5, 2, 7)[self._method] + (3 if self._kind >= 2 else 0)
        count = planes * h * w
        if self._method == 2:
            count += 12 * (h + w)
        if max(count, d * h * w) > np.iinfo(np.intp).max // self.dtype.itemsize:
            raise ValueError("Analysis size overflow")
        return count

    def _apply(self, src, out, vectors, work):
        if not _volume(src, self.dtype):
            raise ValueError("Expected a matching dense ZYX source")
        parts = _components(out, (6 if self._kind == 1 else 3,), src.shape, self.dtype)
        if self._kind >= 2:
            parts.extend(
                _components(vectors, (3, 3) if self._kind == 3 else (3,), src.shape, self.dtype)
            )
        scratch = _workspace(src, work, self.workspace(src.shape))
        table = (c.c_void_p * len(parts))(*(v.ctypes.data for v in parts))
        fn = getattr(self._lib, "cp_v1_analysis_volume_" + _TYPES[self.dtype])
        _check(
            fn(
                *src.shape,
                src.ctypes.data,
                src.size,
                self._kind,
                self._method,
                self._sigma,
                self._rho,
                table,
                len(parts),
                src.size,
                *_span(scratch),
            )
        )

    def apply_into(self, src, values, vectors, work=None):
        self._apply(src, values, vectors, work)
        return values, vectors


def gradient_into(lib, src, sigma, out, *, method, mode="nearest", work=None):
    if mode != "nearest" or type(src) is not np.ndarray:
        raise ValueError("Expected nearest boundaries and a ZYX array")
    _Analysis(lib, src.dtype, 0, method, sigma)._apply(src, out, None, work)
    return out


def hessian_into(lib, src, sigma, out, *, mode="nearest", work=None):
    if mode != "nearest" or type(src) is not np.ndarray:
        raise ValueError("Expected nearest boundaries and a ZYX array")
    _Analysis(lib, src.dtype, 1, "centered", sigma)._apply(src, out, None, work)
    return out


def tensor_plan(lib, dtype, sigma, rho, full=False, *, method="centered4"):
    if type(full) is not bool:
        raise ValueError("Expected a Boolean full flag")
    return _Analysis(lib, dtype, 3 if full else 2, method, sigma, rho)
