"""Synchronous borrowed blocks and dense arrays for existing local Zarr v3 arrays."""

import ctypes as c
import json
import operator
import os
from functools import lru_cache
from threading import Lock
from weakref import finalize

import numpy as np

__version__ = "0.2.0.dev1"


class _Info(c.Structure):
    _fields_ = [
        ("shape", c.c_uint64 * 5),
        ("chunks", c.c_uint64 * 5),
        ("fill", c.c_ubyte * 16),
        ("rank", c.c_uint32),
        ("item_bytes", c.c_uint32),
        ("direct", c.c_uint32),
        ("chunk_bytes", c.c_size_t),
        ("dtype", c.c_void_p),
        ("dtype_len", c.c_size_t),
        ("json", c.c_void_p),
        ("json_len", c.c_size_t),
    ]


@lru_cache(maxsize=1)
def _library():
    path = os.environ.get("CHUNKPROCESSING_ZARR_LIB")
    if path is None and __package__ == "chunkprocessing_zarr":
        from ._asset import LIBRARY

        path = LIBRARY
    if not path:
        raise OSError("Set CHUNKPROCESSING_ZARR_LIB to the matching native library")
    lib = c.CDLL(path)
    lib.cp_zarr_v1_open.argtypes = [
        c.c_char_p,
        c.c_uint32,
        c.c_size_t,
        c.POINTER(_Info),
    ]
    lib.cp_zarr_v1_open.restype = c.c_void_p
    lib.cp_zarr_v1_close.argtypes = [c.c_void_p]
    lib.cp_zarr_v1_close.restype = None
    lib.cp_zarr_v1_error.argtypes = []
    lib.cp_zarr_v1_error.restype = c.c_char_p
    for func in (lib.cp_zarr_v1_read, lib.cp_zarr_v1_write):
        func.argtypes = [
            c.c_void_p,
            c.POINTER(c.c_uint64),
            c.c_size_t,
            c.c_void_p,
            c.c_size_t,
        ]
        func.restype = c.c_int32
    volume = [c.c_void_p, c.c_void_p, c.c_size_t]
    lib.cp_zarr_v1_read_volume.argtypes = volume
    lib.cp_zarr_v1_write_volume.argtypes = [*volume, c.c_uint32]
    lib.cp_zarr_v1_read_volume.restype = lib.cp_zarr_v1_write_volume.restype = c.c_int32
    return lib


def _unsigned(value, bits):
    i = operator.index(value)
    if not 0 <= i < 1 << bits:
        raise ValueError("integer out of range")
    return i


class ZarrArray:
    """Open an array directory, e.g. scan.zarr/0, with stable metadata.

    Parameters
    ----------
    path : path-like
        Local filesystem path.
    access : str
        Use "read" for read-only access or "close" or "sync" for writing.
    max_chunk_bytes : int
        Maximum permitted decoded chunk size in bytes.

    Notes
    -----
    Use access="read" (default), "close" for ordinary writes or "sync"
    to synchronize each file before rename. Neither write mode commits a
    dataset. Shape and chunks follow metadata order. Fill is a native scalar.
    Use as a context manager, with one handle per worker.
    """

    def __init__(self, path, *, access="read", max_chunk_bytes=64 << 20):
        modes = {"read": 0, "close": 1, "sync": 2}
        if access not in modes:
            raise ValueError("invalid Zarr access")
        path = os.fsdecode(path).encode("utf-8")
        if not path or b"\0" in path:
            raise ValueError("invalid array path")
        limit = _unsigned(max_chunk_bytes, c.sizeof(c.c_size_t) * 8)
        self._lock = Lock()
        self._lib = _library()
        info = _Info()
        self._handle = self._lib.cp_zarr_v1_open(
            path, modes[access], limit, c.byref(info)
        )
        if not self._handle:
            raise OSError(self._lib.cp_zarr_v1_error().decode())
        self._release = finalize(self, self._lib.cp_zarr_v1_close, self._handle)
        self.shape = tuple(info.shape[: info.rank])
        self.chunks = tuple(info.chunks[: info.rank])
        self.dtype = np.dtype(c.string_at(info.dtype, info.dtype_len).decode())
        self.fill = np.frombuffer(bytes(info.fill), dtype=self.dtype, count=1)[0]
        self.direct = bool(info.direct)
        self.chunk_bytes = info.chunk_bytes
        self.metadata = json.loads(c.string_at(info.json, info.json_len))
        self._layout = (self.chunks, self.dtype)
        self._volume = (self.shape, self.dtype)

    def close(self):
        """Release native resources once any active call returns."""
        with self._lock:
            self._release()
            self._handle = None

    def __enter__(self):
        if not self._handle:
            raise ValueError("closed Zarr array")
        return self

    def __exit__(self, *args):
        self.close()

    @staticmethod
    def _check(block, layout, read):
        shape, dtype = layout
        if (
            type(block) is not np.ndarray
            or block.shape != shape
            or block.dtype != dtype
            or not block.flags.c_contiguous
            or not block.flags.aligned
            or (read and not block.flags.writeable)
        ):
            raise ValueError(
                "expected exact native C-order array and writable destination"
            )
        owner = block
        while type(owner.base) is np.ndarray:
            owner = owner.base
        offset = block.ctypes.data - owner.ctypes.data
        if not owner.flags.owndata or not 0 <= offset <= owner.nbytes - block.nbytes:
            raise ValueError("expected a bounded NumPy-owned buffer")

    def _call(self, func, *args):
        with self._lock:
            if not self._handle:
                raise ValueError("closed Zarr array")
            if func(self._handle, *args):
                raise OSError(self._lib.cp_zarr_v1_error().decode())

    def _transfer(self, indices, block, read):
        shape, _ = self._layout
        keys = tuple(_unsigned(i, 64) for i in indices)
        if len(keys) != len(shape):
            raise ValueError("wrong chunk index rank")
        key = (c.c_uint64 * len(keys))(*keys)
        self._check(block, self._layout, read)
        func = self._lib.cp_zarr_v1_read if read else self._lib.cp_zarr_v1_write
        self._call(func, key, len(keys), block.ctypes.data, block.nbytes)

    def read_chunk_into(self, indices, dst):
        """Read one complete Zarr chunk into dst, including edge padding, and return dst. Discard dst after I/O errors.

        Parameters
        ----------
        indices : tuple of int
            Zero-based storage chunk coordinates along each array axis.
        dst : ndarray
            Writable destination in dataset dtype for the complete padded storage chunk.

        Returns
        -------
        ndarray
            The supplied padded buffer.
        """
        self._transfer(indices, dst, True)
        return dst

    def write_chunk(self, indices, src):
        """Write one complete Zarr chunk from the supplied padded array, replacing any previous chunk at that position.

        Parameters
        ----------
        indices : tuple of int
            Zero-based storage chunk coordinates along each array axis.
        src : ndarray
            Borrowed source in dataset dtype for the complete padded storage chunk.
        """
        self._transfer(indices, src, False)

    def read_into(self, dst):
        """Read the full Zarr array into the supplied C-order destination and return it. Discard the destination on failure.

        Parameters
        ----------
        dst : ndarray
            Writable destination in dataset dtype for the entire logical array.

        Returns
        -------
        ndarray
            The supplied destination.
        """
        self._check(dst, self._volume, True)
        self._call(self._lib.cp_zarr_v1_read_volume, dst.ctypes.data, dst.nbytes)
        return dst

    def write(self, src, *, skip_fill=False):
        """Write a dense array. Optionally omit absent bitwise fill-only keys.

        Parameters
        ----------
        src : ndarray
            Borrowed source in dataset dtype for the entire logical array.
        skip_fill : bool
            Allow omission of missing keys whose complete payload matches the fill bits.

        Notes
        -----
        Complete keys already replaced remain visible if a later key fails.
        """
        if type(skip_fill) is not bool:
            raise ValueError("skip_fill must be a bool")
        self._check(src, self._volume, False)
        self._call(
            self._lib.cp_zarr_v1_write_volume, src.ctypes.data, src.nbytes, skip_fill
        )
