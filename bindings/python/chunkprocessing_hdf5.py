"""Synchronous HDF5 dataset regions backed by the optional Rust library."""

import ctypes as c
import operator
import os
from functools import lru_cache
from threading import RLock
from weakref import finalize

import numpy as np

__version__ = "0.2.0.dev1"

_TYPES = tuple(
    map(np.dtype, ("u1", "i1", "u2", "i2", "u4", "i4", "u8", "i8", "f4", "f8"))
)
_U, _N, _P = c.c_uint32, c.c_size_t, c.c_void_p


class _Dims(c.Structure):
    _fields_ = [
        ("first", c.c_uint64 * 5),
        ("second", c.c_uint64 * 5),
        ("rank", _U),
        ("dtype", _U),
    ]


@lru_cache(maxsize=1)
def _library():
    path = os.environ.get("CHUNKPROCESSING_HDF5_LIB")
    if path is None and __package__ == "chunkprocessing_hdf5":
        from ._asset import LIBRARY

        path = LIBRARY
    if not path:
        raise OSError("Set CHUNKPROCESSING_HDF5_LIB to the matching native library")
    lib = c.CDLL(path)
    desc = c.POINTER(_Dims)
    op = [c.c_char_p, c.c_char_p, _N, desc]
    lib.cp_hdf5_v1_open.argtypes = op
    lib.cp_hdf5_v1_open.restype = _P
    lib.cp_hdf5_v1_create.argtypes = op + [_U, _U, _U]
    lib.cp_hdf5_v1_create.restype = _P
    for func in (lib.cp_hdf5_v1_read, lib.cp_hdf5_v1_write):
        func.argtypes = [_P, desc, _P, _N]
        func.restype = c.c_int32
    lib.cp_hdf5_v1_finish.argtypes = [_P]
    lib.cp_hdf5_v1_finish.restype = c.c_int32
    lib.cp_hdf5_v1_close.argtypes = [_P]
    lib.cp_hdf5_v1_close.restype = None
    lib.cp_hdf5_v1_error.argtypes = []
    lib.cp_hdf5_v1_error.restype = c.c_char_p
    return lib


def _string(s):
    data = os.fsdecode(s).encode("utf-8")
    if not data or b"\0" in data:
        raise ValueError("invalid path")
    return data


def _limit(n):
    n = operator.index(n)
    if not 0 < n < 1 << (8 * c.sizeof(_N)):
        raise ValueError("invalid chunk limit")
    return n


def _dims(first, second, dtype, region):
    first = tuple(map(operator.index, first))
    rank = len(first)
    minimum = 0 if region else 1
    if not 1 <= rank <= 5 or any(not minimum <= d < 1 << 64 for d in first):
        raise ValueError("invalid shape or origin")
    d = _Dims()
    d.first[:rank] = first
    if second is not None:
        second = tuple(map(operator.index, second))
        if len(second) != rank or any(not 0 < x < 1 << 64 for x in second):
            raise ValueError("invalid chunks or count")
        d.second[:rank] = second
    d.rank = rank
    d.dtype = 1 + _TYPES.index(dtype)
    return d


class _Handle:
    def _bind(self, handle, d):
        if not handle:
            raise OSError(self._lib.cp_hdf5_v1_error().decode())
        self._lock = RLock()
        self._handle = handle
        self._release = finalize(self, self._lib.cp_hdf5_v1_close, handle)
        self.shape = tuple(d.first[: d.rank])
        self.chunks = tuple(d.second[: d.rank]) if d.second[0] else None
        self.dtype = _TYPES[d.dtype - 1]

    def _active(self):
        if not self._handle:
            raise ValueError("closed HDF5 dataset")
        return self._handle

    def close(self):
        """Close a reader or abort an unfinished writer."""
        with self._lock:
            self._release()
            self._handle = None

    def __enter__(self):
        self._active()
        return self

    def __exit__(self, *args):
        self.close()

    def _transfer(self, origin, a, read):
        if (
            type(a) is not np.ndarray
            or not a.flags.c_contiguous
            or not a.flags.aligned
            or a.dtype != self.dtype
            or (read and not a.flags.writeable)
        ):
            raise ValueError(
                "expected native, aligned C-order data and writable destination"
            )
        d = _dims(origin, a.shape, a.dtype, True)
        base = a
        while type(base.base) is np.ndarray:
            base = base.base
        if (
            not base.flags.owndata
            or not 0 <= a.ctypes.data - base.ctypes.data <= base.nbytes - a.nbytes
        ):
            raise ValueError("expected bounded NumPy-owned buffer")
        func = self._lib.cp_hdf5_v1_read if read else self._lib.cp_hdf5_v1_write
        with self._lock:
            if func(self._active(), c.byref(d), a.ctypes.data, a.nbytes):
                raise OSError(self._lib.cp_hdf5_v1_error().decode())


class Hdf5Reader(_Handle):
    """Read logical regions of a named HDF5 dataset in file axis order.

    Parameters
    ----------
    path : path-like
        Local filesystem path.
    dataset : str
        Name of the dataset inside the file, for example /entry/data.
    max_chunk_bytes : int
        Maximum permitted decoded chunk size in bytes.
    """

    def __init__(self, path, dataset, *, max_chunk_bytes=64 << 20):
        self._lib = _library()
        d = _Dims()
        self._bind(
            self._lib.cp_hdf5_v1_open(
                _string(path), _string(dataset), _limit(max_chunk_bytes), c.byref(d)
            ),
            d,
        )

    def read_into(self, origin, dst):
        """Read the selected HDF5 region into dst and return it. Its shape defines the selected extent.

        Parameters
        ----------
        origin : tuple of int
            Zero-based starting coordinates in file axis order.
        dst : ndarray
            Writable destination in dataset dtype for the region at origin. Its shape
            defines the selected extent.

        Returns
        -------
        ndarray
            The supplied destination.
        """
        self._transfer(origin, dst, True)
        return dst


class Hdf5Writer(_Handle):
    """Stage a new file. A successful context exit finishes the dataset.

    Parameters
    ----------
    path : path-like
        Local filesystem path.
    dataset : str
        Name of the dataset inside the file, for example /entry/data.
    shape : tuple of int
        Positive dataset extents in file axis order, last dimension fastest.
    dtype : dtype-like
        Source sample type.
    chunks : tuple of int
        Storage block extents in dataset order. Omit for contiguous storage.
    deflate : int
        Zero disables compression. Levels 1 through 9 require chunked storage.
    shuffle : bool
        Reorder bytes of each chunk before compression.
    sync : bool
        Request file synchronization on successful finish.
    max_chunk_bytes : int
        Maximum permitted decoded chunk size in bytes.
    """

    def __init__(
        self,
        path,
        dataset,
        shape,
        dtype,
        *,
        chunks=None,
        deflate=0,
        shuffle=False,
        sync=False,
        max_chunk_bytes=64 << 20,
    ):
        self._lib = _library()
        d = _dims(shape, chunks, np.dtype(dtype), False)
        level = operator.index(deflate)
        if not 0 <= level <= 9 or type(shuffle) is not bool or type(sync) is not bool:
            raise ValueError("expected Deflate level 0–9 and Boolean flags")
        self._bind(
            self._lib.cp_hdf5_v1_create(
                _string(path),
                _string(dataset),
                _limit(max_chunk_bytes),
                c.byref(d),
                level,
                shuffle,
                sync,
            ),
            d,
        )

    def write(self, origin, src):
        """Write one complete region from a native, packed array.

        Parameters
        ----------
        origin : tuple of int
            Zero-based starting coordinates in file axis order.
        src : ndarray
            Borrowed source in dataset dtype for the region at origin. Its shape defines
            the selected extent.
        """
        self._transfer(origin, src, False)

    def finish(self):
        """Finalize and publish, failing if the target already exists."""
        with self._lock:
            try:
                if self._lib.cp_hdf5_v1_finish(self._active()):
                    raise OSError(self._lib.cp_hdf5_v1_error().decode())
            finally:
                self.close()

    def __exit__(self, typ, *args):
        if typ is None and self._handle:
            self.finish()
        else:
            self.close()
