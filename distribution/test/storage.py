"""One independently installed Python format, with NumPy as its only dependency."""

import importlib
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

site, fmt = sys.argv[1:]
sys.path.insert(0, site)
mod = importlib.import_module("chunkprocessing_" + fmt)
assert Path(mod.__file__).is_relative_to(site)
assert "chunkprocessing" not in sys.modules
if os.getenv(f"CHUNKPROCESSING_{fmt.upper()}_LIB"):
    try:
        mod._library()
    except OSError:
        sys.exit(0)
    raise AssertionError("Invalid override silently ignored")
assert Path(mod._library()._name).parent == Path(mod.__file__).parent

src = np.array([[1, 2, 3], [5, 8, 13]], dtype=np.uint8)
guard = np.full(8, 123, dtype=np.uint8)
dst = guard[1:-1].reshape(src.shape)
with tempfile.TemporaryDirectory() as temp:
    root = Path(temp)
    if fmt == "tiff":
        path = root / "probe.tif"
        mod.write_tiff(path, src)
        mod.read_tiff(path, dst)
    elif fmt == "zarr":
        (root / "zarr.json").write_text(
            """{"zarr_format":3,"node_type":"array","shape":[2,3],"data_type":"uint8",
            "chunk_grid":{"name":"regular","configuration":{"chunk_shape":[2,3]}},
            "chunk_key_encoding":{"name":"default"},"fill_value":0,
            "codecs":[{"name":"bytes","configuration":{"endian":"little"}}]}""",
            encoding="utf-8",
        )
        with mod.ZarrArray(root, access="close") as array:
            array.write(src)
            array.read_into(dst)
    elif fmt == "hdf5":
        path = root / "probe.h5"
        with mod.Hdf5Writer(
            path, "image", src.shape, src.dtype, chunks=src.shape
        ) as writer:
            writer.write((0, 0), src)
        with mod.Hdf5Reader(path, "image") as reader:
            reader.read_into((0, 0), dst)
np.testing.assert_array_equal(guard, [123, 1, 2, 3, 5, 8, 13, 123])
np.testing.assert_array_equal(dst, src)
print("Standalone wheel passed", fmt)
