"""Opt-in SciPy oracle for dense and independently owned UInt16 Z slabs."""
import os
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import maximum_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bindings.python import _native as cp


def check():
    lib = cp.load(os.environ["CHUNKPROCESSING_LIB"])
    rng = np.random.default_rng(42)
    for i in range(150):
        d, h, w = map(int, rng.integers(1, (20, 32, 70)))
        src = rng.integers(65536, size=(d, h, w), dtype="u2")
        expected = maximum_filter(src, 3)
        out = np.empty_like(src)
        cp.maximum_u16_into(lib, src, out)
        np.testing.assert_array_equal(out, expected, strict=True)
        out.fill(0)
        slabs = []
        z = 0
        while z < d:
            part = src[z:z + int(rng.integers(1, 5))].copy()
            part.flags.writeable = False
            slabs.append((z, part))
            z += len(part)
        step = 1 + i % 5
        for start in range(0, d, step):
            group = [(z, a) for z, a in slabs
                     if z < start + step + 1 and z + len(a) > start - 1]
            cp.maximum_u16_slabs_into(lib, src.shape, group, start, out[start:start + step])
        np.testing.assert_array_equal(out, expected, strict=True)
        for z, part in slabs:
            np.testing.assert_array_equal(part, src[z:z + len(part)], strict=True)
    print("150 dense and slab maximum comparisons passed")


if __name__ == "__main__":
    check()
