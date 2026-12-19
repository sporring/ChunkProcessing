"""One checked NumPy call per XY plane, using views of resident data."""
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "bindings/python"))
import _native

lib = _native.load(os.environ["CHUNKPROCESSING_LIB"])
op, depth, source, dest, height, width, side, kernel = sys.argv[1:]
if op != "convolve" or lib is None:
    raise RuntimeError("Expected native convolution")
d, h, w, k = map(int, (depth, height, width, side))
src = np.fromfile(source, dtype="<f4").reshape(d, h, w)
dst = np.empty_like(src)
weights = np.fromfile(kernel, dtype="<f4").reshape(k, k, k)
planes = list(enumerate(src))
for _ in range(10):
    start = time.perf_counter_ns()
    for z, out in enumerate(dst):
        window = planes[max(0, z-k//2):z+k//2+1]
        _native.convolve_plane_into(lib, d, z, window, weights, out)
    print("ms", (time.perf_counter_ns() - start) / 1e6)
dst.tofile(dest)
