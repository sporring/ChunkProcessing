"""One checked NumPy call for the full resident volume."""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "bindings/python"))
import chunkprocessing as cp

op, depth, source, dest, height, width, side, kernel = sys.argv[1:]
if op != "convolve":
    raise RuntimeError("Expected native convolution")
d, h, w, k = map(int, (depth, height, width, side))
src = np.fromfile(source, dtype="<f4").reshape(d, h, w)
dst = np.empty_like(src)
weights = np.fromfile(kernel, dtype="<f4").reshape(k, k, k)
for _ in range(10):
    start = time.perf_counter_ns()
    cp.correlate_f32_into(src, weights, dst)
    print("ms", (time.perf_counter_ns() - start) / 1e6)
dst.tofile(dest)
