"""Generate matched inputs and time the two Python volume calls."""

from time import perf_counter_ns

import chunkprocessing as cp
import numpy as np
from scipy import ndimage

shape = (32, 128, 128)
z, y, x = np.indices(shape)
rng = np.random.default_rng(42)
for name, values in [
    ("ramp", (3 * x + 5 * y + 11 * z) % 256),
    ("uniform", rng.uniform(-1, 1, shape)),
]:
    a = values.astype(np.float32)
    # Replicating a face and extending by zero now give identical exterior votes.
    a[[0, -1]] = 0
    a[:, [0, -1]] = 0
    a[:, :, [0, -1]] = 0
    a.tofile(name + ".raw")
    a.flags.writeable = False
    expected = np.empty_like(a)
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(a, 2), (5, 5, 5))
    for i, layer in enumerate(windows):
        expected[i] = np.sort(layer.reshape(128, 128, 125), axis=-1)[..., 62]
    expected.tofile(name + ".ref")
    scratch = np.empty(125, np.float32)
    dst = np.empty_like(a)
    for rep in range(7):
        for method in ("Python", "SciPy")[:: (-1) ** rep]:
            dst.fill(np.nan)
            start = perf_counter_ns()
            if method == "Python":
                cp.median_into(a, 2, dst, mode="zero", scratch=scratch)
            else:
                ndimage.median_filter(a, size=5, mode="constant", cval=0, output=dst)
            ns = perf_counter_ns() - start
            np.testing.assert_array_equal(expected.view("u4"), dst.view("u4"))
            print(name, method, rep, ns, sep=",", flush=True)
