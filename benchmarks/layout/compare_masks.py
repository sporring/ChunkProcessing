"""Time volume threshold and dense six-neighbour labels. Run masks.py first."""

from time import perf_counter_ns

import chunkprocessing as cp
import numpy as np
from scipy import ndimage

shape = (32, 128, 128)
for name, level in [("ramp", 127.0), ("uniform", 0.125)]:
    src = np.fromfile(name + ".raw", "<f4").reshape(shape)
    mask = np.fromfile(name + ".mask", np.bool_).reshape(shape)
    expected = np.fromfile(name + ".labels", "<i4").reshape(shape)
    components = int(expected.max())
    out = np.empty_like(mask)
    labels = np.empty_like(expected)
    scratch = np.empty(cp.label_workspace_len(shape, 1), np.uint32)
    structure = ndimage.generate_binary_structure(3, 1)
    for rep in range(7):
        for method in ("Python", "NumPy")[:: (-1) ** rep]:
            out[:] = ~mask
            start = perf_counter_ns()
            if method == "Python":
                cp.threshold_into(src, level, out)
            else:
                np.greater(src, level, out=out)
            dt = perf_counter_ns() - start
            np.testing.assert_array_equal(out.view("u1"), mask.view("u1"))
            print("threshold", name, method, rep, dt, sep=",")
    for rep in range(7):
        for method in ("Python", "SciPy")[:: (-1) ** rep]:
            labels.fill(-1)
            start = perf_counter_ns()
            if method == "Python":
                count = cp.label_into(mask, 1, labels, scratch)
            else:
                count = ndimage.label(mask, structure=structure, output=labels)
            dt = perf_counter_ns() - start
            assert count == components
            np.testing.assert_array_equal(labels, expected)
            print("labels", name, method, rep, dt, sep=",")
