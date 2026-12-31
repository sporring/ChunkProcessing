"""Single-worker, one output plane per call with all buffers preallocated."""
import csv
import ctypes as c
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reference.stackprocessing.u16 import Plane, libraries


def main():
    native, cp = libraries()
    rng = np.random.default_rng(20261219)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["yx", "kernel", "route", "median_ms", "first_ms", "warm1_ms", "warm2_ms",
                     *[f"run{i}_ms" for i in range(7)]])
    for h, w in [(64, 65), (256, 256)]:
        for k in (3, 5, 7, 11):
            planes = [rng.integers(65536, size=(h, w), dtype="u2") for _ in range(k)]
            weights = rng.uniform(-1, 1, (k, k, k)).astype("f4") / np.float32(k**1.5)
            a, b = np.zeros_like(planes[0]), np.zeros_like(planes[0])
            ptrs = (c.c_void_p * k)(*(p.ctypes.data for p in planes))
            outputs = (c.c_void_p * 1)(a.ctypes.data)
            table = (Plane * k)(*(Plane(ptr, h*w, i) for i, ptr in enumerate(ptrs)))
            kernel = np.flip(weights).copy()  # Match C++ sampling order.
            routes = [(native, (ptrs, outputs, weights.ctypes.data, w, h, k, k, k, k, k//2, 1)),
                      (cp, (k, h, w, k//2, table, k, k, k, k, kernel.ctypes.data,
                            weights.size, b.ctypes.data, b.size))]
            samples = [[], []]
            for i in range(10):
                for j in (i % 2, 1 - i % 2):
                    func, args = routes[j]
                    start = perf_counter_ns()
                    status = func(*args)
                    samples[j].append((perf_counter_ns() - start) / 1e6)
                    if status:
                        raise RuntimeError(status)
                np.testing.assert_array_equal(a, b, strict=True)
            for name, times in zip(("native", "rust"), samples):
                writer.writerow([f"{h}x{w}", k, name, median(times[3:]), *times])


if __name__ == "__main__":
    main()
