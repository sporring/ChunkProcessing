"""Warm cost of a Float32 XY gradient versus an explicit depth-one XYZ gradient."""
import statistics
import time

import numpy as np
import chunkprocessing as cp


def measure(n):
    i = np.arange(n*n)
    src = ((i*17 + i//n*31) % 997).astype(np.float32).reshape(n, n)
    volume = src[None]
    xy = tuple(np.empty_like(src) for _ in range(2))
    xyz = tuple(np.empty_like(volume) for _ in range(3))
    cases = (lambda: cp.gradient2_into(src, xy), lambda: cp.gradient3_into(volume, xyz))
    for f in cases:
        f()
    for a, b in zip(xy, xyz):
        np.testing.assert_array_equal(a, b[0])
    np.testing.assert_array_equal(xyz[2], 0)
    times = ([], [])
    for visit in range(34):
        for j in range(2):
            k = (visit+j) % 2
            f = cases[k]
            start = time.perf_counter_ns()
            f()
            dt = time.perf_counter_ns() - start
            if visit >= 3:
                times[k].append(dt)
    for rank, observations in enumerate(times, 2):
        print(f"Python,{n},{rank},{statistics.median(observations)/1e6:.6f},{src.nbytes*rank},NA")


if __name__ == "__main__":
    print("binding,width,rank,median_ms,output_bytes,managed_bytes")
    for width in (256, 512, 1024):
        measure(width)

