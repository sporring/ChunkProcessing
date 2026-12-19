"""Isolate Python dispatch cost on one release library, one process per route."""
import csv
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter_ns

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bindings.python import _native as cp


def planes(lib, src, dst):
    # Reproduce the sliding table in the original ctypes adapter (d34fbdd).
    d, h, w = src.shape
    area = h * w
    stride = area * src.itemsize
    start, target = src.ctypes.data, dst.ctypes.data
    table = (cp._Plane * 3)()
    for z in range(d):
        neighbors = range(max(0, z - 1), min(d, z + 2))
        for i, index in enumerate(neighbors):
            table[i] = cp._Plane(start + index * stride, area, index)
        cp._check(lib.cp_v1_maximum_u16(d, h, w, z, table, len(neighbors),
                                        target + z * stride, area))


def batch(lib, src, dst):
    if cp.maximum(lib, src, 3, output=dst) is not dst:
        raise RuntimeError("Missing batch implementation")


def measure(shape, name):
    lib = cp.load(os.environ["CHUNKPROCESSING_LIB"])
    src = np.random.default_rng(20261219).integers(65536, size=shape, dtype="u2")
    src.flags.writeable = False
    dst = np.empty_like(src)
    dst.fill(0)
    call = {"planes": planes, "batch": batch}[name]
    times = []
    for _ in range(10):
        start = perf_counter_ns()
        call(lib, src, dst)
        times.append((perf_counter_ns() - start) / 1e6)
    try:
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rss *= 1 if sys.platform == "darwin" else 1024
    except ImportError:
        rss = None
    return [name, len(src) if name == "planes" else 1, rss, median(times[3:]),
            *times, hashlib.sha256(src).hexdigest(), hashlib.sha256(dst).hexdigest()]


def main():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["zyx", "order", "route", "calls", "peak_rss_bytes", "median_ms",
                     "first_ms", "warm1_ms", "warm2_ms", *[f"run{i}_ms" for i in range(7)],
                     "input_sha256", "output_sha256"])
    for shape in [(512, 16, 16), (32, 64, 64), (64, 96, 128), (31, 65, 97),
                  (128, 256, 256), (256, 512, 512)]:
        digest = None
        for i, name in enumerate(["planes", "batch", "batch", "planes"]):
            result = subprocess.check_output(
                [sys.executable, "-B", __file__, name, *map(str, shape)], text=True)
            row = json.loads(result)
            if digest is not None and digest != row[-2:]:
                raise RuntimeError(f"Different input or output for {shape}")
            digest = row[-2:]
            writer.writerow(["x".join(map(str, shape)), i, *row])


if __name__ == "__main__":
    if len(sys.argv) == 1:
        main()
    else:
        print(json.dumps(measure(tuple(map(int, sys.argv[2:])), sys.argv[1])))
