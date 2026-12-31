"""Measure one whole-volume call and verify against stored full-array hashes."""

import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bindings/python"))
import chunkprocessing as cp


def measure(shape):
    src = np.random.default_rng(20261219).integers(65536, size=shape, dtype="u2")
    src.flags.writeable = False
    dst = np.empty_like(src)
    dst.fill(0)
    times = []
    for _ in range(10):
        start = perf_counter_ns()
        cp.maximum_into(src, dst)
        times.append((perf_counter_ns() - start) / 1e6)
    try:
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rss *= 1 if sys.platform == "darwin" else 1024
    except ImportError:
        rss = None
    return [
        "batch",
        1,
        rss,
        median(times[3:]),
        *times,
        hashlib.sha256(src).hexdigest(),
        hashlib.sha256(dst).hexdigest(),
    ]


def main():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "zyx",
            "order",
            "route",
            "calls",
            "peak_rss_bytes",
            "median_ms",
            "first_ms",
            "warm1_ms",
            "warm2_ms",
            *[f"run{i}_ms" for i in range(7)],
            "input_sha256",
            "output_sha256",
        ]
    )
    # Distinct correctness fixtures from results/m1-maximum-batch.csv at 2bb1331.
    with Path(__file__).with_name("maximum_hashes.csv").open() as f:
        baseline = {
            r["zyx"]: [r["input_sha256"], r["output_sha256"]] for r in csv.DictReader(f)
        }
    for shape, hashes in baseline.items():
        for i in range(2):
            result = subprocess.check_output(
                [sys.executable, "-B", __file__, *shape.split("x")], text=True
            )
            row = json.loads(result)
            if row[-2:] != hashes:
                raise RuntimeError(f"Different input or output for {shape}")
            writer.writerow([shape, i, *row])


if __name__ == "__main__":
    if len(sys.argv) == 1:
        main()
    else:
        print(json.dumps(measure(tuple(map(int, sys.argv[1:])))))
