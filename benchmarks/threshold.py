"""Compare two release libraries and NumPy on the same buffers, in one process."""

import argparse
import csv
import random
import sys
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bindings.python import _native


def native(lib, src, dst, inclusive):
    func = lib.cp_v1_threshold
    args = (src.ctypes.data, src.size, 32767, inclusive, dst.ctypes.data, dst.size)

    def call():
        if func(*args):
            raise RuntimeError("Threshold failed")

    return call


def measure(shape, repeat, libraries, rng, writer):
    src = np.random.default_rng(20261219).integers(65536, size=shape, dtype=np.uint16)
    src.flat[:3] = [0, 32767, 65535]
    src.flags.writeable = False
    dst = np.empty(shape, dtype=np.bool_)
    raw = dst.view(np.uint8)
    for inclusive, op in enumerate((np.greater, np.greater_equal)):
        expected = op(src, 32767).view(np.uint8)
        calls = {
            name: native(lib, src, dst, inclusive) for name, lib in libraries.items()
        }
        calls["numpy"] = lambda op=op: op(src, 32767, out=dst)
        samples = {name: [] for name in calls}
        # Warm each route and check actual 0/1 bytes, including equality.
        for call in calls.values():
            raw.fill(99)
            call()
            np.testing.assert_array_equal(raw, expected)
        order = list(calls)
        for _ in range(10):
            rng.shuffle(order)
            for name in order:
                call = calls[name]
                start = perf_counter_ns()
                for _ in range(repeat):
                    call()
                samples[name].append((perf_counter_ns() - start) / (1000 * repeat))
        for name, times in samples.items():
            raw.fill(99)
            calls[name]()
            np.testing.assert_array_equal(raw, expected)
            writer.writerow(
                [
                    "x".join(map(str, shape)),
                    op.__name__,
                    name,
                    repeat,
                    median(times[3:]),
                    *times,
                ]
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    if args.baseline.samefile(args.candidate):
        parser.error("Provide two different library files")
    libraries = {name: _native._load(str(Path(path).resolve()))[0] for name, path in vars(args).items()}
    if None in libraries.values():
        parser.error("Both paths must point to working release libraries")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "shape",
            "comparison",
            "backend",
            "calls_per_batch",
            "median_us",
            "warm1_us",
            "warm2_us",
            "warm3_us",
            *[f"run{i}_us" for i in range(1, 8)],
        ]
    )
    rng = random.Random(20261219)
    for shape, repeat in [
        ((32, 64, 64), 256),
        ((64, 96, 128), 64),
        ((31, 65, 97), 128),
        ((128, 256, 256), 8),
        ((256, 512, 512), 2),
    ]:
        measure(shape, repeat, libraries, rng, writer)


if __name__ == "__main__":
    main()
