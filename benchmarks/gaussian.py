"""Time reflected separable Gaussian passes on identical preallocated UInt16 buffers."""

import argparse
import csv
import sys
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bindings.python import _native


def measure(writer, libraries, shape, sigma):
    src = np.random.default_rng(20261219).integers(65536, size=shape, dtype=np.uint16)
    src.flat[:3] = [0, 32767, 65535]
    src.flags.writeable = False
    dst = np.empty_like(src)
    active = sum(s > 0 for s in sigma)
    work = np.empty((active - 1) * shape[1] * shape[2], dtype=src.dtype) if active > 1 else None
    expected = ndimage.gaussian_filter(src, sigma)
    calls = {"scipy": lambda: ndimage.gaussian_filter(src, sigma, output=dst)}
    for name, lib in libraries.items():
        calls[name] = lambda lib=lib: _native.gaussian_zyx_into(lib, src, sigma, dst, boundary="reflect", scratch=work)
    times = {key: [] for key in calls}

    def check():
        for call in calls.values():
            np.bitwise_not(expected, out=dst)
            if call() is not dst:
                raise RuntimeError("Unexpected destination")
            np.testing.assert_array_equal(expected, dst)

    check()
    names = list(calls)
    for i in range(14):
        shift = (i // 2) % len(names)
        order = names[shift:] + names[:shift]
        for name in order if i % 2 == 0 else reversed(order):
            call = calls[name]
            start = perf_counter_ns()
            call()
            times[name].append((perf_counter_ns() - start) / 1e6)
    check()
    for name, values in times.items():
        writer.writerow([*shape, *sigma, name, median(values[2:]), *values])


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
            "depth",
            "height",
            "width",
            "sigma_z",
            "sigma_y",
            "sigma_x",
            "backend",
            "median_ms",
            "warm1_ms",
            "warm2_ms",
            *[f"run{i}_ms" for i in range(1, 13)],
        ]
    )
    for s in (0.5, 1, 1.5, 2, 3):
        measure(writer, libraries, (64, 96, 128), (s, s, s))
    for axis in range(3):
        measure(writer, libraries, (64, 96, 128), tuple(int(i == axis) for i in range(3)))
    for width in (32, 64, 256, 512, 1024):
        measure(writer, libraries, (64, 12288 // width, width), (0, 0, 1))
    measure(writer, libraries, (31, 65, 97), (1, 1, 1))
    measure(writer, libraries, (128, 256, 256), (1, 1, 1))


if __name__ == "__main__":
    main()
