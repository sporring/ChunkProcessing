"""One-worker release export timings. No I/O, scheduling or per-call image setup."""

import csv
import subprocess
import sys
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reference/stackprocessing"))
from planes import distance, geometry


def peak_run(n, batch, r, index):
    # Fresh process per route. Measure before the second call and validation.
    import resource

    scale = 1 if sys.platform == "darwin" else 1024
    masks = np.random.default_rng(42).integers(2, size=(batch + 2 * r, n, n), dtype="u1")
    case = distance(masks, r, batch, r)
    base = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale
    case[index]()
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale
    case[1 - index]()
    case[2]()
    print(base, peak)


def measure(writer, name, shape, case, extra=(0, 0), slab=None):
    old, new, verify, owners = case
    samples = [[], []]
    for index in (0, 1, 1, 0):
        fn = (old, new)[index]
        for _ in range(6):
            start = perf_counter_ns()
            fn()
            samples[index].append((perf_counter_ns() - start) / 1e6)
        if index or len(samples[1]):
            verify()
    for times, route, scratch in zip(samples, ("lowlevel", "rust"), extra, strict=True):
        rss = ["", ""]
        if slab and sys.platform in ("darwin", "linux"):
            rss = subprocess.check_output(
                [
                    sys.executable,
                    "-B",
                    __file__,
                    str(shape),
                    *map(str, slab),
                    str(int(route == "rust")),
                ],
                text=True,
            ).split()
        writer.writerow(
            [
                name,
                shape,
                route,
                scratch,
                *rss,
                times[0],
                times[6],
                median(times[1:6] + times[7:]),
                *times[1:6],
                *times[7:],
            ]
        )
    assert owners


def main():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "operation",
            "shape",
            "route",
            "field_bytes",
            "base_rss_bytes",
            "peak_rss_bytes",
            "first_ms",
            "warm2_ms",
            "median_ms",
            *[f"run{j}_ms" for j in range(10)],
        ]
    )
    rng = np.random.default_rng(42)
    for n in (128, 512, 1024):
        a, b = rng.integers(65536, size=(2, n, n), dtype="u2")
        for op, params in [
            ("resample2d", (0.8, 0.9)),
            ("resize_pair", (0.8, 0.9, 0.4)),
            ("euler2d", (n / 2, n / 2, 0.31, 1.0, 2.0, 1)),
        ]:
            measure(writer, op, n, geometry(op, a, b, (n, n), 1, params))
    for n, batch, r in [(64, 1, 2), (128, 4, 4), (256, 8, 4)]:
        masks = rng.integers(2, size=(batch + 2 * r, n, n), dtype="u1")
        field = masks.size * 8
        measure(
            writer,
            f"distance_B{batch}_r{r}",
            n,
            distance(masks, r, batch, r),
            (field, field),
            (batch, r),
        )


if __name__ == "__main__":
    if len(sys.argv) == 5:
        peak_run(*map(int, sys.argv[1:]))
    else:
        main()
