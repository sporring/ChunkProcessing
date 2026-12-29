"""One paired matching and sparse-filter trial. See PERF45.md at 2bb1331."""

import csv
import os
import subprocess
import sys
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import chunkprocessing as cp
import numpy as np


def matching(binary, shape):
    with subprocess.Popen([binary, *map(str, shape)], stdout=subprocess.PIPE) as p:
        row = list(map(int, p.stdout.read().strip().split(b",")))
        _, status, usage = os.wait4(p.pid, 0)
        p.returncode = os.waitstatus_to_exitcode(status)
        if p.returncode:
            raise RuntimeError(f"{binary} failed")
    return [usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024), *row]


def filters(libs, case, launch):
    op, pattern, shape, mode, src_type, out_type = case
    z, y, x = np.indices((5, 5, 5)) - 2
    mask = {
        "ball": z * z + y * y + x * x <= 4,
        "cross": abs(z) + abs(y) + abs(x) <= 1,
        "line": (z == 0) & (y == 0) & (x != 0),
    }[pattern]
    src = np.random.default_rng(42).integers(0, 2**32, shape, dtype="u4")
    if src_type == "f4":
        src = src.astype("f4")
        src.ravel()[::97] = np.nan
        src.ravel()[1::53] = -0.0
    else:
        src = src.astype(src_type)
    src.flags.writeable = False
    args = dict(dtype=src.dtype, footprint=mask, boundary="periodic" if mode == "wrap" else mode)
    plans = [
        lib.median_plan(**args) if op == "median" else lib.grey_plan(op, **args)
        for lib in libs
    ]
    out = np.empty(shape, out_type)
    work = np.empty(plans[0].workspace(shape), plans[0].workspace_dtype)
    times = [[], []]
    expected = None
    for i in range(7):
        for j in [(i + launch) % 2, (i + launch + 1) % 2]:
            out.fill(99 + j)
            start = perf_counter_ns()
            actual = plans[j].apply_into(src, out, work)
            times[j].append(perf_counter_ns() - start)
            assert actual is out
            if expected is None:
                expected = out.copy()
            assert np.array_equal(out.view("u1"), expected.view("u1"))
    return times


def run(folder, launch, suffix):
    header = ["launch", "case", "version", "time_ns", "warmup_ns"]
    with (folder / "matching.csv").open("a", newline="") as file:
        w = csv.writer(file, lineterminator="\n")
        if launch == 1:
            w.writerow(
                header + list(range(1, 6)) + ["rss_B", "score_bits", "calls", "bytes"]
            )
        for shape in [
            (32, 41, 4096),
            (256, 319, 4096),
            (256, 319, 4),
            (1024, 1281, 4096),
        ]:
            pair = {}
            for name in ["before", "after"] if launch % 2 else ["after", "before"]:
                pair[name] = matching(folder / name, shape)
            assert pair["before"][1] == pair["after"][1]
            for name, row in pair.items():
                w.writerow(
                    [
                        launch,
                        "x".join(map(str, shape)),
                        name,
                        median(row[5:]),
                        *row[4:],
                        *row[:4],
                    ]
                )
    libs = [cp.open_backend(folder / (name + suffix)) for name in ("before", "after")]
    with (folder / "sparse.csv").open("a", newline="") as file:
        w = csv.writer(file, lineterminator="\n")
        if launch == 1:
            w.writerow(header + list(range(1, 7)))
        for op, pattern, mode, t, u in [
            ("median", "cross", "reflect", "u2", "u2"),
            ("median", "ball", "mirror", "u2", "f4"),
            ("median", "line", "nearest", "f4", "f4"),
            ("maximum", "cross", "wrap", "u4", "f4"),
            ("minimum", "ball", "constant", "i2", "f8"),
            ("maximum", "cross", "reflect", "u2", "u2"),
            ("opening", "cross", "nearest", "u2", "u2"),
        ]:
            for shape in [(4, 64, 7), (4, 64, 129), (8, 64, 512)]:
                case = (op, pattern, shape, mode, t, u)
                times = filters(libs, case, launch)
                key = f"{op}-{pattern}-{t}-{u}-{shape[2]}"
                for name, row in zip(("before", "after"), times):
                    w.writerow([launch, key, name, median(row[1:]), *row])


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve(), int(sys.argv[2]), sys.argv[3])
