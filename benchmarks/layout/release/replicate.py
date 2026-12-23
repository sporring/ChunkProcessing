"""Retain each native Linux child and its full sample table in a new run directory."""

import csv
import os
import subprocess
from collections import defaultdict
from pathlib import Path
from statistics import median

from analyze import read, write


def measure(stem, program, *args):
    log = Path(stem + ".csv")
    with (
        log.open("x") as f,
        subprocess.Popen(["./" + program, *args], stdout=f) as child,
    ):
        _, rc, usage = os.wait4(child.pid, 0)
        child.returncode = os.waitstatus_to_exitcode(rc)
        if child.returncode:
            raise RuntimeError(f"{stem} exit {child.returncode}")
    with Path("rss.csv").open("a") as out:
        print(stem, program, usage.ru_maxrss * 1024, sep=",", file=out)
    return read(log)


def grouped(rows, fields, count, rounds):
    groups = defaultdict(list)
    for row in rows:
        key = tuple(row[f] for f in fields)
        assert int(row.get("allocs", 0)) == 0
        assert int(row["round"]) == len(groups[key])
        groups[key].append(int(row["ns"]))
    assert len(groups) == count and all(
        len(times) == rounds for times in groups.values()
    )
    return groups


def resident():
    for name, args, field, base, cases, rounds in (
        ("layout", (), "layout", "volume", 18 * 5, 11),
        ("slabs", ("slabs",), "count", "1", 8 * 6, 13),
        ("fixed", (), "count", "1", 6 * 6, 13),
    ):
        times = defaultdict(list)
        for rep in range(1, 4):
            rows = measure(
                f"{name}-{rep}",
                "controls-release" if name == "fixed" else "layout",
                *args,
            )
            for row in rows:
                row.setdefault("w", "128")
            for key, seq in grouped(rows, ("op", "w", field), cases, rounds).items():
                times[key].append(median(seq[1:]) / 1000)
        settings = []
        for (op, width, route), t in times.items():
            ref = times[op, width, base]
            assert len(t) == len(ref) == 3
            ratios = [a / b for a, b in zip(t, ref)]
            settings.append(
                {
                    "op": op,
                    "width": width,
                    "route": route,
                    "us": median(t),
                    "us_lo": min(t),
                    "us_hi": max(t),
                    "baseline": base,
                    "ratio": median(t) / median(ref),
                    "paired_lo": min(ratios),
                    "paired_hi": max(ratios),
                }
            )
        write(Path("."), name + "-summary", settings)


def paired(name, before, after, *args):
    # Match owners.py order, sample counts and output columns for compare.py.
    binaries = [("base", before), ("candidate", after)]
    with Path(name + ".csv").open("x") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            ["pair", "build", "op", "width", "layout", "first_ns", "median_ns"]
        )
        for pair in range(1, 5):
            for build, program in binaries:
                rows = measure(f"{name}-{pair}-{build}", program, *args)
                groups = grouped(
                    rows,
                    ("op", "width", "layout"),
                    108 if args else 44,
                    13 if args else 12,
                )
                for key, ns in groups.items():
                    writer.writerow([pair, build, *key, ns[0], median(ns[1:])])
            binaries.reverse()


if __name__ == "__main__":
    with Path("rss.csv").open("x") as rss:
        print("run_id,program,peak_rss_bytes", file=rss)
    resident()
    paired("owners", "owners-base", "owners-patched")
    paired("traversal", "controls-patched", "controls-release", "extra")
    paired("retention", "owners-patched", "owners-release")
