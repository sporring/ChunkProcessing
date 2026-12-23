"""Recompute the AC tables and compare the same configurations with the first series."""

import sys
import tempfile
from datetime import datetime, timedelta
from itertools import pairwise
from pathlib import Path

from plot import draw

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "release"
sys.path.insert(0, str(BASE))
from analyze import analyze, read, write
from record import sha


def indexed(rows, fields):
    found = {tuple(r[k] for k in fields): r for r in rows}
    if len(found) != len(rows):
        raise ValueError(f"duplicate key for {fields}")
    return found


def pairs(path, fields):
    old = indexed(read(BASE / path), fields)
    new = indexed(read(HERE / path), fields)
    if new.keys() != old.keys():
        raise ValueError(f"{path} coverage difference: {new.keys() ^ old.keys()}")
    for key in old:
        yield old[key], new[key]


def check():
    latest = None
    earliest = None
    for a, b in pairs("raw/runs.csv", ["run_id"]):
        for k in (
            "study",
            "host",
            "build",
            "backend",
            "case",
            "route",
            "z",
            "y",
            "x",
            "q",
            "threads",
            "launch",
            "status",
        ):
            if a[k] != b[k] or b["status"] != "ok":
                raise ValueError((b["run_id"], k))
        start = datetime.fromisoformat(b["start_utc"])
        end = start + timedelta(milliseconds=float(b["wall_ms"]))
        latest = max(latest or end, end)
        earliest = min(earliest or start, start)
    readings = read(HERE / "power.csv")
    stamps = [datetime.fromisoformat(r["utc"]) for r in readings]
    if stamps[0] > earliest or stamps[-1] < latest:
        raise ValueError("power log does not bracket all launches")
    if any(r["source"] != "AC Power" for r in readings):
        raise ValueError("check power source changes")
    print(
        len(stamps),
        "AC readings, longest gap",
        max(b - a for a, b in pairwise(stamps)),
    )
    different = 0
    for a, b in pairs("raw/checks.csv", ["run_id"]):
        if b["passed"] != "1" or any(
            a[k] != b[k] for k in ("checked_voxels", "reference", "comparison", "notes")
        ):
            raise ValueError(b)
        if a["output_digest"] != b["output_digest"]:
            if b["reference"] != "six-face flood fill":
                raise ValueError(b)
            different += 1
    print(different, "label hashes changed despite identical partitions")
    for a, b in pairs("raw/samples.csv", ["run_id", "iteration"]):
        for k in (
            "warmup",
            "calls",
            "live_pixel_bytes",
            "capacity_bytes",
            "scratch_bytes",
            "copied_bytes",
            "checksum",
            "table_bytes",
        ):
            if a[k] != b[k]:
                raise ValueError((b["run_id"], k))
    for f in [
        *(BASE / "raw").glob("*.sha256"),
        BASE / "raw/acquisition.csv",
        BASE / "raw/pivots.csv",
    ]:
        if sha(f) != sha(HERE / "raw" / f.name):
            raise ValueError(f.name)
    for a, b in pairs("raw/lookup-counts.csv", ["variant", "op", "width", "layout"]):
        for k in ("owner_lookups", "positions", "checksum"):
            if a[k] != b[k]:
                raise ValueError(b)
    for a, b in pairs(
        "raw/traversal.csv", ["variant", "op", "width", "layout", "launch", "round"]
    ):
        if a["position"] != b["position"] or int(b["ns"]) <= 0:
            raise ValueError(b)


def differences(a, b, fields, metric):
    old, new = float(a[metric]), float(b[metric])
    return {
        **{k: b[k] for k in fields},
        "metric": metric,
        **{
            prefix + suffix: row[metric + suffix]
            for prefix, row in (("earlier", a), ("ac", b))
            for suffix in ("", "_lo", "_hi")
        },
        "earlier_over_ac": old / new,
        "time_saved_pct": 100 * (1 - new / old),
    }


def compare(dest):
    analyze(HERE / "raw", dest)
    (dest / "throughput-rss.svg").write_text(
        draw(BASE / "summary/throughput-rss.csv", dest / "throughput-rss.csv")
    )
    fields = (
        "study",
        "case",
        "backend",
        "route",
        "z",
        "y",
        "x",
        "q",
        "launches",
        "dtype",
    )
    changes = []
    for a, b in pairs_at(dest, "matrix", fields):
        for metric in ("sweep_ms", "call_ms", "pack_ms", "inverse_ms"):
            if b[metric] and float(b[metric]) > 0:
                row = differences(a, b, fields, metric)
                row.update(earlier_peak_mib=a["rss_mib"], ac_peak_mib=b["rss_mib"])
                changes.append(row)
    write(dest, "comparison", changes)
    fields = ("variant", "op", "width", "layout")
    write(
        dest,
        "traversal-comparison",
        [
            differences(a, b, fields, "us")
            for a, b in pairs_at(dest, "traversal", fields)
        ],
    )


def pairs_at(dest, name, fields):
    old = indexed(read(BASE / "summary" / (name + ".csv")), fields)
    new = indexed(read(dest / (name + ".csv")), fields)
    if old.keys() != new.keys():
        raise ValueError(f"configuration difference in {name}")
    for key in old:
        yield old[key], new[key]


if __name__ == "__main__":
    check()
    summary = HERE / "summary"
    if "--check" in sys.argv:
        with tempfile.TemporaryDirectory() as work:
            compare(Path(work))

            def hashes(folder):
                return {
                    p.name: sha(p)
                    for p in folder.iterdir()
                    if p.suffix in {".csv", ".svg"}
                }

            if hashes(summary) != hashes(Path(work)):
                raise ValueError("summary mismatch")
            print("AC summaries reproduced byte for byte")
    else:
        compare(summary)
