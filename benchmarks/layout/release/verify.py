"""Audit raw files without re-running programs, including exact expected coverage."""

import itertools
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

from analyze import read
from figure import draw
from record import HERE, OUT, REV, sha


def audit(raw):
    runs = read(raw / "runs.csv")
    samples = read(raw / "samples.csv")
    checks = read(raw / "checks.csv")
    ok = [r for r in runs if r["status"] == "ok"]
    ids = {r["run_id"] for r in ok}
    assert len(ids) == len(checks) == len(ok)
    assert ids == {r["run_id"] for r in samples} == {r["run_id"] for r in checks}
    assert all(r["build"] == REV and r["threads"] == "1" for r in ok)
    assert len({r["host"] for r in ok}) == 1
    assert len(runs) == len({r["run_id"] for r in runs})
    for r in ok:
        if r["backend"] == "itk":
            log = OUT / (r["run_id"] + ".log")
            if log.exists():
                assert "work_units 1" in log.read_text()
    actual = Counter(
        (r["study"], int(r["z"]), r["case"], r["backend"], r["route"], r["q"])
        for r in ok
    )
    expected = Counter()
    for n in (256, 512):
        reps = 5 if n == 256 else 3
        for op in ("dilate", "erode", "dilate3"):
            expected["C" if op == "dilate3" else "B", n, op, "rust", "ring", ""] = reps
            expected["C", n, op, "rust", "full", ""] = reps
        for op in ("dilate", "erode", "convolve", "threshold", "threshold-ramp"):
            thresh = op.startswith("threshold")
            for backend in ["itk", "matlab"] + (
                ["numpy-bool", "numpy-u8"] if thresh else ["scipy"]
            ):
                expected["B", n, op, backend, "resident", ""] = (
                    reps if thresh and backend != "matlab" else 3
                )
            if op == "convolve" or thresh:
                expected["B", n, op, "rust", "resident", ""] = reps
    for d in (32, 35, 512, 1024):
        for route, q in [("volume", ""), ("list", "")] + list(
            itertools.product(("packed", "borrowed"), ("1", "2", "4", "8", "16", "32"))
        ):
            expected["A", d, "box", "rust", route, q] = 5
    for mode in ("planes", "batch"):
        expected["FFT", 512, "roundtrip", "dotnet", mode, ""] = 3
    for route in ("volume", "list", "clipped"):
        expected["D3", 224, "median-5880", "rust", route, ""] = 3
    for case, backend in itertools.product(
        ("median-ramp", "median-uniform", "labels-ramp", "labels-uniform"),
        ("rust", "scipy", "itk", "matlab"),
    ):
        expected["pilot", 256, case, backend, "resident", ""] = 3
        if case.startswith("labels"):
            expected["pilot", 512, case, backend, "resident", ""] = 3
    missing = expected - actual
    print(
        len(ok),
        "accepted;",
        len(samples),
        "individual calls or sweeps;",
        len(runs) - len(ok),
        "failures",
    )
    print(Counter(r["study"] for r in ok))
    print(
        sum(missing.values()),
        "missing launch(es),",
        sum((actual - expected).values()),
        "extra",
    )
    assert not missing, missing
    assert not (actual - expected)
    assert len(read(raw / "lookup-counts.csv")) == 120
    assert len(read(raw / "traversal.csv")) == 5 * 5 * 24 * 13
    preliminary = raw / "preliminary"
    assert len(read(preliminary / "runs.csv")) == 84
    assert len(read(preliminary / "samples.csv")) == 336
    assert len(read(preliminary / "checks.csv")) == 84
    assert ids.isdisjoint({r["run_id"] for r in read(preliminary / "runs.csv")})
    for series in (".", "preliminary"):
        compare_tables(raw / series, HERE / "summary" / series)
    summary = HERE / "summary"
    assert (
        draw(summary / "throughput-rss.csv")
        == (summary / "throughput-rss.svg").read_text()
    )
    print("All checks passed. Summaries reproduced byte for byte.")


def compare_tables(raw, summary):
    with tempfile.TemporaryDirectory() as work:
        subprocess.run(
            [sys.executable, "-B", HERE / "analyze.py", raw, work], check=True
        )
        assert {f.name for f in Path(work).glob("*.csv")} == {
            f.name for f in summary.glob("*.csv")
        }
        for f in Path(work).glob("*.csv"):
            assert sha(f) == sha(summary / f.name), f.name


if __name__ == "__main__":
    audit(HERE / "raw")
