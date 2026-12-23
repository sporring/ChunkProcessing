"""One child at a time with an AC check before, during and after each process."""

import csv
import hashlib
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
L = HERE.parent
B = L / "build/ac-repeat"
RAW = Path(os.environ.get("CP_REPEAT", B / "repeat")).resolve()
ENV = dict(os.environ)
for k in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS",
):
    ENV[k] = "1"
for k in ("PYTHONPATH", "CHUNKPROCESSING_LIB", "RUSTFLAGS"):
    ENV.pop(k, None)


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def append(file, **row):
    p = RAW / file
    with p.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
        if not f.tell():
            writer.writeheader()
        writer.writerow(row)


def sample(key):
    source = subprocess.check_output(["pmset", "-g", "batt"], text=True)
    state = re.search("drawing from '([^']+)'", source)[1]
    mode = re.search(
        r"AC Power:[^:]*?lowpowermode\s+(\d+)",
        subprocess.check_output(["pmset", "-g", "custom"], text=True),
    )[1]
    append(
        "power.csv",
        utc=stamp(),
        run=key,
        source=state,
        low_power=mode,
        charge=re.search(r"(\d+)%", source)[1],
    )
    if (state, mode) != ("AC Power", "0"):
        raise RuntimeError("AC power with Low Power Mode off required")


def measure(key, cmd, cwd=B):
    RAW.mkdir(exist_ok=True, parents=True)
    path = RAW / (key + ".csv")
    sample(key)
    start = stamp()
    print(start, key, flush=True)
    with (
        path.open("x") as f,
        subprocess.Popen(cmd, cwd=cwd, stdout=f, env=ENV) as child,
    ):
        while True:
            try:
                status = child.wait(timeout=30)
                break
            except subprocess.TimeoutExpired:
                sample(key)
    end = stamp()
    sample(key)
    append(
        "launches.csv",
        run=key,
        start_utc=start,
        end_utc=end,
        exit_code=status,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    if status:
        raise RuntimeError(key)


if __name__ == "__main__":
    if sys.argv[1] == "layout":
        for i in range(1, 6):
            for mode in ("layout", "slabs")[:: 1 if i % 2 else -1]:
                measure(
                    f"{mode}-{i}",
                    [B / "layout"] + ([] if mode == "layout" else ["slabs"]),
                )
    elif sys.argv[1] == "depth":
        measure("depth", [sys.executable, "-B", L / "rss.py"])
