"""Invoke the original single-worker comparisons with staged packages."""

import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

from run import ENV, RAW, B, measure

DATA = B / "bindings"
MANAGED = DATA / "managed"
ITK = B / "itk"
ENV.update(
    MANAGED=str(MANAGED),
    ITK_BIN=str(ITK),
    DRIVER=str(Path(__file__).resolve()),
    CP_REPEAT=str(RAW),
)
for k in ("DYLD_LIBRARY_PATH", "LD_LIBRARY_PATH"):
    ENV.pop(k, None)


def child(key, cmd):
    if "planes" in key:
        ENV["DYLD_LIBRARY_PATH"] = str(MANAGED)
    if "arrays" in key:
        ENV["PYTHONPATH"] = str(DATA / "python")
    measure(key, cmd, DATA)
    ENV.pop("DYLD_LIBRARY_PATH", None)
    ENV.pop("PYTHONPATH", None)


def median():
    calls = {
        "arrays": [sys.executable, "-B", "arrays.py"],
        "planes": [
            "dotnet",
            "fsi",
            f"--reference:{MANAGED}/ChunkProcessing.dll",
            "--exec",
            "planes.fsx",
        ],
        "itk": [ITK / "itk_median"],
    }
    names = list(calls)
    for i in range(3):
        for name in names[i:] + names[:i]:
            child(f"{name}-{i + 1}", calls[name])


def time_masks():
    subprocess.run(["sh", "run_masks.sh"], env=ENV, cwd=DATA, check=True)
    records = (DATA / "images.txt").read_text().splitlines()
    assert len(records) == 12
    (RAW / "images.txt").write_text("\n".join(records) + "\n")
    files = [
        f"{name}.{ext}"
        for name in ("ramp", "uniform")
        for ext in ("raw", "ref", "mask", "labels")
    ]
    (RAW / "fixtures.sha256").write_text(
        "".join(
            f"{hashlib.sha256((DATA / p).read_bytes()).hexdigest()}  {p}\n"
            for p in files
        )
    )


def matlab():
    for run in (1, 2, 3):
        name = f"matlab-{run}"
        cmd = [
            os.environ["MATLAB"],
            "-singleCompThread",
            "-batch",
            f"compare_matlab({run});disp(version);disp(ver('images').Version);disp(maxNumCompThreads)",
        ]
        measure(name + "-log", cmd, DATA)
        shutil.copyfile(DATA / (name + ".csv"), RAW / (name + ".csv"))


if __name__ == "__main__":
    if sys.argv[1] == "child":
        child(sys.argv[2], sys.argv[3:])
    elif sys.argv[1] == "matlab":
        matlab()
    else:
        median()
        time_masks()
