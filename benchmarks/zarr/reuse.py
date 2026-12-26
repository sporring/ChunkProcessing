"""Paired, fresh-process Zarr read trials on macOS and Linux."""

import csv
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = "ceaf0e281800fd9646f4274a9c939696c43a5f53"
BUILD = ROOT / "target/zarr-reuse"
LAUNCHES = 6


def build(work, target):
    crate = work / "zarr"
    (crate / "examples").mkdir(parents=True)
    (crate / "src").mkdir()
    shutil.copy(HERE / "reuse.rs", crate / "examples")
    for revision in ["before", "after"]:
        for name in [
            "Cargo.toml",
            "Cargo.lock",
            "src/lib.rs",
            "src/ffi.rs",
            "src/volume.rs",
        ]:
            path = crate / name
            if revision == "before":
                path.write_bytes(
                    subprocess.check_output(
                        ["git", "show", f"{BASE}:zarr/{name}"], cwd=ROOT
                    )
                )
            else:
                shutil.copyfile(ROOT / "zarr" / name, path)
        subprocess.run(
            [
                "cargo",
                "build",
                "--locked",
                "--release",
                "--example",
                "reuse",
                "--target-dir",
                target,
            ],
            cwd=crate,
            check=True,
        )
        shutil.copy(target / "release/examples/reuse", work / revision)


def run(binary, mode, store):
    with subprocess.Popen(
        [binary, "read", mode], cwd=store, stdout=subprocess.PIPE
    ) as p:
        line = p.stdout.read().decode().strip()
        _, status, usage = os.wait4(p.pid, 0)
        p.returncode = os.waitstatus_to_exitcode(status)
        if p.returncode:
            raise RuntimeError(f"{binary} failed with {p.returncode}")
    rss = usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    return [rss, *map(int, line.split(","))]


def experiment(work, output):
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(
        [
            "mode",
            "codec",
            "launch",
            "revision",
            "rss_B",
            "requests",
            "total_B",
            "peak_B",
            "warmup_ns",
            *[f"read_{i}_ns" for i in range(1, 10)],
        ]
    )
    for mode in ["packed32", "packed256", "tiled256", "smooth256", "blocks256"]:
        for codec in ["raw", "zstd", "blosc-lz4", "blosc-zstd"]:
            store = work / f"{mode}-{codec}"
            store.mkdir()
            subprocess.run(
                [work / "before", "setup", mode, codec], cwd=store, check=True
            )
            pairs = []
            for launch in range(LAUNCHES):
                times = {}
                order = ["before", "after"]
                for revision in order[::-1] if launch % 2 else order:
                    row = run(work / revision, mode, store)
                    writer.writerow([mode, codec, launch + 1, revision, *row])
                    times[revision] = median(row[5:])
                pairs.append(times["before"] / times["after"])
            print(mode, codec, round(median(pairs), 3), flush=True)
            output.flush()


if __name__ == "__main__":
    BUILD.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=BUILD) as tmp:
        work = Path(tmp)
        build(work, Path(os.getenv("CARGO_TARGET_DIR", BUILD / "target")).resolve())
        with (BUILD / "reads.csv").open("w", newline="") as output:
            experiment(work, output)
