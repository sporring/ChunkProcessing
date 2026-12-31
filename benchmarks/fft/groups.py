"""Isolate M1 FFT staging width at fixed addresses. Run from repository root."""

import csv
import datetime as dt
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from statistics import median

from controls import power

HERE = Path(__file__).resolve().parent
ENGINE = HERE.parents[1] / "crates/chunkprocessing-fft/src"


def compile_control(build, out):
    # Call the same private kernels with exact four- or sixteen-line scratch.
    sources = (
        HERE / "groups.rs",
        HERE.parents[1] / "tests/support/fft_reference.rs",
        ENGINE / "neon.rs",
        ENGINE / "portable.rs",
        ENGINE / "radix4.rs",
        HERE.parents[1] / "tests/support/allocations.rs",
    )
    cmd = ["rustc", "--edition=2021", "-Copt-level=3", "--cfg", 'feature="apple-neon"']
    for d in sorted({p.parent for p in build.rglob("*.rlib")}):
        cmd.extend(["-L", f"dependency={d}"])
    for dep in ["rustfft", "chunkprocessing"]:
        (lib,) = build.rglob(f"lib{dep}-*.rlib")
        cmd.extend(["--extern", f"{dep}={lib}"])
    subprocess.run(
        [*cmd, str(HERE / "groups.rs"), "-o", str(out / "groups")], check=True
    )
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}


def summarize(out):
    series = {}
    fields = ("n", "width", "layout", "direction", "method")
    with (out / "raw.csv").open() as f:
        for r in csv.DictReader(f):
            key = tuple(r[k] for k in fields)
            series.setdefault(key, []).append(r)
    with (out / "summary.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                *fields,
                "median_ns",
                "min_ns",
                "max_ns",
                "min_page_offsets",
                "max_page_offsets",
                "scratch_bytes",
                "allocations",
                "max_relative_l2",
            ]
        )
        for key, rows in series.items():
            times = []
            for launch in range(3):
                visits = [r for r in rows if int(r["launch"]) == launch]
                if [int(r["visit"]) for r in visits] != list(range(8)):
                    raise ValueError(f"Incomplete visits for {key} in launch {launch}")
                times.append(median(int(r["ns"]) for r in visits[2:]))
            offsets = [int(r["page_offsets"]) for r in rows]
            (scratch,) = {r["scratch_bytes"] for r in rows}
            writer.writerow(
                [
                    *key,
                    median(times),
                    min(times),
                    max(times),
                    min(offsets),
                    max(offsets),
                    scratch,
                    sum(int(r["allocations"]) for r in rows),
                    max(float(r["relative_l2"]) for r in rows),
                ]
            )


def main(build, out):
    if (platform.system(), platform.machine()) != ("Darwin", "arm64"):
        raise SystemExit("Requires Apple Silicon")
    out.mkdir(parents=True)
    sources = compile_control(build, out)
    page = os.sysconf("SC_PAGE_SIZE")
    metadata = {
        "machine": platform.platform(),
        "start": dt.datetime.now(dt.UTC).isoformat(),
        "modified": bool(subprocess.check_output(["git", "status", "--porcelain"])),
        "page_bytes": page,
        "rustc": subprocess.check_output(["rustc", "-Vv"], text=True),
        "revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "sources": sources,
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    with (out / "raw.csv").open("w") as f:
        print(
            "launch,n,width,layout,page_offsets,visit,order,method,direction,scratch_bytes,ns,allocations,relative_l2",
            file=f,
            flush=True,
        )
        for launch in range(3):
            power(out)
            subprocess.run(
                [str(out / "groups"), str(page), str(launch)], check=True, stdout=f
            )
            power(out)
            print(f"Launch {launch + 1} passed", flush=True)
    summarize(out)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
