"""Direct Rust baselines for the binding and resident FFT tables."""

import json
import os
import subprocess
import sys
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from evidence import REP, L, read, sha, write
from external_summary import fft_rows, fft_summary
from fft_update import resident_line

IMAGES = ("ramp", "uniform")
OPERATIONS = {"median": ("median",), "masks": ("threshold", "labels")}
VOXELS = 32 * 128**2


def parse_calls(lines, group):
    calls = []
    for line in lines:
        op, image, i, ns = line.split()
        calls.append((op, image, int(i), int(ns)))
    expected = [
        (op, name, i) for name in IMAGES for op in OPERATIONS[group] for i in range(7)
    ]
    if [r[:3] for r in calls] != expected or any(ns <= 0 for *_, ns in calls):
        raise ValueError(f"Bad direct {group} measurements")
    return calls


def schedule(smoke):
    for rep in range(1 if smoke else 3):
        for order, group in enumerate(list(OPERATIONS)[:: (-1) ** rep]):
            yield rep, order, group


def collect():
    sys.path.insert(0, str(L / "release"))
    import record

    record.RAW = record.RAW.parent / "direct"
    record.verify_source()
    os.environ["CP_SELECTED"] = "rust"
    expected = REP / "fixtures.sha256"

    def verify(text, group):
        calls = parse_calls(text.splitlines(), group)
        samples = [
            {
                "warmup": int(i == 0),
                "call_ms": ns / 1e6,
                "calls": 1,
                "operation": op,
                "image": image,
                "ns": ns,
            }
            for op, image, i, ns in calls
        ]
        return samples, (
            "full sorting"
            if group == "median"
            else "strict masks and six-neighbour flood fill",
            "all outputs exact",
            VOXELS * len(calls),
            sha(expected),
            "fixture manifest digest",
        )

    with TemporaryDirectory(dir=record.OUT) as tmp:
        folder = Path(tmp)
        # Reuse the original independent generators without timing any other tools.
        generator = (L / "arrays.py").read_text().split("    scratch =")[0]
        generator = generator.replace("import chunkprocessing as cp", "").replace(
            "from scipy import ndimage", ""
        )
        subprocess.run([sys.executable, "-B", "-c", generator], check=True, cwd=folder)
        subprocess.run([sys.executable, "-B", L / "masks.py"], check=True, cwd=folder)
        for line in expected.read_text().splitlines():
            digest, name = line.split()
            if sha(folder / name) != digest:
                raise ValueError(f"Original binding fixture differs: {name}")
        for rep, order, group in schedule(bool(os.getenv("CP_SMOKE"))):
            record.launch(
                "direct",
                group,
                "rust",
                "volume",
                128,
                32,
                "",
                rep,
                order,
                [record.OUT / "cp-direct", group, folder],
                verify,
                group=group,
            )
            if (record.RAW / "failures.csv").exists():
                raise RuntimeError(f"See {record.RAW}/failures.csv")


def call_summary(out, smoke):
    path = out / "direct"
    launches = list(schedule(smoke))
    runs, checks, samples = (
        read(path / (name + ".csv")) for name in ("runs", "checks", "samples")
    )
    if len(runs) != len(launches) or len(checks) != len(launches):
        raise ValueError("Incomplete direct Rust launches")
    processes = []
    pos = 0
    for (rep, order, group), run, check in zip(launches, runs, checks):
        key = f"direct-128-32-{group}-rust-volume--{rep + 1}.1"
        calls = parse_calls(
            (out / "logs" / (key + ".log")).read_text().splitlines(), group
        )
        if not (
            run["run_id"] == check["run_id"] == key
            and run["status"] == "ok"
            and int(run["order"]) == order + 1
            and run["threads"] == check["passed"] == "1"
            and int(run["peak_rss_bytes"]) > 0
            and check["output_digest"] == sha(REP / "fixtures.sha256")
            and int(check["checked_voxels"]) == VOXELS * len(calls)
        ):
            raise ValueError(f"Failed direct launch {key}")
        for j, (op, image, i, ns) in enumerate(calls):
            s = samples[pos]
            pos += 1
            if (
                s["run_id"],
                s["operation"],
                s["image"],
                int(s["iteration"]),
                int(s["ns"]),
                int(s["warmup"]),
            ) != (key, op, image, j + 1, ns, int(i == 0)):
                raise ValueError(f"Bad direct call {key}")
            if i == 6:
                processes.append(
                    {
                        "operation": op,
                        "input": image,
                        "run_id": key,
                        "first_ns": calls[j - 6][3],
                        "ns": median(x[3] for x in calls[j - 5 : j + 1]),
                        "shared_peak_mib": int(run["peak_rss_bytes"]) / 2**20,
                    }
                )
    if pos != len(samples):
        raise ValueError("Unexpected direct samples")
    rows = []
    for op in ("median", "threshold", "labels"):
        for image in IMAGES:
            times = [
                r["ns"]
                for r in processes
                if (r["operation"], r["input"]) == (op, image)
            ]
            rows.append(
                {
                    "operation": op,
                    "input": image,
                    "launches": len(times),
                    "ns": median(times),
                    "ns_lo": min(times),
                    "ns_hi": max(times),
                }
            )
    return processes, rows


def assemble(out, root=None):
    root = root or out
    meta = json.loads((out / "run.json").read_text())
    smoke = meta["mode"] == "smoke"
    processes, calls = call_summary(out, smoke)
    pairs = fft_rows(out / "fft", set(meta["tools"]), smoke)
    resident = fft_summary(pairs)
    summary = root / "analysis/summary"
    summary.mkdir(parents=True, exist_ok=True)
    write(summary / "direct-processes.csv", processes)
    write(summary / "direct-volume.csv", calls)
    write(summary / "fft-processes.csv", pairs)
    write(summary / "fft-resident.csv", resident)
    write(
        summary / "direct-checks.csv",
        [
            {
                "series": series,
                "launches": len(read(out / series / "runs.csv")),
                "checked_calls": len(read(out / series / "samples.csv")),
                "warmups": sum(
                    int(r["warmup"]) for r in read(out / series / "samples.csv")
                ),
                "swapouts": sum(
                    int(r["Swapouts"]) for r in read(out / series / "runs.csv")
                ),
            }
            for series in ("fft", "direct")
        ],
    )
    if smoke:
        return
    results = root / "results"
    results.mkdir(exist_ok=True)
    paper = out / "paper/results"
    lines = (paper / "fft-resident.tex").read_text().splitlines()
    for r in resident:
        resident_line(lines, r)
    (results / "fft-resident.tex").write_text("\n".join(lines) + "\n")
    public = results / "public.tex"
    lines = (
        (public if public.exists() else paper / "public.tex").read_text().splitlines()
    )
    lines = [line for line in lines if not line.startswith("Rust volume & ")]
    (idx,) = [i for i, line in enumerate(lines) if line.startswith("Python volume & ")]
    values = [
        f"{r['ns'] / 1e3:.2f}"
        if r["operation"] == "threshold"
        else format(r["ns"] / 1e6, ".3f" if r["operation"] == "labels" else ".2f")
        for r in calls
    ]
    lines.insert(idx, " & ".join(["Rust volume", *values]) + r" \\")
    public.write_text("\n".join(lines) + "\n")
    (results / "DIRECT.md").write_text(
        f"Direct Rust measurements for {meta['build']} (development).\n\n"
        "Table 12 (fft-resident.tex) uses fresh plans and internal scratch per Rust call, "
        "including the preserving inverse copy. The prepared Rust control is CSV-only. "
        "See analysis/summary/fft-resident.csv for all newly measured rows. Other rows come from paper/results.\n\n"
        "Table 13 (public.tex) adds Rust volume, in ms, microseconds and ms. "
        "See analysis/summary/direct-volume.csv. Process peak RSS is shared by the cases within a launch. "
        "In direct-only mode every other row is retained from the manuscript. "
        "Compare across campaigns descriptively. Update the methods, rankings and captions before submission.\n"
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["--collect"]:
        collect()
    elif sys.argv[1:] == ["--assemble"]:
        assemble(L.parents[2])
    else:
        raise SystemExit("Use --collect or --assemble")
