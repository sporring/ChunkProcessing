"""Reconstruct the external supplement using only standard-library archive data."""

import json
import math
from collections import defaultdict
from statistics import median

from evidence import keys, read, write
from external_fft import LIMIT, schedule


def fft_rows(path, tools, smoke=False):
    runs = read(path / "runs.csv")
    samples = read(path / "samples.csv")
    checks = read(path / "checks.csv")
    expected = list(schedule(tools, smoke))
    if (len(runs), len(samples), len(checks)) != (
        len(expected),
        4 * len(expected),
        len(expected),
    ):
        raise ValueError(f"Incomplete FFT coverage, expected {len(expected)} launches")
    inputs = {}
    spectra = {}
    processes = []
    for i, (n, backend, rep, position) in enumerate(expected):
        r, check = runs[i], checks[i]
        key = f"XYZ-{n}-{n}-real-{backend}-resident--{rep + 1}.1"
        if not (
            r["run_id"] == check["run_id"] == key
            and r["status"] == "ok"
            and r["threads"] == check["passed"] == "1"
            and int(r["order"]) == position + 1
            and int(r["peak_rss_bytes"]) > 0
            and int(check["checked_voxels"]) == n**3
            and len(check["output_digest"]) == 64
        ):
            raise ValueError(f"Bad FFT check or launch order {key}")
        if (
            backend in ("rust", "prepared")
            and spectra.setdefault(n, check["output_digest"]) != check["output_digest"]
        ):
            raise ValueError(f"Different Rust output spectra {key}")
        if backend == "itk":
            log = (path.parent / "logs" / (key + ".log")).read_text()
            if "FFTW_ESTIMATE work_units 1" not in log or "ITK " not in log:
                raise ValueError(f"Missing ITK FFT configuration {key}")
        errors = json.loads(check["notes"])
        digest = errors["input_sha256"]
        if (
            inputs.setdefault(n, digest) != digest
            or len(digest) != 64
            or len(errors["inverse_l2"]) != 4
            or not all(
                0 <= x < LIMIT for x in [errors["forward_l2"], *errors["inverse_l2"]]
            )
        ):
            raise ValueError(f"FFT input or error mismatch {key}")
        row = {
            "side": n,
            "backend": backend,
            "run_id": key,
            "peak_mib": int(r["peak_rss_bytes"]) / 2**20,
            "forward_l2": errors["forward_l2"],
            "inverse_l2": max(errors["inverse_l2"]),
        }
        ss = samples[4 * i : 4 * i + 4]
        for j, s in enumerate(ss):
            if (
                s["run_id"] != key
                or int(s["iteration"]) != j + 1
                or int(s["warmup"]) != int(j == 0)
                or not all(0 < float(s[k]) < 1e6 for k in ("call_ms", "inverse_ms"))
            ):
                raise ValueError(f"FFT sample mismatch {key}")
        for src, dst in (("call_ms", "forward_ms"), ("inverse_ms", "inverse_ms")):
            row["first_" + dst] = float(ss[0][src])
            row[dst] = median(float(s[src]) for s in ss[1:])
        processes.append(row)
    return processes


def fft_summary(processes):
    groups = defaultdict(list)
    for r in processes:
        groups[r["side"], r["backend"]].append(r)
    result = []
    for (n, b), group in groups.items():
        w = n if b == "matlab" else n // 2 + 1
        row = {
            "side": n,
            "backend": b,
            "launches": len(group),
            "spectrum_x": w,
            "spectrum_mib": n * n * w * 8 / 2**20,
        }
        for k in ("forward_ms", "inverse_ms", "peak_mib"):
            values = [r[k] for r in group]
            row[k], row[k + "_lo"], row[k + "_hi"] = (
                median(values),
                min(values),
                max(values),
            )
        for k in ("forward_l2", "inverse_l2"):
            row["max_" + k] = max(r[k] for r in group)
        result.append(row)
    return result


def formats(case, backend):
    if case.startswith("threshold"):
        return "uint16", "bool" if backend == "numpy-bool" else "uint8"
    if case.startswith("labels"):
        return (
            "logical" if backend == "matlab" else "uint8",
            {"rust": "uint32", "matlab": "float64"}.get(backend, "int32"),
        )
    if case == "dilate":
        return "uint8", "uint8"
    return "float32", "float32"


def summarize_external(out, tools, dest):
    summary = dest / "summary"
    fft = fft_rows(out / "fft", tools)
    write(summary / "fft-processes.csv", fft)
    write(summary / "fft-resident.csv", fft_summary(fft))
    checks = dest / "checks.json"
    counts = json.loads(checks.read_text())
    counts["new_resident_fft_processes"] = len(fft)
    counts["new_resident_fft_pairs"] = 4 * len(fft)
    counts["resident_fft_swapouts"] = sum(
        int(r["Swapouts"]) for r in read(out / "fft/runs.csv")
    )
    checks.write_text(json.dumps(counts, indent=2))
    peaks = read(out / "repeat/rss.csv")
    if [r["run"] for r in peaks] != [
        r["run"] for r in read(out / "repeat/launches.csv")
    ] or any(int(r["peak_rss_bytes"]) <= 0 for r in peaks):
        raise ValueError("Missing new binding process RSS")
    write(
        summary / "binding-peaks.csv",
        [
            {"run": r["run"], "peak_mib": int(r["peak_rss_bytes"]) / 2**20}
            for r in peaks
            if r["run"] in keys(tools)[1]
            and r["run"].startswith(("arrays", "planes", "itk", "mask-", "matlab"))
        ],
    )
    origins = {r["key"]: r["origin"] for r in read(dest / "provenance.csv")}
    groups = defaultdict(set)
    for r in read(dest / "raw/runs.csv"):
        groups[r["case"], r["x"], r["backend"]].add(origins[r["run_id"]])
    rows, costs = [], []
    for r in read(summary / "matrix.csv"):
        if r["study"] not in ("B", "pilot") or r["case"] == "erode":
            continue
        case, n, b = r["case"], r["x"], r["backend"]
        (origin,) = groups[case, n, b]
        src, dst = formats(case, b)
        metrics = {
            k: r[k]
            for k in (
                "launches",
                "call_ms",
                "call_ms_lo",
                "call_ms_hi",
                "rss_mib",
                "rss_mib_lo",
                "rss_mib_hi",
            )
        }
        if not all(math.isfinite(float(x)) and float(x) > 0 for x in metrics.values()):
            raise ValueError(f"Missing measurements {n} {case} {b}")
        rows.append(
            dict(
                side=n,
                case=case,
                backend=b,
                origin=origin,
                input_type=src,
                output_type=dst,
                **metrics,
            )
        )
        if case.startswith("median-"):
            sec = 8 * float(r["call_ms"]) / 1000
            costs.append(
                {
                    "case": case,
                    "backend": b,
                    "origin_256": origin,
                    "estimated_seconds_per_call": sec,
                    "estimated_minutes_21_calls": sec * 21 / 60,
                }
            )
    write(summary / "external.csv", rows)
    write(summary / "median-512-estimates.csv", costs)
    tables = []
    for table, source in (
        ("paired-costs", "B"),
        ("additional", "pilot"),
        ("public", "repeat"),
        ("resident FFT", "XYZ"),
    ):
        if source == "repeat":
            campaigns = {
                v
                for k, v in origins.items()
                if k.startswith(("mask-", "itk-", "planes-", "arrays-", "matlab-"))
            }
        elif source == "XYZ":
            campaigns = {"new"}
        else:
            campaigns = {
                r["origin"]
                for r in rows
                if (source == "pilot") == r["case"].startswith(("labels", "median"))
            }
        tables.append(
            {
                "table": table,
                "origins": " | ".join(sorted(campaigns)),
                "mixed": len(campaigns) > 1,
            }
        )
    write(summary / "comparison-origins.csv", tables)
