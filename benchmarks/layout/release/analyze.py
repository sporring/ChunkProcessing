"""Reconstruct process, per-setting, plot and comparison tables from release CSVs."""

import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

PRIMARY = ("threshold", "threshold-ramp", "dilate", "erode", "convolve")
MIB = 2**20


def reductions(points):
    best = [min((v[i], k) for k, v in points.items() if k != "rust") for i in range(2)]
    (t, fast), (m, lean) = best
    return (
        fast,
        100 * (1 - points["rust"][0] / t),
        lean,
        100 * (1 - points["rust"][1] / m),
    )


def summarize(series):
    a = [median(calls) for calls in series]
    return median(a), min(a), max(a)


def frontier(points, budget):
    eligible = [(speed, -rss, name) for name, rss, speed in points if rss <= budget]
    return max(eligible)[2] if eligible else None


def read(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def write(base, name, rows):
    if not rows:
        return
    with (base / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow(
                {k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()}
            )


def analyze(raw, dest):
    dest.mkdir(exist_ok=True, parents=True)
    runs = read(raw / "runs.csv")
    checks = {r["run_id"]: r for r in read(raw / "checks.csv")}
    samples = defaultdict(list)
    for s in read(raw / "samples.csv"):
        samples[s["run_id"]].append(s)
    groups = defaultdict(list)
    # Verify the full reference hash against archived generator files, independently of timing.
    inputs = {}
    for path in raw.glob("inputs-*.sha256"):
        size = int(path.stem.split("-")[1])
        inputs[size] = {
            name: digest
            for digest, name in (s.split("  ") for s in path.read_text().splitlines())
        }
    processes = []
    digests = {}
    fields = ("study", "host", "build", "case", "backend", "route", "z", "y", "x", "q")
    metrics = (
        "call_ms",
        "sweep_ms",
        "pack_ms",
        "inverse_ms",
        "rss_mib",
        "mvox_s",
        "managed_bytes",
    )
    fixed = (
        "calls",
        "live_pixel_bytes",
        "capacity_bytes",
        "scratch_bytes",
        "copied_bytes",
        "table_bytes",
    )
    for r in runs:
        if r["status"] != "ok":
            continue
        key = r["run_id"]
        check = checks[key]
        ss = samples[key]
        n = int(r["x"]) * int(r["y"]) * int(r["z"])
        if check["passed"] != "1" or int(check["checked_voxels"]) != n:
            raise ValueError(f"not checked: {key}")
        if r["study"] in ("A", "B", "C", "D3", "FFT"):
            k = r["case"], n
            if digests.setdefault(k, check["output_digest"]) != check["output_digest"]:
                raise ValueError(f"digest mismatch: {key}")
        if r["study"] in ("B", "C"):
            name = "ramp/threshold" if r["case"] == "threshold-ramp" else r["case"]
            if inputs[int(r["x"])][name] != check["output_digest"]:
                raise ValueError(f"wrong reference: {key}")
        if r["study"] in ("A", "FFT") and any(
            s["checksum"] != check["output_digest"] for s in ss
        ):
            raise ValueError(f"wrong round checksum: {key}")
        if r["study"] == "pilot" and r["case"].startswith("median-"):
            kind = r["case"].split("-")[1]
            manifest = raw / f"pilot-{r['x']}-{kind}.sha256"
            files = dict(s.split("  ")[::-1] for s in manifest.read_text().splitlines())
            if check["output_digest"] != files["median"]:
                raise ValueError(f"full sort mismatch: {key}")
        warm = [s for s in ss if s["warmup"] == "0"]
        expected = {
            "A": (4, 3),
            "B": (10, 7),
            "C": (10, 7),
            "FFT": (4, 3),
            "pilot": (7, 6),
            "D3": (4, 3),
        }
        if (len(ss), len(warm)) != expected[r["study"]] or [
            int(s["iteration"]) for s in ss
        ] != list(range(1, len(ss) + 1)):
            raise ValueError(f"incomplete: {key}")
        row = {k: r[k] for k in ("run_id", *fields, "launch", "order")}
        row.update(
            first_call_ms=float(ss[0]["call_ms"]),
            first_sweep_ms=ss[0]["sweep_ms"],
            first_inverse_ms=ss[0]["inverse_ms"],
        )
        for field in metrics:
            if field == "rss_mib":
                row[field] = int(r["peak_rss_bytes"]) / MIB
            elif field == "mvox_s":
                row[field] = n / 1000 / (row["sweep_ms"] or row["call_ms"])
            else:
                row[field] = (
                    median(float(s[field]) for s in warm) if warm[0][field] else ""
                )
        for f in fixed:
            values = {s[f] for s in ss}
            if len(values) != 1:
                raise ValueError(f"{key} changes {f}")
            row[f] = values.pop()
        if r["study"] in ("B", "C") and r["backend"] == "rust":
            side = int(r["x"])
            if r["route"] == "ring":
                row["scratch_bytes"] = row["scratch_bytes"] or (
                    12 if r["case"] == "dilate3" else 3
                ) * side**2
            elif r["route"] == "full":
                row["scratch_bytes"] = 2 * side**3
            else:
                row["scratch_bytes"] = 0
        processes.append(row)
        groups[tuple(r[k] for k in fields)].append(row)
    write(dest, "processes", processes)
    settings = []
    for group, rows in sorted(groups.items()):
        r = dict(zip(fields, group))
        r["launches"] = len(rows)
        r["dtype"] = (
            "UInt16"
            if r["case"].startswith("threshold")
            else "UInt8"
            if r["case"].startswith(("dilate", "erode", "labels"))
            else "Float32"
        )
        if len({p["launch"] for p in rows}) != len(rows):
            raise ValueError(f"duplicate launch: {group}")
        for k in metrics:
            v = [p[k] for p in rows if p[k] != ""]
            for suffix, val in zip(
                ("", "_lo", "_hi"), summarize([[x] for x in v]) if v else ("", "", "")
            ):
                r[k + suffix] = val
        for f in fixed:
            v = {p[f] for p in rows}
            if len(v) != 1:
                raise ValueError(f"varying workspace: {group}")
            r[f] = v.pop()
        settings.append(r)
    write(dest, "matrix", settings)
    a = [r for r in settings if r["study"] == "A"]
    write(dest, "throughput-rss", a)
    budgets = []
    ratios = []
    for d in sorted({int(r["z"]) for r in a}):
        rows = {r["route"] + r["q"]: r for r in a if int(r["z"]) == d}
        if "volume" in rows and "list" in rows:
            volume, planes = rows["volume"], rows["list"]
            ratios.append(
                {
                    "depth": d,
                    "volume_over_list_sweep": volume["sweep_ms"] / planes["sweep_ms"],
                    "volume_over_list_call": volume["call_ms"] / planes["call_ms"],
                }
            )
        for scope in ("windows", "all"):
            points = [
                (k, v["rss_mib_hi"], v["mvox_s"])
                for k, v in rows.items()
                if scope == "all" or v["q"]
            ]
            for b in (
                8,
                12,
                16,
                24,
                32,
                48,
                64,
                80,
                96,
                128,
                256,
                512,
                1024,
                1536,
                2048,
                3072,
            ):
                k = frontier(points, b)
                if k:
                    v = rows[k]
                    budgets.append(
                        {
                            "depth": d,
                            "scope": scope,
                            "budget_mib": b,
                            "route": v["route"],
                            "q": v["q"],
                            "mvox_s": v["mvox_s"],
                            "max_rss_mib": v["rss_mib_hi"],
                        }
                    )
    write(dest, "budgets", budgets)
    write(dest, "volume-list", ratios)
    comparisons = []
    coverage = []
    storage = []
    for size in sorted({int(r["x"]) for r in settings if r["study"] == "B"}):
        base = [r for r in settings if int(r["x"]) == size and r["study"] in ("B", "C")]
        for case in PRIMARY:
            points = {
                r["backend"]: (r["call_ms"], r["rss_mib"])
                for r in base
                if r["study"] == "B" and r["case"] == case and r["launches"] >= 3
            }
            required = {"rust", "itk", "matlab"} | (
                {"numpy-bool", "numpy-u8"}
                if case.startswith("threshold")
                else {"scipy"}
            )
            if required - points.keys():
                coverage.append(
                    {
                        "side": size,
                        "case": case,
                        "missing": " ".join(sorted(required - points.keys())),
                    }
                )
                continue
            fast, t, lean, m = reductions(points)
            comparisons.append(
                {
                    "side": size,
                    "case": case,
                    "rust_ms": points["rust"][0],
                    "fastest": fast,
                    "best_ms": points[fast][0],
                    "time_reduction_pct": t,
                    "rust_mib": points["rust"][1],
                    "lowest_rss": lean,
                    "best_mib": points[lean][1],
                    "rss_reduction_pct": m,
                }
            )
        sub = [r for r in comparisons if r["side"] == size]
        if len(sub) == 5:
            comparisons.append(
                {
                    "side": size,
                    "case": "median",
                    "time_reduction_pct": median(r["time_reduction_pct"] for r in sub),
                    "rss_reduction_pct": median(r["rss_reduction_pct"] for r in sub),
                }
            )
        for case in ("dilate", "erode", "dilate3"):
            pair = {
                r["route"]: r
                for r in base
                if r["case"] == case and r["backend"] == "rust"
            }
            if pair.keys() >= {"ring", "full"}:
                ring, full = pair["ring"], pair["full"]
                storage.append(
                    {
                        "side": size,
                        "case": case,
                        "ring_ms": ring["call_ms"],
                        "full_ms": full["call_ms"],
                        "ring_mib": ring["rss_mib"],
                        "full_mib": full["rss_mib"],
                        "time_reduction_pct": 100
                        * (1 - ring["call_ms"] / full["call_ms"]),
                        "rss_reduction_pct": 100
                        * (1 - ring["rss_mib"] / full["rss_mib"]),
                    }
                )
    write(dest, "reductions", comparisons)
    write(dest, "morphology", storage)
    if coverage:
        print("Incomplete B coverage:", coverage)
    from diagnostics import diagnostics

    diagnostics(raw, dest)
    print(
        f"{len(processes)} accepted processes, {len(settings)} configurations, {len(runs) - len(processes)} failed"
    )


if __name__ == "__main__":
    base = Path(__file__).resolve().parent
    analyze(
        *(
            map(Path, sys.argv[1:])
            if len(sys.argv) > 1
            else (base / "raw", base / "summary")
        )
    )
