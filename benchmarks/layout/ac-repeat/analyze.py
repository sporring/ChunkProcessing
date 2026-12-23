"""Reconstruct summaries from unrounded observations using only the standard library."""

import csv
import hashlib
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
OUT = HERE / "summary"
CHECKS = []


def read(key, header=None):
    with (RAW / (key + ".csv")).open() as f:
        return list(csv.DictReader(f, fieldnames=header))


def save(name, rows):
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / (name + ".csv")).open("w") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def series(key, dims, trial, rounds, skip, expected, header=None):
    rows = read(key, header)
    result = defaultdict(list)
    for row in rows:
        k = tuple(row[f] for f in dims)
        assert int(row[trial]) == len(result[k]) and int(row["ns"]) > 0, (key, row)
        assert int(row.get("allocs", row.get("allocations", 0))) == 0
        result[k].append(int(row["ns"]))
    assert len(result) == expected and all(
        len(ts) == rounds for ts in result.values()
    ), key
    return {k: median(ts[skip:]) for k, ts in result.items()}


def stats(out, name, values):
    a = list(values)
    assert a
    out[name] = median(a)
    out[name + "_min"] = min(a)
    out[name + "_max"] = max(a)


def summarize(rows, fields, metrics):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[f] for f in fields)].append(r)
    result = []
    for k, g in groups.items():
        row = dict(zip(fields, k))
        row["launches"] = len(g)
        for field in metrics:
            stats(row, field, (r[field] for r in g))
        result.append(row)
    return result


def verified(key, outputs, pixels, oracle, allocs=""):
    CHECKS.append(
        {
            "run": key,
            "checked_destinations": outputs,
            "checked_voxels": pixels,
            "oracle": oracle,
            "timed_rust_allocations": allocs,
        }
    )


def layouts():
    routes = ("volume", "singleton", "list", "clipped", "packed")
    fields = ["op", "depth", "width"]
    ratios = ["list_over_volume", "clipped_over_volume", "packed_over_clipped"]
    metrics = [r + "_ms" for r in routes] + ratios
    rows = []
    slabs = []
    for i in range(1, 6):
        key = f"layout-{i}"
        t = series(key, ["op", "d", "w", "layout"], "round", 11, 1, 90)
        pixels = 0
        for depth, w in [(16, 64), (32, 128), (16, 256), (32, 512)]:
            for op in ("threshold", "max3", "conv3", "med16", "med32")[
                : 3 if w == 512 else 5
            ]:
                times = [t[op, str(depth), str(w), r] for r in routes]
                v, _, lst, c, p = times
                row = {"op": op, "depth": depth, "width": w, "launch": i}
                row.update(
                    zip(metrics, [x / 1e6 for x in times] + [lst / v, c / v, p / c])
                )
                row["allocations"] = 0
                rows.append(row)
                pixels += depth * w * w * 55
        verified(key, 990, pixels, "all bits against scalar reference or full sort", 0)
        key = f"slabs-{i}"
        t = series(key, ["op", "w", "count"], "round", 13, 1, 48)
        pixels = 0
        for w in (128, 512):
            for op in ("threshold", "max3", "conv3", "med16", "med32")[
                : 3 if w == 512 else 5
            ]:
                for n in (1, 2, 4, 8, 16, 32):
                    ns = t[op, str(w), str(n)]
                    slabs.append(
                        {
                            "op": op,
                            "depth": 32,
                            "width": w,
                            "count": n,
                            "launch": i,
                            "ms": ns / 1e6,
                            "over_one": ns / t[op, str(w), "1"],
                            "allocations": 0,
                        }
                    )
                    pixels += 32 * w * w * 13
        verified(key, 624, pixels, "all bits and allocation assertion", 0)
    save("layout-launches", rows)
    save(
        "launch-outliers",
        [
            {**r, "list_abs_pct": 100 * abs(r["list_over_volume"] - 1)}
            for r in rows
            if 100 * abs(r["list_over_volume"] - 1) >= 2
        ],
    )
    save("slabs-launches", slabs)
    save(
        "slabs", summarize(slabs, fields + ["count"], ["ms", "over_one", "allocations"])
    )
    cases = summarize(rows, fields, metrics + ["allocations"])
    for row in cases:
        row["list_abs_pct"] = 100 * abs(row["list_over_volume"] - 1)
        row["ratio_of_medians_abs_pct"] = 100 * abs(
            row["list_ms"] / row["volume_ms"] - 1
        )
    save("layout", cases)
    save("outliers", [r for r in cases if r["list_abs_pct"] >= 2])
    totals = []
    for name in ("list_abs_pct", "ratio_of_medians_abs_pct"):
        values = [r[name] for r in cases]
        totals.append(
            {
                "metric": name,
                "cases": len(cases),
                "median_pct": median(values),
                "below_2pct": sum(v < 2 for v in values),
                "below_6pct": sum(v < 6 for v in values),
                "max_pct": max(values),
            }
        )
    save("deviations", totals)
    print(totals)


def planes():
    rows = []
    for i in range(1, 6):
        for w in (128, 1024):
            key = f"median-{w}-{i}"
            n = 16 if w == 128 else 4
            t = series(key, ["image", "method"], "trial", 7, 2, n)
            for record in read(key):
                assert (
                    record["radius"] == "2"
                    and record["stage"] == "plane"
                    and int(record["width"]) == w
                )
                assert int(record["scratch_bytes"]) == (
                    1000 if record["method"] == "Rolling" else 500
                )
            for (image, method), ns in t.items():
                rows.append(
                    {
                        "width": w,
                        "image": image,
                        "method": method,
                        "launch": i,
                        "ns_per_pixel": ns / (w * w),
                        "ms_per_plane": ns / 1e6,
                        "baseline_over_method": t[image, "Baseline"] / ns,
                        "scratch_bytes": 1000 if method == "Rolling" else 500,
                        "local_ring_bytes": 500 if method == "Library" else 0,
                        "allocations": 0,
                    }
                )
            verified(
                key,
                n * 7,
                w * w * n * 7,
                "full sort of 125 votes using total_cmp, bitwise",
                0,
            )
    save("median-launches", rows)
    save(
        "median",
        summarize(
            rows,
            [
                "width",
                "image",
                "method",
                "scratch_bytes",
                "local_ring_bytes",
                "allocations",
            ],
            ["ns_per_pixel", "ms_per_plane", "baseline_over_method"],
        ),
    )


def depth():
    rows = read("depth")
    assert len(rows) == 30
    for d in (16, 128, 1024):
        for route in ("stream", "volume"):
            g = [r for r in rows if r["depth"] == str(d) and r["route"] == route]
            assert sorted(int(r["repeat"]) for r in g) == list(range(5))
            for r in g:
                assert (
                    int(r["active_bytes"])
                    == (4 if route == "stream" else 2 * d) * 256**2 * 4
                )
                r["peak_mib"] = int(r["peak_bytes"]) / 2**20
    save("depth", summarize(rows, ["depth", "route", "active_bytes"], ["peak_mib"]))
    verified(
        "depth",
        30,
        10 * (16 + 128 + 1024) * 256**2,
        "analytical clipped sum for each voxel",
    )


def bindings():
    data = []
    images = (RAW / "images.txt").read_text().splitlines()
    assert len(images) == 12
    hashes = {
        line.split()[1]: line.split()[0]
        for line in (RAW / "packages.sha256").read_text().splitlines()
    }
    for driver in ("arrays.py", "compare_masks.py", "planes.fsx", "compare_masks.fsx"):
        entries = [r.split() for r in images if r.split()[0] == driver]
        path = (
            "managed" if driver.endswith(".fsx") else "python/chunkprocessing"
        ) + "/libchunkprocessing_ffi.dylib"
        assert entries == [[driver, path, hashes[path]]] * 3
    for i in range(1, 4):
        for name in (
            "arrays",
            "planes",
            "itk",
            "mask-arrays",
            "mask-planes",
            "mask-itk",
            "matlab",
        ):
            key = f"{name}-{i}"
            mask = name.startswith("mask")
            header = (["operation"] if mask or name == "matlab" else []) + [
                "input",
                "method",
                "trial",
                "ns",
            ]
            n = {
                "arrays": 4,
                "planes": 4,
                "itk": 2,
                "mask-arrays": 8,
                "mask-planes": 6,
                "mask-itk": 4,
                "matlab": 6,
            }[name]
            timings = series(key, header[:-2], "trial", 7, 1, n, header)
            for k, ns in timings.items():
                op, image, method = k if len(k) == 3 else ("median", *k)
                data.append(
                    {
                        "operation": op,
                        "input": image,
                        "method": method,
                        "launch": i,
                        "ns": ns,
                        "ms": ns / 1e6,
                    }
                )
            verified(
                key,
                n * 7,
                n * 7 * 32 * 128**2,
                "full sorting"
                if not mask and name != "matlab"
                else "full comparison with fixtures",
            )
    fields = ["operation", "input", "method"]
    rows = summarize(data, fields, ["ms"])
    assert len(rows) == 34 and all(r["launches"] == 3 for r in rows)
    save("bindings-launches", data)
    save("bindings", [r for r in rows if r["method"] != "NetABI"])
    save("private-abi", [r for r in rows if r["method"] == "NetABI"])


def audit():
    logs = read("launches")
    powers = read("power")
    assert len({r["run"] for r in logs}) == len(logs)
    for r in logs:
        key = r["run"]
        assert (
            r["exit_code"] == "0"
            and hashlib.sha256((RAW / (key + ".csv")).read_bytes()).hexdigest()
            == r["sha256"]
        )
        p = [s for s in powers if s["run"] == key]
        assert p[0]["utc"] <= r["start_utc"] <= r["end_utc"] <= p[-1]["utc"]
        assert all(s["source"] == "AC Power" and s["low_power"] == "0" for s in p)
    assert {r["run"].removesuffix("-log") for r in logs} == {r["run"] for r in CHECKS}
    print(
        len(logs),
        "launch records,",
        len(powers),
        "AC checks,",
        sum(r["checked_destinations"] for r in CHECKS),
        "verified outputs",
    )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        OUT = Path(sys.argv[1])
    layouts()
    planes()
    bindings()
    depth()
    audit()
    save("checks", CHECKS)
