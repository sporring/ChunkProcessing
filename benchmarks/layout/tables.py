"""Regenerate tables and PGF coordinates from the retained measurements."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median, quantiles

here = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, default=here / "build" / "generated")
out = parser.parse_args().output
out.mkdir(parents=True, exist_ok=True)

labels = {
    "threshold": "Threshold",
    "max3": "Maximum",
    "conv3": "Convolution",
    "med16": "Median U16",
    "med32": "Median F32",
}
routes = ["volume", "singleton", "list", "clipped", "packed"]


def table(name, rows):
    (out / (name + ".tex")).write_text(
        "".join(" & ".join(map(str, row)) + r" \\" + "\n" for row in rows)
    )


def read(path):
    with (here / (path + ".csv")).open() as f:
        return list(csv.DictReader(f))


groups = defaultdict(lambda: defaultdict(list))
for r in read("layout"):
    assert int(r["allocs"]) == 0
    if int(r["round"]):
        groups[int(r["w"]), r["op"]][r["layout"]].append(int(r["ns"]) / 1e6)
assert len(groups) == 18
times, ratios = [], []
for (w, op), g in groups.items():
    assert all(len(g[k]) == 10 for k in routes)
    t = [median(g[k]) for k in routes]
    times.append([w, labels[op], *(f"{v:.4f}" for v in t)])
    if w in (128, 512):
        paired = [x / y for x, y in zip(g["list"], g["volume"])]
        q = quantiles(paired, method="inclusive")
        ratios.append(
            [
                w,
                labels[op],
                f"{t[2] / t[0]:.2f}",
                f"{q[0]:.2f}--{q[2]:.2f}",
                f"{t[3] / t[0]:.2f}",
                f"{t[4] / t[3]:.2f}",
            ]
        )
table("times", times)
table("ratios", ratios)

slabs = defaultdict(lambda: defaultdict(list))
for r in read("slabs"):
    if int(r["round"]):
        slabs[int(r["w"]), r["op"]][int(r["count"])].append(int(r["ns"]))
assert len(slabs) == 8
for w in (128, 512):
    with (out / f"counts{w}.dat").open("w") as f:
        ops = [op for op in labels if (w, op) in slabs]
        print("n", *ops, file=f)
        for k in (1, 2, 4, 8, 16, 32):
            ratios = []
            for op in ops:
                g = slabs[w, op]
                assert len(g[k]) == 12
                ratios.append(f"{median(g[k]) / median(g[1]):.4f}")
            print(k, *ratios, file=f)

rss = defaultdict(list)
for r in read("rss"):
    rss[int(r["depth"]), r["route"]].append(int(r["peak_bytes"]) / 2**20)
assert all(len(a) == 5 for a in rss.values())
table(
    "memory",
    [
        [d, d // 2, 1, *(f"{median(rss[d, k]):.2f}" for k in ["volume", "stream"])]
        for d in (16, 128, 1024)
    ],
)

# Trial zero is stored but excluded from the three process medians.
values = defaultdict(list)
for run in (1, 2, 3):
    for program in (
        "arrays",
        "planes",
        "itk",
        "mask-arrays",
        "mask-planes",
        "mask-itk",
        "matlab",
    ):
        path = here / f"{program}-{run}.csv"
        if program == "matlab" and run > 1 and not path.exists():
            continue
        with path.open() as f:
            for record in csv.reader(f):
                op, img, method, trial, ns = (
                    ["median", *record] if len(record) == 4 else record
                )
                group = values[op, method, img, run]
                assert int(trial) == len(group)
                group.append(int(ns))
matlab_runs = len(list(here.glob("matlab-*.csv")))
assert 1 <= matlab_runs <= 3 and len(values) == 14 * 2 * 3 + 6 * matlab_runs
assert all(len(g) == 7 for g in values.values())

for op, filename, methods in [
    (
        "median",
        "bindings",
        ["Python", "NetVolume", "NetPlanes", "ITK", "SciPy", "MATLAB"],
    ),
    (
        "threshold",
        "threshold",
        ["Python", "NetVolume", "NetPlanes", "ITK", "NumPy", "MATLAB"],
    ),
    ("labels", "labels", ["Python", "ITK", "SciPy", "MATLAB"]),
]:
    scale = 1000 if op == "threshold" else 1e6
    rows = []
    for method in methods:
        row = [
            {
                "Python": "Python volume",
                "NetVolume": ".NET volume",
                "NetPlanes": ".NET planes",
                "ITK": "C++/ITK",
            }.get(method, method)
        ]
        for img in ("ramp", "uniform"):
            runs = matlab_runs if method == "MATLAB" else 3
            m = [
                median(values[op, method, img, i][1:]) / scale
                for i in range(1, runs + 1)
            ]
            spread = f"{min(m):.2f}--{max(m):.2f}" if runs > 1 else "---"
            row.extend([f"{median(m):.2f}", spread])
        rows.append(row)
    table(filename, rows)

# Supplementary ITK controls never contribute to a comparison row.
for driver, operation, inputs in [
    (
        "threshold-control",
        "threshold_order",
        ("ramp", "ramp_reordered", "uniform", "uniform_reordered"),
    ),
    ("itk-one-thread", "threshold_threads", ("ramp", "uniform")),
    ("itk-default-threads", "threshold_threads", ("ramp", "uniform")),
]:
    control = defaultdict(list)
    for run in (1, 2, 3):
        with (here / f"{driver}-{run}.csv").open() as f:
            for op, img, method, trial, ns in csv.reader(f):
                assert (op, method) == (operation, "ITK") and img in inputs
                group = control[img, run]
                assert int(trial) == len(group) and int(ns) > 0
                group.append(int(ns))
    assert len(control) == len(inputs) * 3 and all(
        len(g) == 7 for g in control.values()
    )
    for img in inputs:
        times = [median(control[img, i][1:]) / 1e6 for i in (1, 2, 3)]
        print(
            f"{driver} {img}: {median(times):.4f} ms ({min(times):.4f}–{max(times):.4f})"
        )

# Report only the tested library across input layouts.
data = defaultdict(list)
for r in read("traversal"):
    if r["build"] == "candidate":
        data[int(r["width"]), r["op"], r["layout"]].append(float(r["median_ns"]) / 1000)
assert len(data) == 108 and all(len(v) == 4 for v in data.values())
rows = []
for width in (128, 256):
    for op, label in [
        ("crop", "Crop"),
        ("gauss_xyz", "Gaussian XYZ"),
        ("reflect_xyz", "Gaussian ZYX"),
        ("nearest", "Nearest resize"),
        ("linear", "Linear resize"),
        ("shear", "Affine shear"),
    ]:
        rows.append(
            [
                width,
                label,
                *[
                    f"{median(data[width, op, route]):.1f}"
                    for route in ["1", "separate", "uneven", "splitX"]
                ],
            ]
        )
table("partitions", rows)
