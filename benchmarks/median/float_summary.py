"""Print median trial metrics for each stage and full-plane comparison."""

import csv
import sys
from collections import defaultdict
from statistics import median

samples = defaultdict(dict)
for path in sys.argv[1:]:
    with open(path, newline="") as src:
        for a in csv.DictReader(src):
            key = (
                int(a["width"]),
                int(a["radius"]),
                a["image"],
                a["stage"],
                a["method"],
            )
            trial = int(a["trial"])
            assert trial not in samples[key] and int(a["allocations"]) == 0
            samples[key][trial] = int(a["ns"])

print(
    "width,radius,image,stage,method,first_ms,warmup_ms,median_ms,ns_pixel,Mpix_s,speedup"
)
for key, series in samples.items():
    w, radius, image, stage, method = key
    assert set(series) == set(range(7))
    ns = median(series[t] for t in range(2, 7))
    base = samples.get((w, radius, image, "plane", "Baseline"))
    ratio = ""
    if base and stage == "plane":
        ratio = f"{median(base[t] for t in range(2, 7)) / ns:.2f}"
    print(
        *key,
        f"{series[0] / 1e6:.3f}",
        f"{series[1] / 1e6:.3f}",
        f"{ns / 1e6:.3f}",
        f"{ns / w**2:.1f}",
        f"{1e3 * w**2 / ns:.2f}",
        ratio,
        sep=",",
    )
