"""Summarize paired owner trials with median times in microseconds."""

import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

pairs = defaultdict(dict)
with Path(sys.argv[1]).open() as f:
    for r in csv.DictReader(f):
        key = r["width"], r["op"], r["layout"], r["build"]
        assert r["pair"] not in pairs[key]
        pairs[key][r["pair"]] = float(r["median_ns"]) / 1000

assert all(set(p) == {"1", "2", "3", "4"} for p in pairs.values())
print("width operation layout before_us after_us speedup min_pair max_pair")
for w, op, layout in dict.fromkeys(k[:3] for k in pairs):
    a, b = [pairs[w, op, layout, v] for v in ("base", "candidate")]
    before, after = median(a.values()), median(b.values())
    ratios = [a[k] / b[k] for k in a]
    print(
        w,
        op,
        layout,
        *[
            f"{v:.2f}"
            for v in [before, after, before / after, min(ratios), max(ratios)]
        ],
    )
