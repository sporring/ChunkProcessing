"""Summarize single-worker Float32 probes, including every descriptor count."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

counts = (1, 2, 4, 8, 16, 32)
groups = defaultdict(list)
for run in range(1, 4):
    with Path(__file__).with_name(f"controls-{run}.csv").open() as f:
        for row in csv.DictReader(f):
            key = row["op"], int(row["count"]), run
            assert len(groups[key]) == int(row["round"])
            groups[key].append(int(row["ns"]) / 1000)
assert len(groups) == 6 * len(counts) * 3 and all(len(v) == 13 for v in groups.values())

print("Operation", *counts, "ratio", "min", "max")
for op in dict.fromkeys(k[0] for k in groups):
    times = [[median(groups[op, c, n][1:]) for n in range(1, 4)] for c in counts]
    values = list(map(median, times))
    ratios = [b / a for a, b in zip(times[0], times[-1])]
    print(
        op,
        *[
            f"{v:.2f}"
            for v in [*values, values[-1] / values[0], min(ratios), max(ratios)]
        ],
    )
