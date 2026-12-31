"""Median of within-process medians. Keep round zero in the raw data."""
import csv
import sys
from collections import defaultdict
from statistics import median

data = defaultdict(dict)
with open(sys.argv[1], newline="") as stream:
    for row in csv.DictReader(stream):
        key = (row["operation"], int(row["samples"]), row["route"], int(row["launch"]))
        turn = int(row["round"])
        assert turn not in data[key]
        data[key][turn] = int(row["batch_ns"]) / int(row["calls"]) / 1000

packed = "--packed" in sys.argv
rounds = 12 if packed else 10
assert all(set(values) == set(range(rounds + 1)) for values in data.values())
widths = (1024,) if "--native" in sys.argv else (64, 256, 257, 512, 1024)
if packed:
    widths = (64, 256, 512, 1024)
names = list(dict.fromkeys(key[0] for key in data))
assert len(data) == len(names) * len(widths) * (3 if packed else 2) * 5 and names


def time(op, width, route):
    return median(
        median(data[op, width**2, route, i][r] for r in range(1, rounds + 1))
        for i in range(1, 6)
    )


print("| Operation | " + " | ".join(f"{w}²" for w in widths) + " |")
print("|---|" + "---:|" * len(widths))
if packed:
    for route in ("bytes", "packed", "converted"):
        values = [time("dilate-x", w, route) for w in widths]
        print(f"| {route} | " + " | ".join(f"{v:.3f}" for v in values) + " |")
    sys.exit()

for name in names:
    cells = []
    for width in widths:
        old = time(name, width, "baseline")
        new = time(name, width, "candidate")
        cells.append(f"{old:.3f} → {new:.3f} ({old/new:.2f}×)")
    print("| " + " | ".join([name, *cells]) + " |")
