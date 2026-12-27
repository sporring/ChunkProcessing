"""Check the full paired run and summarize per-process medians."""

import csv
from pathlib import Path
from statistics import median
import sys

out = Path(sys.argv[1])
launches = range(1, 1 + (int(sys.argv[2]) if len(sys.argv) > 2 else 5))
shapes = [(32, 257, w) for w in (63, 64, 65, 1023, 1024, 1025)] + [(32, 1024, 1024)]
routes = ("resident", "streamed")
times, work, counts = {}, {}, {}
for n in launches:
    for build in ("old", "new"):
        with (out / f"{n}-{build}.csv").open() as stream:
            for record in csv.DictReader(stream):
                v = {k: x if k == "route" else int(x) for k, x in record.items()}
                shape = v["depth"], v["height"], v["width"]
                r, pos, route = v["round"], v["position"], v["route"]
                assert shape in shapes and r in range(9) and pos in range(2)
                assert routes[(r + pos) % 2] == route
                key = shape, route, build, n, r
                assert key not in times and v["ns"] > 0 and v["allocs"] == 0
                assert counts.setdefault(shape, v["foreground"]) == v["foreground"] > 0
                assert (
                    work.setdefault((shape, route), v["scratch_bytes"])
                    == v["scratch_bytes"]
                )
                times[key] = v["ns"] / 1e6

writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(
    (
        "depth",
        "height",
        "width",
        "route",
        "old_ms",
        "new_ms",
        "speedup",
        "min_speedup",
        "max_speedup",
        "scratch_bytes",
        "foreground",
    )
)
for shape in shapes:
    for route in routes:
        old, new = (
            [
                median(times[shape, route, build, n, r] for r in range(1, 9))
                for n in launches
            ]
            for build in ("old", "new")
        )
        ratios = [a / b for a, b in zip(old, new)]
        values = median(old), median(new), median(ratios), min(ratios), max(ratios)
        writer.writerow(
            (
                *shape,
                route,
                *(f"{v:.5f}" for v in values),
                work[shape, route],
                counts[shape],
            )
        )
