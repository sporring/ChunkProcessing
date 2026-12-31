"""Summarize complete pipelines after one verification and one warm-up."""
import csv
from pathlib import Path
from statistics import median
import sys

routes = ("bytes", "exchange", "retained")
if "library" in (Path(sys.argv[1]) / "1.csv").read_text():
    routes += ("library",)
rounds = 2 + 2 * len(routes)
shapes = [(32, 256, 256), (32, 257, 1025), (32, 1024, 1024)]
times, sizes, counts = {}, {}, {}
for launch in range(5):
    with (Path(sys.argv[1]) / f"{launch+1}.csv").open() as f:
        for record in csv.DictReader(f):
            v = {k: x if k == "route" else int(x) for k, x in record.items()}
            shape = v["depth"], v["height"], v["width"]
            r, pos, route = v["round"], v["position"], v["route"]
            key = shape, route, launch, r
            assert shape in shapes and r in range(rounds) and pos in range(len(routes))
            assert routes[(r+pos) % len(routes)] == route and key not in times
            assert counts.setdefault(shape, v["foreground"]) == v["foreground"] > 0
            assert sizes.setdefault((shape, route), v["payload_bytes"]) == v["payload_bytes"]
            assert v["allocs"] == 0 and v["ns"] > 0
            times[key] = v["ns"] / 1e6

assert len(times) == 5 * len(shapes) * len(routes) * rounds
writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(["depth", "height", "width", "route", "ms", "payload_bytes",
                 "foreground", "vs_bytes", "vs_exchange", "vs_retained"])
for shape in shapes:
    ms = {route: [median(times[shape, route, n, r] for r in range(2, rounds))
                  for n in range(5)] for route in routes}
    for route in routes:
        writer.writerow([*shape, route, median(ms[route]), sizes[shape, route], counts[shape],
                         *[median(a/b for a, b in zip(ms[control], ms[route]))
                           for control in routes[:3]]])
