"""Validate the full five-launch experiment and emit paired comparisons."""
import csv
from pathlib import Path
from statistics import median
import sys

routes = ["bytes", "convert", "threshold_bytes", "threshold_bits", "threshold_block", "retained"]
plans = [("Dilate", 1, 3), ("Erode", 2, 3), ("Open", 1, 6),
         ("Dilate", 3, 7), ("Open", 3, 14), ("Close", 5, 26)]
cases = [(32, h, w, *plan)
         for h, w in [(64, 64), (256, 256), (512, 512), (1024, 1024), (257, 1025)]
         for plan in plans]
cases += [(d, 128, 128, "Open", 3, 14) for d in (16, 128, 1024)]
keys = ["depth", "height", "width", "filter", "radius", "passes"]
samples = {}
sizes = {}
foreground = {}
for launch in range(1, 6):
    with (Path(sys.argv[1]) / f"{launch}.csv").open() as f:
        for record in csv.DictReader(f):
            v = {k: x if k in ("filter", "route") else int(x) for k, x in record.items()}
            case = tuple(v[k] for k in keys)
            d, h, w = case[:3]
            route, r = v["route"], v["round"]
            assert case in cases and r in range(7) and v["position"] in range(6)
            assert routes[(r + v["position"]) % 6] == route
            assert v["calls"] == max(1, 1048576 // (d*h*w))
            assert v["allocs"] == 0 and v["batch_ns"] > 0
            key = (case, route, launch, r)
            assert key not in samples
            samples[key] = v["batch_ns"] / v["calls"] / 1e6
            size = (v["scratch_bytes"], v["stream_bytes"])
            assert sizes.setdefault((case, route), size) == size
            assert 0 < foreground.setdefault(case, v["foreground"]) == v["foreground"] < d*h*w

assert len(samples) == len(cases)*5*6*7
writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(keys + ["base", "candidate", "base_ms", "candidate_ms", "speedup",
                        "min_speedup", "max_speedup", "base_scratch", "candidate_scratch",
                        "base_stream", "candidate_stream"])
for case in cases:
    times = {route: [median(samples[case, route, launch, r] for r in range(1, 7))
                     for launch in range(1, 6)] for route in routes}
    for base, alt in [("bytes", "convert"), ("threshold_bytes", "threshold_bits"),
                      ("threshold_bytes", "threshold_block"), ("bytes", "retained")]:
        ratios = [a/b for a, b in zip(times[base], times[alt])]
        writer.writerow([*case, base, alt, median(times[base]), median(times[alt]),
                         median(ratios), min(ratios), max(ratios),
                         sizes[case, base][0], sizes[case, alt][0],
                         sizes[case, base][1], sizes[case, alt][1]])
