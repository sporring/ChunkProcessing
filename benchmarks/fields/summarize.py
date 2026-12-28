# SPDX-License-Identifier: MPL-2.0
"""Validate the three launches and report per-call medians and paired ratios."""
import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

root = Path(sys.argv[1])
methods = {key: ("fused", "reuse", "pool") for key in ("f32_u8", "u16_u8", "f32_u16", "f64_u16")}
methods.update(cross32=("native", "scalar", "widened"), cross64=("native", "scalar", "compensated"),
               f32_f32=("bench", "old"), u16_u16=("bench", "old"))
observed = defaultdict(dict)
for launch in range(3):
    for prefix in ("run", "bench", "old"):
        with (root / f"{prefix}-{launch}.csv").open() as source:
            for row in csv.DictReader(source):
                side, op = int(row["side"]), row["operation"]
                key = side, op, row["method"] if prefix == "run" else prefix, launch
                visit = int(row["round"])
                if (int(row["launch"]) != launch or row["verification"] != "ok"
                        or visit in observed[key] or key[2] not in methods[op]):
                    raise ValueError(row)
                observed[key][visit] = row

with (root / "summary.csv").open("w", newline="") as output:
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(["side", "operation", "method", "ms", "min_ms", "max_ms", "Mpix_s",
                     "time_over_first_method", "warm_managed_bytes_max", "temp_bytes", "traffic_bytes"])
    for side in (256, 512, 1024, 2048):
        for op, group in methods.items():
            for method in group:
                times, allocated, sizes = [], [], set()
                for launch in range(3):
                    visits = observed.pop((side, op, method, launch))
                    if sorted(visits) != list(range(11)):
                        raise ValueError(visits)
                    warm = [visits[i] for i in range(2, 11)]
                    times.append(median(1000 * int(r["ticks"]) / int(r["frequency"]) / int(r["calls"])
                                        for r in warm))
                    allocated.extend(int(r["managed_bytes"]) for r in warm)
                    sizes.update((r["temp_bytes"], r["traffic_bytes"]) for r in warm)
                if method == group[0]:
                    control = times
                if len(sizes) != 1:
                    raise ValueError(sizes)
                ms = median(times)
                ratio = median(x/y for x, y in zip(times, control))
                writer.writerow([side, op, method, ms, min(times), max(times), side**2/(ms*1000),
                                 ratio, max(allocated), *sizes.pop()])
if observed:
    raise ValueError("Unexpected rows")
