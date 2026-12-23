"""Reproduce the two additional control summaries from counters and raw times."""

from collections import defaultdict
from statistics import median

from analyze import read, write


def diagnostics(raw, dest):
    if (raw / "pivots.csv").exists():
        rows = []
        for region, expected in [("interior", 220**3), ("edge", 224**3 - 220**3)]:
            data = [r for r in read(raw / "pivots.csv") if r["region"] == region]
            total = sum(int(r["count"]) for r in data)
            hist = {
                int(r["survivors"]): int(r["count"])
                for r in data
                if r["outcome"] == "selection"
            }
            if total != expected or not all(1 <= n <= 125 for n in hist):
                raise ValueError(region)
            missed = sum(hist.values())
            rows.append(
                {
                    "region": region,
                    "voxels": total,
                    "pivot_hits": total - missed,
                    "hit_pct": 100 * (1 - missed / total),
                    "selections": missed,
                    "mean_survivors_on_miss": sum(k * v for k, v in hist.items())
                    / missed
                    if missed
                    else "",
                    "max_survivors": max(hist, default=0),
                }
            )
        write(dest, "pivots", rows)
    if (raw / "traversal.csv").exists():

        def key(r):
            return r["variant"], r["op"], r["width"], r["layout"]

        counts = {key(r): r for r in read(raw / "lookup-counts.csv")}
        for (variant, op, width, layout), r in counts.items():
            ref = counts["release", op, width, layout]
            if r["checksum"] != ref["checksum"]:
                raise ValueError(f"{variant} checksum mismatch")
        values = defaultdict(lambda: defaultdict(list))
        for r in read(raw / "traversal.csv"):
            if int(r["round"]):
                values[key(r)][r["launch"]].append(int(r["ns"]))
        rows = []
        for k, r in counts.items():
            variant, op, width, layout = k
            group = values[k]
            if len(group) != 5 or any(len(seq) != 12 for seq in group.values()):
                raise ValueError(k)
            base = values["release", op, width, layout]
            times = [median(s) / 1e3 for s in group.values()]
            ratios = [median(v) / median(base[launch]) for launch, v in group.items()]
            rows.append(
                {
                    "variant": variant,
                    "op": op,
                    "width": width,
                    "layout": layout,
                    "owner_lookups": r["owner_lookups"],
                    "positions": r["positions"] if op == "linear" else "",
                    "us": median(times),
                    "us_lo": min(times),
                    "us_hi": max(times),
                    "variant_over_release": median(ratios),
                    "ratio_lo": min(ratios),
                    "ratio_hi": max(ratios),
                }
            )
        write(dest, "traversal", rows)
