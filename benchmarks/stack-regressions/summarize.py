"""Paired medians from the two independent studies, excluding two warm-ups."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median
import sys


def summarize(path, versions, stages):
    times = defaultdict(dict)
    alloc = defaultdict(list)
    for r in csv.DictReader((path/"observations.csv").open()):
        pair, visit = int(r["pair"]), int(r["visit"])
        version = r["version"]
        if stages:
            key = (r["width"], r["stage"])
            ns, size = int(r["ns"]), int(r["allocated"])
        else:
            key = (r["bytes"], r["k"], r["access"])
            ns, size = int(r["ticks"])*1e9/int(r["frequency"]), int(r["managed_bytes"])
        samples = times[key, version, pair]
        assert visit not in samples and pair in range(6)
        samples[visit] = ns
        if visit >= 2:
            alloc[key, version].append(size)
    keys = sorted(set(k for k, _, _ in times))
    expected = {"three": 3, "binding": 8}.get(path.name, 10 if stages else 22)
    assert len(keys) == expected
    with (path/"summary.csv").open("w") as file:
        w = csv.writer(file, lineterminator="\n")
        w.writerow((["width", "stage", "baseline"] if stages else ["bytes", "k", "access"])
                   + [f"{v}_{s}" for v in (["baseline", "rust"] if stages else versions) for s in ("ms", "max_alloc")]
                   + ["ratio", "min_ratio", "max_ratio"])
        for key in keys:
            labels = versions if key[-1] != "local64" else ["components", "components"]
            row = list(key)
            if stages:
                row.append("rust32" if key[-1] == "local64" else "fsharp")
            distributions = []
            for index, v in enumerate(labels):
                part = (key[0], "local32") if index == 0 and key[-1] == "local64" else key
                launches = []
                for i in range(6):
                    samples = times[part, v, i]
                    assert sorted(samples) == list(range(9))
                    launches.append(median(samples[x] for x in range(2, 9)))
                row.extend([median(launches)/1e6, max(alloc[part, v])])
                distributions.append(launches)
            ratios = [b/a for a,b in zip(*distributions)]
            w.writerow(row + [round(f(ratios), 5) for f in (median, min, max)])


if __name__ == "__main__":
    root = Path(sys.argv[1])
    summarize(root/"planes", ["v0.1.0", "HEAD"], False)
    for name in ("retained", "three"):
        if (root/name).is_dir():
            summarize(root/name, ["dec22", "dec26"], False)
    for path in (root/"labels", root/"labels-tiered"):
        if not path.is_dir():
            continue
        summarize(path, ["fsharp", "components"], True)
    if (root/"binding").is_dir():
        summarize(root/"binding", ["fsharp", "binding"], True)
