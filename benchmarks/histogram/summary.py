"""Verify matching results and report medians of warm process medians."""
import csv
from collections import defaultdict
from statistics import median
import sys


def summarize(path, column, paths, expected):
    groups = defaultdict(dict)
    cases = defaultdict(set)
    with open(path, newline="") as stream:
        for row in csv.DictReader(stream):
            case = (row["input"], row[column])
            cases[case].add(row.get("result_bits"))
            key = (*case, row["variant"], int(row["launch"]))
            visit = int(row["visit"])
            assert visit not in groups[key] and int(row["allocations"]) == 0
            groups[key][visit] = int(row["elapsed_ns"]) / int(row["calls"])
    assert len(cases) == expected and all(len(v) == 1 for v in cases.values())
    assert len(groups) == expected * len(paths) * 4
    assert all(set(g) == set(range(9)) for g in groups.values())
    print("input", column, *(v + "_us" for v in paths), sep=",")
    for case in cases:
        times = []
        for variant in paths:
            visits = [groups[(*case, variant, i)] for i in range(4)]
            times.append(median(median(v[j] for j in range(2, 9)) for v in visits) / 1000)
        print(*case, *(f"{t:.3f}" for t in times), sep=",")


summarize(sys.argv[1], "query", ("previous", "explicit", "implicit", "reuse"), 12)
if len(sys.argv) > 2:
    summarize(sys.argv[2], "samples", ("in_place", "copy_select", "build_histogram"), 8)
