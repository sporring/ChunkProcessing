"""Verify matching results and report medians of warm process medians."""
import csv
from collections import defaultdict
from statistics import median
import sys

groups = defaultdict(dict)
bits = defaultdict(set)
with open(sys.argv[1], newline="") as stream:
    for row in csv.DictReader(stream):
        case = (row["input"], row["query"])
        bits[case].add(row["result_bits"])
        key = (*case, row["variant"], int(row["launch"]))
        visit = int(row["visit"])
        assert visit not in groups[key] and int(row["allocations"]) == 0
        groups[key][visit] = int(row["elapsed_ns"]) / int(row["calls"])
assert len(bits) == 12 and all(len(v) == 1 for v in bits.values())
assert len(groups) == 12 * 4 * 4 and all(set(g) == set(range(9)) for g in groups.values())
print("input,query,previous_us,explicit_us,implicit_us,reuse_us")
for case in bits:
    times = []
    for path in ("previous", "explicit", "implicit", "reuse"):
        visits = [groups[(*case, path, i)] for i in range(4)]
        times.append(median(median(v[j] for j in range(2, 9)) for v in visits) / 1000)
    print(*case, *(f"{t:.3f}" for t in times), sep=",")
