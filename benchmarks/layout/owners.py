"""Alternate the baseline and candidate binaries. Write per-process medians."""

import csv
import subprocess
import sys
from collections import defaultdict
from statistics import median

writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(["pair", "build", "op", "width", "layout", "first_ns", "median_ns"])
extra = sys.argv[3:]
assert extra in ([], ["extra"])
programs = [("base", sys.argv[1]), ("candidate", sys.argv[2])]
for pair in range(1, 5):
    for build, program in programs:
        data = subprocess.check_output([program, *extra], text=True)
        samples = defaultdict(list)
        for row in csv.DictReader(data.splitlines()):
            key = row["op"], row["width"], row["layout"]
            assert len(samples[key]) == int(row["round"])
            samples[key].append(int(row["ns"]))
        assert len(samples) == (108 if extra else 44)
        for key, times in samples.items():
            assert len(times) == (13 if extra else 12)
            writer.writerow([pair, build, *key, times[0], median(times[1:])])
    programs.reverse()
