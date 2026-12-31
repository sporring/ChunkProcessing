"""Cross-check the paired study with the original cp-planar command line."""

import csv
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parents[3]
work = root / "target/fixed-fma"
original, updated, report = map(Path, sys.argv[1:])
# run.py has checked these against the archived planar hashes.
expected = (work / "512.out").read_bytes()
with tempfile.TemporaryDirectory(dir=work) as tmp, report.open("x") as f:
    folder = Path(tmp)
    (folder / "input").write_bytes((work / "512.in").read_bytes())
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(["launch", "position", "build", "sha256", "visit", "phase", "ns", "allocations"])
    for launch in range(1, 5):
        pair = [("original", original), ("updated", updated)]
        if launch % 2 == 0:
            pair.reverse()
        for position, (name, exe) in enumerate(pair):
            sha = hashlib.sha256(exe.read_bytes()).hexdigest()
            subprocess.run([exe.resolve(), "conv", "512"], cwd=folder, check=True)
            assert (folder / "output").read_bytes() == expected
            times = (folder / "times").read_text().splitlines()
            counts = (folder / "allocations").read_text().splitlines()
            assert len(times) == 10 and counts == ["0"] * 10
            for i, ns in enumerate(times):
                phase = "warmup" if i < 3 else "sample"
                writer.writerow([launch, position, name, sha, i, phase, ns, counts[i]])
