"""Intel follow-up using the same profile order, builds and timing protocol."""
import csv
from pathlib import Path
import sys

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "intel_filters"))
import build
import run

work = build.ROOT / "target/intel-candidates"
if sys.argv[1] == "build":
    build.build()
    build.link(here, work)
elif sys.argv[1] == "link":
    build.link(here, work)
else:
    folder = Path(sys.argv[1])
    if "--summary-only" not in sys.argv:
        run.collect(folder, work, differences=False)
    run.summarize(folder)
    with (folder / "raw.csv").open() as data:
        for row in csv.DictReader(data):
            assert row["allocations"] == row["allocated_bytes"] == "0", row
