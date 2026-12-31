"""Audit the recorded comparison independently of the running executable."""
import csv
from collections import defaultdict
from pathlib import Path
import sys


def rows(filename):
    with (directory / filename).open() as stream:
        return list(csv.DictReader(stream))


directory = Path(sys.argv[1])
visits = defaultdict(list)
for row in rows("raw.csv"):
    key = tuple(row[k] for k in ("case", "depth", "height", "width", "visit"))
    visits[key, row["launch"]].append(row)
orders = defaultdict(set)
for (key, launch), batch in visits.items():
    assert [r["position"] for r in batch] == ["0", "1", "2"]
    assert len({r["calls"] for r in batch}) == 1
    assert {r["profile"] for r in batch} == {"shipping", "guarded", "portable"}
    orders[key].add(tuple(r["profile"] for r in batch))
assert len(orders) == 54 * 9
assert all(len(seen) == 6 for seen in orders.values())
print("All six orders and equal call counts verified for every case and visit.")

if "--no-assembly" in sys.argv:
    print("Assembly checks omitted for this non-x86 run.")
    sys.exit(0)

assembly = rows("assembly.csv")
for kernel, field in [
    ("axis6blocks", "packed_f32"),
    ("reflect_forward", "packed_f64"),
    ("zero_columns", "packed_f32"),
    ("odd_runs", "packed_f64"),
    ("sobel6volume", "packed_f32"),
    ("filter_blocksKb1_tff", "packed_f32"),
    ("filter_blocksKb1_lfd", "packed_f64"),
    ("filter_blocksKb1_ddd", "packed_f64"),
]:
    found = [r for r in assembly if r["profile"] == "guarded"
             and "with_fma5fused" in r["symbol"] and kernel in r["symbol"]]
    assert found and any(int(r[field]) > 0 for r in found), kernel
    assert all(r["call_fma"] == r["call_fmaf"] == "0" for r in found), kernel
    print(kernel, field, sorted({int(r[field]) for r in found}))
for r in assembly:
    if r["profile"] == "portable":
        assert not any(int(r[k]) for k in ("packed_f32", "packed_f64", "scalar_f32", "scalar_f64"))
