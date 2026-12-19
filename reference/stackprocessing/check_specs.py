"""Audit the named facade bindings in the pinned F# source without compiling it."""
from pathlib import Path
import re

root = Path(__file__).resolve().parents[2]
source = root.parent / "stackProcessing/src/StackProcessing/StackProcessing.fs"
index = root / "spec/stackprocessing.md"

# The pinned facade declares each binding at column zero on a single line.
# Fail on unfamiliar syntax so a change of convention triggers review.
bindings = {}
# The public index uses 291d7e5 line numbers. 27da9d6 added only this header
# to the facade. Preserve all other line/range and duplicate checks.
facade = source.read_text(encoding="utf-8-sig").removeprefix("// SPDX-License-Identifier: MPL-2.0\n")
for number, line in enumerate(facade.splitlines(), 1):
    if not line.startswith("let "):
        continue
    declaration = re.sub(r"^let\s+(?:(?:mutable|inline|rec)\s+)*", "", line)
    if declaration.startswith(("private ", "internal ", "(")):
        continue
    match = re.match(r"[A-Za-z_][\w']*", declaration)
    if not match or match[0] in bindings:
        raise SystemExit(f"Review declaration at line {number}: {line}")
    bindings[match[0]] = number

seen = set()
host = 0
for row in index.read_text(encoding="utf-8").splitlines():
    if not row.startswith("| ["):
        continue
    _, location, contract, names, _ = row.split("|")
    first, last = map(int, re.search(r"\[(\d+)–(\d+)\]", location).groups())
    for name in re.findall(r"`([A-Za-z_][\w']*)`", names):
        if name in seen or name not in bindings or not first <= bindings[name] <= last:
            raise SystemExit(f"Duplicate, unknown or misplaced entry: {name}")
        seen.add(name)
        host += contract.strip().startswith("Host")
if seen != bindings.keys():
    raise SystemExit(f"Missing from index: {sorted(bindings.keys() - seen)}")
print(f"Checked {len(seen)} named bindings including {host} host utilities")
