"""Inspect linked Mach-O code, including the actual target of the fmaf calls."""

import re
import subprocess
import sys
from pathlib import Path


def interior(lines, pattern, count):
    """Find a straight-line loop with the expected number of fused operations."""
    addresses = {}
    for i, line in enumerate(lines):
        address = re.match(r"\s*([0-9a-f]+):", line)
        if address:
            addresses[address[1]] = i
        branch = re.search(r"\bjne\s+0x([0-9a-f]+)", line)
        if branch and branch[1] in addresses:
            body = lines[addresses[branch[1]]:i+1]
            if len(body) < 60 and sum(bool(pattern.search(x)) for x in body) == count:
                return body
    raise ValueError(f"No loop with {count} operations. Inspect this compiler's output.")


exe = Path(sys.argv[1])
symbols = subprocess.check_output(["nm", exe], text=True).splitlines()
stubs = subprocess.check_output(["otool", "-Iv", exe], text=True)
stub = next(int(line.split()[0], 16) for line in stubs.splitlines() if line.endswith(" _fmaf"))
print("libm _fmaf stub", hex(stub))
call = re.compile(r"callq?\s+" + hex(stub) + r"\b")
packed = re.compile(r"vfmadd\d+ps\s+.*%ymm")
scalar = re.compile(r"vfmadd\d+ss\s+")
found = set()
for line in symbols:
    name = line.split()[-1]
    if "accumulate_full_row" in name:
        kind = "baseline" if name.endswith("4base") or "--original" in sys.argv else "row"
    elif "with_fma" in name and "fused" in name and "accumulate_plane" in name:
        kind = "guarded"
    elif "with_fma" in name and "fused" in name and "4axis" in name:
        kind = "axis"
    else:
        continue
    asm = subprocess.check_output(
        ["objdump", "-d", "--disassemble-symbols=" + name, exe], text=True
    )
    lines = asm.splitlines()
    calls = [l for l in lines if call.search(l)]
    vectors = [l for l in lines if packed.search(l)]
    tails = [l for l in lines if scalar.search(l)]
    print(kind, name)
    print("static fmaf calls", len(calls), "packed YMM", len(vectors), "scalar", len(tails))
    if kind == "baseline":
        assert calls and not vectors
        print(*interior(lines, call, 6), sep="\n")
    if kind in ("axis", "guarded") or name.endswith("3fma"):
        assert vectors and not calls
        print(*interior(lines, packed, 12), *tails[:2], sep="\n")
    found.add(kind)
if "--original" in sys.argv:
    assert "baseline" in found
elif exe.name.startswith("pair-"):
    assert {"baseline", "axis"} <= found
if "--require-guard" in sys.argv:
    assert "guarded" in found, "missing guarded fixed convolution"
