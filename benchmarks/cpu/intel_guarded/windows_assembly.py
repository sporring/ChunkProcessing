"""Count linked FMA sites from MSVC maps and dumpbin for the guarded comparison."""
import csv
import json
import re
import subprocess
import sys
from bisect import bisect_right
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from build import PROFILES, WORK


def inspect(folder, dumpbin):
    build = json.loads((folder / "host.json").read_text())["build"]
    exe = WORK / "measure.exe"
    assert sha256(exe.read_bytes()).hexdigest() == build["binary"]
    owners = {}
    for profile in PROFILES:
        release = WORK / profile / "release"
        lib, = release.rglob("libchunkprocessing-*.rlib")
        assert sha256(lib.read_bytes()).hexdigest() == build[profile]["core"]
        owners[lib.stem] = owners["lib" + profile] = profile

    # Keep aliases together when the linker folds identical functions.
    symbols = defaultdict(list)
    for line in (WORK / "measure.map").read_text().splitlines():
        fields = line.split()
        if len(fields) >= 5 and fields[0].startswith("0001:") and fields[3] == "f":
            symbols[int(fields[2], 16)].append((fields[1], fields[-1].split(":")[0]))
    starts = sorted(symbols)
    counts = defaultdict(Counter)
    text = subprocess.check_output([dumpbin, "/nologo", "/disasm:nobytes", exe], text=True)
    pattern = r"^\s*([0-9A-Fa-f]+):\s+(?:call\s+(fmaf?)\b|vfn?m(?:add|sub)\d+([ps][ds])\b)"
    for address, call, fused in re.findall(pattern, text, re.MULTILINE):
        index = bisect_right(starts, int(address, 16)) - 1
        if index >= 0:
            counts[starts[index]][call or fused] += 1
    keys = ["fma", "fmaf", "pd", "ps", "sd", "ss"]
    with (folder / "assembly.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["profile", "address", "call_fma", "call_fmaf", "packed_f64",
                         "packed_f32", "scalar_f64", "scalar_f32", "symbol"])
        for start in sorted(counts):
            for name, lib in symbols[start]:
                if lib in owners:
                    writer.writerow([owners[lib], hex(start), *(counts[start][k] for k in keys), name])


if __name__ == "__main__":
    inspect(Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "dumpbin.exe")
