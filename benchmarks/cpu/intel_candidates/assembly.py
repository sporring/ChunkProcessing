"""Static fused instruction sites in the linked Intel Mac comparison."""
import csv
from pathlib import Path
import re
import subprocess
import sys

work = Path(__file__).resolve().parents[3] / "target/intel-candidates"
exe = work / "measure"
profiles = {}
for path in sorted(work.glob("*.s")):
    with path.open() as source:
        call = next(line for line in source if "harris_response3_into" in line)
    tag = re.search(r"Cs\w+?_15chunkprocessing", call)[0]
    profiles[tag] = path.stem
assert len(profiles) == 6
stubs = subprocess.check_output(["otool", "-Iv", exe], text=True)
addresses = {int(a, 16): f for a, f in re.findall(r"(0x\w+)\s+\d+\s+(_fmaf?)\b", stubs)}
assert set(addresses.values()) == {"_fma", "_fmaf"}
writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(["profile", "call_fma", "call_fmaf", "packed_f64", "packed_f32",
                 "scalar_f64", "scalar_f32", "symbol"])
disasm = subprocess.check_output(["objdump", "-d", exe], text=True)
for block in disasm.split("\n\n"):
    label, _, body = block.partition("\n")
    if "<__R" not in label:
        continue
    symbol = label.split("<")[1].split(">")[0]
    for tag, profile in profiles.items():
        if tag in symbol or ("_" + str(len(profile)) + profile) in symbol:
            break
    else:
        continue
    calls = [addresses.get(int(a, 16)) for a in re.findall(r"callq\s+(0x\w+)", body)]
    fused = re.findall(r"\bvfn?m(?:add|sub)\d+([ps][ds])\b", body)
    counts = [calls.count("_fma"), calls.count("_fmaf"), *(fused.count(x) for x in ("pd","ps","sd","ss"))]
    if any(counts) or re.search("sobel|hessian|response3|convolve_windowed|eigenvalues_into", symbol):
        writer.writerow([profile, *counts, symbol])
