"""Static counts in the macOS caller assembly. Check symbol presence in the linked driver."""
import csv
import re
import subprocess
import sys

from build import PROFILES, WORK

symbols = {line.split()[-1] for line in subprocess.check_output(
    ["nm", WORK / "measure"], text=True
).splitlines() if line.strip()}
patterns = [r"callq\s+_fma\b", r"callq\s+_fmaf\b"]
patterns.extend(r"vfmadd\d+" + suffix + r"\b" for suffix in ("pd", "ps", "sd", "ss"))
out = csv.writer(sys.stdout, lineterminator="\n")
out.writerow(["profile", "linked", "call_fma", "call_fmaf", "packed_f64", "packed_f32",
              "scalar_f64", "scalar_f32", "symbol"])
for name in PROFILES:
    source = (WORK / f"{name}.s").read_text()
    for block in source.split("\n__R")[1:]:
        symbol = "__R" + block.partition(":")[0]
        body = block.partition(".cfi_endproc")[0]
        counts = [len(re.findall(p, body)) for p in patterns]
        if any(counts):
            out.writerow([name, int(symbol in symbols), *counts, symbol])
