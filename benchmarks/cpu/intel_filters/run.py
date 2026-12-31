"""Store a complete six-launch Intel comparison in a fresh directory."""
import csv
import datetime
import platform
from contextlib import nullcontext
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from statistics import median

from build import EXE, PROFILES, ROOT, WORK, digest


def capture(*cmd):
    return subprocess.check_output(cmd, cwd=ROOT, text=True).strip()


def collect(out, work=WORK, differences=True):
    out.mkdir(parents=True, exist_ok=False)
    exe = work / EXE
    build = json.loads((work / "build.json").read_text())
    assert digest(exe) == build["binary"]
    host = dict(
        revision=capture("git", "rev-parse", "HEAD"),
        branch=capture("git", "branch", "--show-current"),
        status=capture("git", "status", "--short"),
        crates_diff_sha256=hashlib.sha256(subprocess.check_output(["git", "diff", "HEAD", "--", "crates"])).hexdigest(),
        core_sha256=digest(ROOT / "crates/chunkprocessing/src/convolution/mod.rs"),
        rustc=capture("rustc", "-vV"), cargo=capture("cargo", "-V"),
        os=platform.platform() if sys.platform == "win32" else capture("sw_vers"),
        start=(datetime.datetime.now(datetime.timezone.utc).isoformat()
               if sys.platform == "win32" else capture("date", "-u")),
        workers=1, build=build,
    )
    if sys.platform == "win32":
        host.update(cpu=capture("powershell.exe", "-NoProfile", "-Command",
                                r"Get-ItemPropertyValue 'HKLM:\HARDWARE\DESCRIPTION\System\CentralProcessor\0' ProcessorNameString"),
                    power=capture("powercfg", "/getactivescheme"))
    (out / "host.json").write_text(json.dumps(host, indent=2) + "\n")
    log = (out / "differences.csv").open("w") if differences else nullcontext()
    with (out / "raw.csv").open("w") as data, log as diffs:
        if diffs:
            diffs.write("depth,height,width,case,changed_from_gauss,max_abs_delta\n")
            diffs.flush()
        for launch in range(1, 7):
            print("Launch", launch, flush=True)
            result = subprocess.check_output([exe, str(launch)], cwd=work, text=True, stderr=diffs)
            data.write(result if launch == 1 else result.split("\n", 1)[1])
            data.flush()


def summarize(out):
    rows = list(csv.DictReader((out / "raw.csv").open()))
    assert len(rows) == 42 * 6 * 9 * 6
    groups = defaultdict(list)
    metadata = {}
    for r in rows:
        key = tuple(r[k] for k in ("case", "depth", "height", "width"))
        fields = tuple(r[k] for k in ("workspace_bytes", "allocations", "allocated_bytes", "fingerprint"))
        assert metadata.setdefault(key, fields) == fields
        assert r["phase"] == ["first", "warmup", "sample"][min(2, int(r["visit"]))]
        if r["phase"] == "sample":
            groups[key, int(r["launch"]), r["profile"]].append(int(r["elapsed_ns"]) / int(r["calls"]))
    assert len(metadata) == 42
    with (out / "launches.csv").open("w") as raw, (out / "summary.csv").open("w") as summary:
        header = "case,depth,height,width"
        times = ",".join(p + "_ns" for p in PROFILES)
        print(header, "launch", times, sep=",", file=raw)
        print(header, times, "shipping_over_fma,avx2_over_both,shipping_over_native",
              "workspace_bytes,allocations,allocated_bytes,fingerprint", sep=",", file=summary)
        for key, fields in metadata.items():
            launches = []
            for launch in range(1, 7):
                batches = [groups[key, launch, p] for p in PROFILES]
                assert all(len(b) == 7 for b in batches)
                ns = list(map(median, batches))
                print(*key, launch, *ns, sep=",", file=raw)
                shipping, fma, avx2, both, native, _ = ns
                launches.append([*ns, shipping/fma, avx2/both, shipping/native])
            print(*key, *(round(median(v), 4) for v in zip(*launches)), *fields, sep=",", file=summary)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    if "--summary-only" not in sys.argv:
        collect(folder)
    summarize(folder)
