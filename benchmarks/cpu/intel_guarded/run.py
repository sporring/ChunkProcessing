"""Six balanced single-worker processes with matching source and scratch."""
import csv
import datetime
from collections import defaultdict
import hashlib
import json
import platform
from pathlib import Path
from statistics import median
import subprocess
import sys

from build import EXE, PROFILES, ROOT, WORK, digest


def capture(*cmd):
    return subprocess.check_output(cmd, cwd=ROOT, text=True).strip()


def collect(out, stage):
    out.mkdir(parents=True, exist_ok=False)
    exe = EXE
    build = json.loads((WORK / "build.json").read_text())
    assert digest(exe) == build["binary"]
    patch = subprocess.check_output(["git", "diff", build["baseline"], "--", "crates/chunkprocessing/src"], cwd=ROOT)
    system = platform.system()
    if system == "Windows":
        os_info = platform.platform()
        start = datetime.datetime.now(datetime.timezone.utc).isoformat()
    else:
        os_info = capture("sw_vers") if system == "Darwin" else capture("uname", "-a")
        start = capture("date", "-u")
    host = dict(revision=capture("git", "rev-parse", "HEAD"),
                branch=capture("git", "branch", "--show-current"),
                status=capture("git", "status", "--short"),
                core_diff_sha256=hashlib.sha256(patch).hexdigest(),
                rustc=capture("rustc", "-vV"), cargo=capture("cargo", "-V"),
                os=os_info, start=start, workers=1, build=build,
                flags="generic release, rustc -O callers, no extra target features", stage=stage)
    if system == "Windows":
        host.update(cpu=capture("powershell.exe", "-NoProfile", "-Command",
                                r"Get-ItemPropertyValue 'HKLM:\HARDWARE\DESCRIPTION\System\CentralProcessor\0' ProcessorNameString"),
                    power=capture("powercfg", "/getactivescheme"),
                    features=capture("rustc", "--print", "cfg", "-Ctarget-cpu=native").splitlines())
    (out / "host.json").write_text(json.dumps(host, indent=2) + "\n")
    if stage == "shared":
        (out / "shared.patch").write_bytes(patch)
    with (out / "raw.csv").open("w") as data:
        for launch in range(1, 7):
            print("Launch", launch, flush=True)
            result = capture(exe, str(launch), stage)
            print(result if launch == 1 else result.split("\n", 1)[1], file=data, flush=True)
    if system == "Darwin" and platform.machine() == "x86_64":
        with (out / "assembly.csv").open("w") as f:
            subprocess.run([sys.executable, "-B", Path(__file__).with_name("assembly.py")],
                           check=True, stdout=f)


def summarize(out):
    groups = defaultdict(list)
    metadata = {}
    seen = set()
    with (out / "raw.csv").open() as data:
        for r in csv.DictReader(data):
            key = tuple(r[k] for k in ("case", "depth", "height", "width"))
            fields = tuple(r[k] for k in ("workspace_bytes", "allocations", "allocated_bytes", "fingerprint"))
            assert metadata.setdefault(key, fields) == fields
            assert int(r["allocations"]) == (int(r["depth"] != "1") + 2 if key[0].startswith("d") else 0)
            visit = int(r["visit"])
            ident = (key, r["launch"], r["profile"], visit)
            assert ident not in seen
            seen.add(ident)
            assert r["phase"] == ["first", "warmup", "sample"][min(2, visit)]
            if r["phase"] == "sample":
                groups[key, int(r["launch"]), r["profile"]].append(int(r["elapsed_ns"]) / int(r["calls"]))
    assert len(metadata) == (42 if json.loads((out / "host.json").read_text())["stage"] == "shared" else 54)
    assert len(seen) == len(metadata) * 6 * 9 * 3
    with (out / "launches.csv").open("w") as raw, (out / "summary.csv").open("w") as summary:
        header = "case,depth,height,width"
        times = ",".join(p + "_ns" for p in PROFILES)
        print(header, "launch", times, sep=",", file=raw)
        print(header, times, "shipping_over_guarded,portable_over_guarded,min_speedup,max_speedup",
              "workspace_bytes,allocations,allocated_bytes,fingerprint", sep=",", file=summary)
        for key, fields in metadata.items():
            launches = []
            for launch in range(1, 7):
                batches = [groups[key, launch, p] for p in PROFILES]
                assert all(len(b) == 7 for b in batches)
                ns = list(map(median, batches))
                print(*key, launch, *ns, sep=",", file=raw)
                shipping, guarded, portable = ns
                launches.append([*ns, shipping/guarded, portable/guarded])
            ratios = [v[3] for v in launches]
            values = [*(median(v) for v in zip(*launches)), min(ratios), max(ratios)]
            print(*key, *(round(x, 4) for x in values), *fields, sep=",", file=summary)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    if "--summary-only" not in sys.argv:
        collect(folder, "shared" if "--shared" in sys.argv else "final")
    summarize(folder)
