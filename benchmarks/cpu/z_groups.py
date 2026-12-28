"""Run from the repository root with Python 3.10+ and Rust on PATH."""
import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe


def build(info):
    target = probe.TARGET / "shipping"
    triple = next(x.split()[1] for x in info["rustc"].splitlines() if x.startswith("host:"))
    args = ["cargo", "build", "--manifest-path", "benchmarks/Cargo.toml",
            "--release", "--bin", "cp-cpu", "--locked", "--features", "fft",
            "--target", triple, "--target-dir", str(target), "--message-format", "json"]
    info["cargo_flags"] = args[2:-4]
    env = dict(os.environ, CARGO_PROFILE_RELEASE_STRIP="none", CARGO_ENCODED_RUSTFLAGS="")
    artifacts = subprocess.check_output(args, env=env, text=True)
    exe = probe.TARGET / ("z_groups.exe" if os.name == "nt" else "z_groups")
    flags = ["--edition=2021", "-O", "--target", triple]
    info["rustc_flags"] = flags.copy()
    for line in artifacts.splitlines():
        item = json.loads(line)
        for lib in item.get("filenames", []):
            if lib.endswith(".rlib"):
                flags.extend(["-L", "dependency=" + str(Path(lib).parent)])
                name = item["target"]["name"]
                if name in ("chunkprocessing", "rustfft"):
                    flags.extend(["--extern", name + "=" + lib])
                if name == "rustfft":
                    info["rustfft"] = item["package_id"]
    subprocess.run(["rustc", *flags, "benchmarks/cpu/z_groups.rs", "-o", exe], check=True)
    info["sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in (exe, Path(__file__), Path(__file__).with_suffix(".rs"))}
    return exe


def summarize(out):
    groups, hashes = {}, {}
    keys = "n width mode layout direction method".split()
    with (out / "raw.csv").open() as f:
        for r in csv.DictReader(f):
            key = tuple(r[k] for k in keys)
            n, w, mode, layout, direction, method = key
            tag = (n, w, "transfer" if mode == "transfer" else "transform", direction)
            assert hashes.setdefault(tag, r["hash"]) == r["hash"]
            assert float(r["error"]) < 2e-5 and int(r["diff"]) == int(r["allocs"]) == 0
            groups.setdefault(key, []).append(r)
    assert len(groups) == (6 * 5 + 1) * 2 * 4
    times = {}
    for key, rows in groups.items():
        assert [(int(r["launch"]), int(r["visit"])) for r in rows] == [
            (i, j) for i in range(4) for j in range(9)]
        times[key] = [median(int(r["ns"]) for r in rows[i+2:i+9]) for i in range(0, 36, 9)]
    result = []
    for key, rows in groups.items():
        ns = times[key]
        ratios = [a/b for a, b in zip(times[key[:-1]+("0",)], ns)]
        row = dict(zip(keys, key))
        row.update({k: rows[0][k] for k in ("g", "extra", "active", "reserved", "hash")})
        samples = int(row["n"]) * int(row["width"])
        if row["mode"] == "xyz":
            samples = 512*512*16
        row.update(ms=median(ns)/1e6, min_ms=min(ns)/1e6, max_ms=max(ns)/1e6,
                   speedup=median(ratios), min_ratio=min(ratios), max_ratio=max(ratios),
                   Msamples_s=samples*1000/median(ns), max_error=max(float(r["error"]) for r in rows))
        result.append(row)
    probe.write_rows(out / "summary.csv", result)


def main():
    info = probe.host()
    info["start"] = probe.now().isoformat()
    info["power_line"] = probe.command("powershell.exe", "-NoProfile", "-Command",
        "Add-Type -AssemblyName System.Windows.Forms; [System.Windows.Forms.SystemInformation]::PowerStatus.PowerLineStatus")
    assert info["power_line"] == "Online"
    out = Path("benchmarks/results/cpu") / ("windows-4800hs-groups-" + info["revision"][:7]) / probe.now().strftime("%Y%m%dT%H%M%SZ")
    out.mkdir(parents=True)
    print(out, flush=True)
    exe = build(info)
    info["runs"] = []
    with (out / "raw.csv").open("w") as f:
        print("launch,n,width,mode,layout,direction,visit,order,method,g,extra,active,reserved,ns,allocs,hash,error,diff", file=f, flush=True)
        for launch in range(4):
            info["runs"].append(dict(launch=launch, start=probe.now().isoformat()))
            (out / "host.json").write_text(json.dumps(info, indent=2)+"\n")
            subprocess.run([exe, str(launch)], stdout=f, check=True)
            info["runs"][-1]["end"] = probe.now().isoformat()
    (out / "host.json").write_text(json.dumps(info, indent=2)+"\n")
    summarize(out)


if __name__ == "__main__":
    main()
