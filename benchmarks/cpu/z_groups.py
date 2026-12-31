"""Run from the repository root with Python 3.10+ and Rust on PATH."""

import argparse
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


def linux_power():
    readings = []
    for kind in Path("/sys/class/power_supply").glob("*/type"):
        if probe.facts("cat", str(kind)) == "Mains":
            readings.append(probe.facts("cat", str(kind.with_name("online"))))
    if "1" in readings:
        return "Online"
    if readings and all(r == "0" for r in readings):
        return "Offline"
    return None


def configure_host(info):
    info["profile"] = "shipping"
    if info["os"] == "Windows":
        power = probe.command(
            "powershell.exe",
            "-NoProfile",
            "-Command",
            "Add-Type -AssemblyName System.Windows.Forms; [System.Windows.Forms.SystemInformation]::PowerStatus.PowerLineStatus",
        )
    elif info["os"] == "Darwin":
        if info["arch"] == "arm64":
            # The XYZ bitwise control must use the same RustFFT path as portable::gather.
            info["profile"] = "portable"
        power = (
            "Online"
            if "AC Power" in (info.get("power") or "")
            else "Unknown or battery"
        )
    elif info["os"] == "Linux":
        info["affinity"] = sorted(os.sched_getaffinity(0))
        info["cpu_max"] = probe.facts("cat", "/sys/fs/cgroup/cpu.max")
        power = linux_power()
    else:
        raise RuntimeError("Supported hosts are Windows, macOS and Linux")
    if power is None and info["os"] == "Linux":
        print(
            "Mains status unavailable. Verify host power before interpreting results."
        )
    elif power != "Online":
        raise RuntimeError(f"Run on AC power (reported {power})")
    info["power_line"] = power


def build(info):
    target = probe.TARGET / info["profile"]
    triple = next(
        x.split()[1] for x in info["rustc"].splitlines() if x.startswith("host:")
    )
    args = [
        "cargo",
        "build",
        "--manifest-path",
        "benchmarks/Cargo.toml",
        "--release",
        "--bin",
        "cp-cpu",
        "--locked",
        *(["--no-default-features"] if info["profile"] == "portable" else []),
        "--features",
        "fft",
        "--target",
        triple,
        "--target-dir",
        str(target),
        "--message-format",
        "json",
    ]
    info["cargo_flags"] = args[2:-4]
    env = dict(
        os.environ, CARGO_PROFILE_RELEASE_STRIP="none", CARGO_ENCODED_RUSTFLAGS=""
    )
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
    subprocess.run(
        ["rustc", *flags, "benchmarks/cpu/z_groups.rs", "-o", exe], check=True
    )
    info["sha256"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (exe, Path(__file__), Path(__file__).with_suffix(".rs"))
    }
    return exe


def summarize(out):
    groups, hashes = {}, {}
    keys = ["n", "width", "mode", "layout", "direction", "method"]
    with (out / "raw.csv").open() as f:
        for r in csv.DictReader(f):
            key = tuple(r[k] for k in keys)
            n, w, mode, _layout, direction, _method = key
            tag = (n, w, "transfer" if mode == "transfer" else "transform", direction)
            if (
                hashes.setdefault(tag, r["hash"]) != r["hash"]
                or not 0 <= float(r["error"]) < 2e-5
                or int(r["diff"])
                or int(r["allocs"])
                or int(r["ns"]) <= 0
            ):
                raise ValueError(f"Invalid observation for {key}")
            groups.setdefault(key, []).append(r)
    expected = {
        (str(n), str(w), mode, layout, direction, str(method))
        for n, w in [
            (512, 4099),
            (512, 2047),
            (512, 2048),
            (512, 2049),
            (256, 4099),
            (1024, 4099),
            (512, 4608),
        ]
        for mode, layout in (
            [("xyz", "dense")]
            if w == 4608
            else [
                ("full", "dense"),
                ("full", "planes"),
                ("transfer", "dense"),
                ("transfer", "planes"),
                ("fft", "packed"),
            ]
        )
        for direction in ("forward", "inverse")
        for method in (0, 4, 8, 16)
    }
    if groups.keys() != expected:
        raise ValueError("Incomplete or unexpected FFT group matrix")
    times = {}
    for key, rows in groups.items():
        if [(int(r["launch"]), int(r["visit"]), int(r["order"])) for r in rows] != [
            (i, j, ((0, 4, 8, 16).index(int(key[-1])) - i - j) % 4)
            for i in range(4)
            for j in range(9)
        ]:
            raise ValueError(f"Missing or misordered observations for {key}")
        times[key] = [
            median(int(r["ns"]) for r in rows[i + 2 : i + 9]) for i in range(0, 36, 9)
        ]
    result = []
    for key, rows in groups.items():
        ns = times[key]
        ratios = [a / b for a, b in zip(times[key[:-1] + ("0",)], ns)]
        row = dict(zip(keys, key))
        row.update(
            {k: rows[0][k] for k in ("g", "extra", "active", "reserved", "hash")}
        )
        samples = int(row["n"]) * int(row["width"])
        if row["mode"] == "xyz":
            samples = 512 * 512 * 16
        row.update(
            ms=median(ns) / 1e6,
            min_ms=min(ns) / 1e6,
            max_ms=max(ns) / 1e6,
            speedup=median(ratios),
            min_ratio=min(ratios),
            max_ratio=max(ratios),
            Msamples_s=samples * 1000 / median(ns),
            max_error=max(float(r["error"]) for r in rows),
        )
        result.append(row)
    probe.write_rows(out / "summary.csv", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", metavar="CPU", help="short CPU label, e.g. epyc7643")
    args = parser.parse_args()
    info = probe.host()
    info["start"] = probe.now().isoformat()
    configure_host(info)
    label = args.store or (
        "4800hs"
        if "4800HS" in (info.get("model") or "")
        else info["arch"].replace("_", "-")
    )
    out = probe.stored_path(
        label + "-groups", info, probe.now().strftime("%Y%m%dT%H%M%SZ")
    )
    out.mkdir(parents=True)
    print(out, flush=True)
    exe = build(info)
    info["runs"] = []
    with (out / "raw.csv").open("w") as f:
        print(
            "launch,n,width,mode,layout,direction,visit,order,method,g,extra,active,reserved,ns,allocs,hash,error,diff",
            file=f,
            flush=True,
        )
        for launch in range(4):
            info["runs"].append({"launch": launch, "start": probe.now().isoformat()})
            (out / "host.json").write_text(json.dumps(info, indent=2) + "\n")
            subprocess.run([exe, str(launch)], stdout=f, check=True)
            info["runs"][-1]["end"] = probe.now().isoformat()
    (out / "host.json").write_text(json.dumps(info, indent=2) + "\n")
    summarize(out)
    probe.sharing_instructions(out, info)


if __name__ == "__main__":
    main()
