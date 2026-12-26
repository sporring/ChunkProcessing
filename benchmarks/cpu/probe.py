"""Build and compare portable and host-specific single-threaded CPU probes."""

import argparse
import csv
import datetime as dt
import io
import json
import os
from pathlib import Path
import platform
import shutil
from statistics import median
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "target" / "cpu-probe"
KEY = ("case", "depth", "height", "width", "scratch_bytes")


def summarize(rows, launches, samples, compare):
    """Match complete batches first. Each process contributes one median."""
    cases = {}
    profiles = ["portable", "native"] if compare else ["portable"]
    expected = {(p, i) for p in profiles for i in range(1, launches + 1)}
    for row in rows:
        key = tuple(row[k] for k in KEY)
        if row["allocations"] or row["elapsed_ns"] <= 0 or row["calls"] <= 0:
            raise ValueError(f"Allocation or invalid timing for {key}")
        cases.setdefault(key, {}).setdefault(
            (row["profile"], row["launch"]), []
        ).append(row)
    if not cases:
        raise ValueError("No measurements")
    result = []
    for key, groups in cases.items():
        if set(groups) != expected:
            raise ValueError(f"Missing or extra process for {key}")
        fingerprints = {r["fingerprint"] for group in groups.values() for r in group}
        if len(fingerprints) != 1:
            raise ValueError(f"Result mismatch for {key}")
        summary = dict(zip(KEY, key), fingerprint=fingerprints.pop())
        times = {}
        for profile in profiles:
            values = []
            for i in range(1, launches + 1):
                group = groups[profile, i]
                if [r["phase"] for r in group] != ["first", "warmup"] + [
                    "sample"
                ] * samples:
                    raise ValueError(f"Incomplete timings for {key}")
                values.append(median(r["elapsed_ns"] / r["calls"] for r in group[2:]))
            times[profile] = values
            summary[profile + "_ns"] = median(values)
            summary[profile + "_min_ns"] = min(values)
            summary[profile + "_max_ns"] = max(values)
            pixels = summary["depth"] * summary["height"] * summary["width"]
            summary[profile + "_mpix_s"] = 1000 * pixels / median(values)
        if compare:
            summary["speedup"] = median(
                a / b for a, b in zip(times["portable"], times["native"])
            )
        result.append(summary)
    return result


def command(*args, optional=False):
    try:
        return subprocess.check_output(
            args,
            cwd=ROOT,
            text=True,
            errors="replace",
            timeout=15,
            stderr=subprocess.DEVNULL if optional else None,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        if optional:
            return None
        raise


def facts(*args):
    return command(*args, optional=True)


def host():
    status = facts(
        "git", "status", "--porcelain", "--", "crates/chunkprocessing", "benchmarks"
    )
    info = dict(
        os=platform.system(),
        release=platform.release(),
        arch=platform.machine(),
        logical_cpus=os.cpu_count(),
        rustc=command("rustc", "-vV"),
        cargo=command("cargo", "--version"),
        python=platform.python_version(),
        revision=facts("git", "rev-parse", "HEAD"),
        dirty=bool(status) if status is not None else None,
    )
    if sys.platform == "darwin":
        info.update(
            model=facts("sysctl", "-n", "machdep.cpu.brand_string"),
            hardware=facts("sysctl", "-n", "hw.model"),
            macos=platform.mac_ver()[0],
            memory_bytes=facts("sysctl", "-n", "hw.memsize"),
            translated=facts("sysctl", "-n", "sysctl.proc_translated"),
            power=(facts("pmset", "-g", "batt") or "").partition("\n")[0] or None,
        )
    elif sys.platform == "win32":
        info.update(
            model=facts(
                "powershell.exe",
                "-NoProfile",
                "-Command",
                "Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors | ConvertTo-Json -Compress",
            )
            or os.environ.get("PROCESSOR_IDENTIFIER"),
            memory_bytes=facts(
                "powershell.exe",
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory",
            ),
            power=facts("powercfg", "/getactivescheme"),
        )
    else:
        info.update(
            model=facts("lscpu") or platform.processor(),
            governor=facts(
                "cat", "/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"
            ),
            memory=facts("grep", "^MemTotal", "/proc/meminfo"),
        )
    return info


def build(name, triple):
    tuning = [] if name == "portable" else ["-Ctarget-cpu=native"]
    env = dict(
        os.environ,
        CARGO_PROFILE_RELEASE_STRIP="none",
        CARGO_ENCODED_RUSTFLAGS="\x1f".join(tuning),
    )
    target = TARGET / name
    subprocess.run(
        [
            "cargo",
            "build",
            "--manifest-path",
            "benchmarks/Cargo.toml",
            "--release",
            "--bin",
            "cp-cpu",
            "--locked",
            "--target",
            triple,
            "--target-dir",
            str(target),
        ],
        cwd=ROOT,
        env=env,
        check=True,
    )
    exe = target / triple / "release" / ("cp-cpu.exe" if os.name == "nt" else "cp-cpu")
    features = {}
    for line in command(exe, "--features").splitlines():
        key, enabled, detected = line.split()
        features[key] = dict(compiled=enabled == "true", detected=detected == "true")
    return exe, dict(
        flags=tuning,
        features=features,
        cfg=command(
            "rustc", "--print", "cfg", "--target", triple, *tuning
        ).splitlines(),
    )


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def now():
    return dt.datetime.now(dt.timezone.utc)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new results directory")
    parser.add_argument("--quick", action="store_true", help="smoke test only")
    parser.add_argument(
        "--portable-only", action="store_true", help="skip local CPU tuning"
    )
    args = parser.parse_args()
    if sys.version_info < (3, 10):
        parser.error("Use Python 3.10 or later")
    for tool in ("cargo", "rustc"):
        if not shutil.which(tool):
            parser.error(f"Install the stable Rust toolchain and put {tool} on PATH")
    start = now()
    out = args.out or TARGET / "results" / start.strftime("%Y%m%dT%H%M%S%fZ")
    if out.exists():
        parser.error(f"Choose a new directory to preserve existing results in {out}")
    out.mkdir(parents=True, exist_ok=False)
    print(f"Results in {out.resolve()}", flush=True)
    info = host()
    if not info.get("model"):
        print(
            "CPU name unavailable. Include the model when sharing results.",
            file=sys.stderr,
        )
    triple = next(
        s.split()[1] for s in info["rustc"].splitlines() if s.startswith("host:")
    )
    profiles = ["portable"] if args.portable_only else ["portable", "native"]
    launches, samples = (1, 3) if args.quick else (4, 7)
    info.update(
        start=start.isoformat(),
        triple=triple,
        launches=launches,
        samples=samples,
        profiles={},
        runs=[],
    )
    executables = {}
    for name in profiles:
        executables[name], info["profiles"][name] = build(name, triple)
    rows = []
    for i in range(1, launches + 1):
        for name in profiles if i % 2 else reversed(profiles):
            print(f"Running {name} {i}/{launches}", flush=True)
            run = dict(profile=name, launch=i, start=now().isoformat())
            cmd = [executables[name]]
            if args.quick:
                cmd.append("--quick")
            data = subprocess.check_output(cmd, cwd=ROOT, text=True)
            run["end"] = now().isoformat()
            info["runs"].append(run)
            for record in csv.DictReader(io.StringIO(data)):
                row = dict(profile=name, launch=i)
                for key, val in record.items():
                    row[key] = (
                        val if key in ("case", "phase", "fingerprint") else int(val)
                    )
                rows.append(row)
    info["end"] = now().isoformat()
    (out / "host.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    if rows:
        write_rows(out / "raw.csv", rows)
    summary = summarize(rows, launches, samples, not args.portable_only)
    write_rows(out / "summary.csv", summary)
    print(f"{len(summary)} cases verified. Portable throughput in Mpix/s.")
    for row in summary:
        speed = f"  {row['speedup']:.2f}x native" if "speedup" in row else ""
        print(
            f"{row['case']:24} {row['depth']}x{row['height']}x{row['width']}  "
            f"{row['portable_mpix_s']:.1f}{speed}"
        )


if __name__ == "__main__":
    main()
