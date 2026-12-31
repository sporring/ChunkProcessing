"""Run and verify the full direct Rust YX study on a CPU probe host."""

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import venv
from pathlib import Path

import probe

ROOT = probe.ROOT
RUNNER = ROOT / "benchmarks/layout/planar/run.py"


def interpreter(setup):
    """Reuse NumPy when available. Never install into the active environment."""
    if sys.version_info < (3, 11):  # noqa: UP036 - CPU hosts can use older Python
        raise SystemExit("Use Python 3.11 or newer.")
    if not shutil.which("cargo") or not shutil.which("rustc"):
        raise SystemExit("Install stable Rust with Cargo and the native linker.")
    check = ["-B", "-c", "import numpy"]
    if not subprocess.run(
        [sys.executable, *check], check=False, stderr=subprocess.DEVNULL
    ).returncode:
        return sys.executable
    folder = ROOT / "target/planar-python"
    exe = folder / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not exe.exists():
        if not setup:
            raise SystemExit(
                "NumPy is missing. Add --setup to install it in target/planar-python."
            )
        venv.create(folder, with_pip=True)
    if setup:
        subprocess.run(
            [exe, "-m", "pip", "install", "--only-binary=:all:", "numpy"], check=True
        )
    subprocess.run([exe, *check], check=True)
    return exe


def export(folder, destination):
    """Save small reviewable files. Full raw logs and sources stay in the local ZIP."""
    host = json.loads((folder / "host.json").read_text())
    if host["mode"] != "measurement" or host["tools"] != ["rust"]:
        raise ValueError("Expected the full Rust-only supplement")
    build = json.loads((folder / "build.json").read_text())
    metadata = {
        k: host[k] for k in ("utc", "platform", "arch", "cpu", "git", "worker_count")
    }
    metadata["dirty"] = bool(host["dirty"])
    metadata["versions"] = build["versions"]
    (metadata["binary_sha256"],) = build["sha256"].values()
    readings = [
        json.loads(line) for line in (folder / "power.jsonl").read_text().splitlines()
    ]
    # Keep power evidence without duplicating long, machine-specific pmset reports.
    with_power = [{k: v for k, v in r.items() if k != "config"} for r in readings]
    destination.mkdir(parents=True)
    (destination / "host.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (destination / "power.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in with_power)
    )
    for name in (
        "matrix.csv",
        "sweeps.csv",
        "layouts.csv",
        "traversal.csv",
        "visits.jsonl",
        "processes.jsonl",
    ):
        shutil.copyfile(folder / name, destination / name)
    # Combine the numerous short control files in a single plain-text table per study.
    for study in ("sweep", "layouts", "traversal"):
        with (destination / (study + "-raw.csv")).open("w") as stream:
            for log in sorted((folder / "logs").glob(study + "-*.txt")):
                for line in log.read_text().splitlines():
                    print(log.stem, line, sep=",", file=stream)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--store",
        metavar="CPU",
        help="also save portable results and print Git commands",
    )
    parser.add_argument(
        "--setup",
        action="store_true",
        help="allow a project-local NumPy installation if missing",
    )
    args = parser.parse_args()
    info = {
        "os": platform.system(),
        "revision": probe.facts("git", "rev-parse", "HEAD"),
        "branch": probe.facts("git", "symbolic-ref", "--short", "-q", "HEAD"),
        "dirty": bool(probe.facts("git", "status", "--short")),
    }
    if args.store:
        dest = probe.stored_path(
            args.store + "-planar", info, probe.now().strftime("%Y%m%dT%H%M%S%fZ")
        )
    exe = interpreter(args.setup)
    cmd = [exe, "-B", RUNNER, "--tool", "rust"]
    if sys.platform == "darwin":
        cmd = ["caffeinate", "-i", *cmd]
    with subprocess.Popen(cmd, cwd=ROOT, text=True, stdout=subprocess.PIPE) as proc:
        first = proc.stdout.readline().strip()
        print(first, flush=True)
        for line in proc.stdout:
            print(line, end="", flush=True)
        if proc.wait():
            raise SystemExit(proc.returncode)
    folder = Path(first)
    if folder.parent != ROOT / "target/planar-study":
        raise RuntimeError(f"Unexpected study directory {folder}")
    subprocess.run([exe, "-B", RUNNER, "--verify", folder], check=True, cwd=ROOT)
    if args.store:
        export(folder, dest)
        probe.sharing_instructions(dest, info)


if __name__ == "__main__":
    main()
