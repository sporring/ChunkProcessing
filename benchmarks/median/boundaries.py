"""Run paired median sweeps on macOS or Linux. See BOUNDARIES.md."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import re
from statistics import median
import subprocess
import time


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(binary, args):
    child = subprocess.Popen([binary, *args], stdout=subprocess.PIPE, text=True)
    with child.stdout as stream:
        lines = list(csv.reader(stream))
    _, status, usage = os.wait4(child.pid, 0)
    child.returncode = os.waitstatus_to_exitcode(status)
    if child.returncode or not lines:
        raise RuntimeError(f"Failed {child.args}")
    rss = usage.ru_maxrss * (1 if platform.system() == "Darwin" else 1024)
    return lines, rss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--pairs", type=int, default=5)
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--inputs", nargs="+", default=["uniform", "ramp", "repeated"])
    parser.add_argument("--paths", nargs="+", default=None)
    parser.add_argument("--full", action="store_true")
    method = parser.add_mutually_exclusive_group()
    method.add_argument("--wide", choices=("sparse","pivot"),
                        help="compare wide-integer selection with a benchmark-only method")
    method.add_argument("--scratch", action="store_true",
                        help="compare integer selection and specialized paths on the candidate alone")
    a = parser.parse_args()
    if a.pairs < 1 or a.size < 2:
        parser.error("Use positive pairs and a width of at least two")
    bins = [a.baseline.resolve(), a.candidate.resolve()]
    if a.scratch:
        a.paths = a.paths or ["u8", "u16"]
        if set(a.paths) - {"u8", "u16"}:
            parser.error("--scratch supports u8 and u16")
        bins[0] = bins[1]
    if a.wide:
        a.paths = a.paths or ["u32", "u64"]
        if (set(a.paths) - {"u32", "u64"} or a.full or
                set(a.inputs) - {"uniform", "ramp", "repeated"}):
            parser.error("--wide supports synthetic inputs and central u32/u64 only")
        bins[0] = bins[1]
    a.paths = a.paths or ["u16", "f32", "min", "flat", "f64"]
    a.out.mkdir(parents=True)
    meta = dict(command=vars(a), host=platform.platform(), cpu=platform.machine(),
                time=time.time(), binaries={str(p): digest(p) for p in bins},
                inputs={p: digest(Path(p)) for p in a.inputs if Path(p).is_file()})
    if platform.system() == "Darwin":
        meta["power"] = subprocess.check_output(["pmset", "-g", "custom"], text=True)
    meta["rustc"] = subprocess.check_output(["rustc", "-vV"], text=True)
    (a.out / "host.json").write_text(json.dumps(meta, default=str, indent=2))
    with (a.out / "raw.csv").open("x") as raw, (a.out / "summary.csv").open("x") as summary, (a.out / "power.log").open("x") as log:
        columns = ["input", "path", "width", "radius", "boundary", "z", "scratch_bytes", "digest"]
        observations, table = csv.writer(raw), csv.writer(summary)
        observations.writerow(["timestamp", "pair", "position", "build", "rss_bytes",
                               *columns, "cold_ns", *(f"warm{i}_ns" for i in range(5))])
        table.writerow([*columns, "after_scratch_bytes", "before_ns", "after_ns", "paired_ratio", "wins"])
        for path in a.paths:
            for pattern in a.inputs:
                if path == "flat" and Path(pattern).is_file():
                    print("Skipping 7-plane input for flat case",pattern)
                    continue
                scratch = {}
                times = {}
                reference = None
                for pair in range(a.pairs):
                    for position, version in enumerate([pair % 2, 1 - pair % 2]):
                        stamp = time.time()
                        if platform.system() == "Darwin":
                            power = subprocess.check_output(["pmset", "-g", "batt"], text=True)
                            settings = subprocess.check_output(["pmset", "-g", "custom"], text=True)
                            print(stamp, power, settings, file=log, flush=True)
                            ac = settings.partition("AC Power:")[2].partition("Battery Power:")[0]
                            if "AC Power" not in power or re.search(r"lowpowermode\s+1", ac):
                                raise RuntimeError("Require AC power with Low Power Mode off")
                        method = f"min-{path}" if a.scratch and version == 0 else path
                        if a.wide and version == 1:
                            method = f"{a.wide}-{path}"
                        args = [method, pattern, str(a.size)] + (["full"] if a.full else [])
                        rows, rss = run(bins[version], args)
                        for row in rows:
                            observations.writerow([stamp, pair, position, version, rss, pattern, *row])
                        raw.flush()
                        keys = [(path, *row[1:5], row[6]) for row in rows]
                        if not keys or len(set(keys)) != len(keys):
                            raise ValueError(f"Missing or duplicate cases for {args}")
                        if reference is not None and keys != reference:
                            raise ValueError(f"Cases or output differ for {args}")
                        reference = keys
                        for key, row in zip(keys, rows):
                            if scratch.setdefault((key, version), row[5]) != row[5]:
                                raise ValueError("Scratch changed across launches")
                            times.setdefault(key, ([], []))[version].append(median(map(int, row[8:])))
                ratios = []
                for key, (old, new) in times.items():
                    r = [y / x for x, y in zip(old, new)]
                    before, after = scratch[key, 0], scratch[key, 1]
                    if not (a.scratch or a.wide) and before != after:
                        raise ValueError(f"Scratch mismatch for {key}")
                    table.writerow([pattern, *key[:-1], before, key[-1], after,
                                    median(old), median(new), median(r), sum(t < 1 for t in r)])
                    ratios.append(median(r))
                summary.flush()
                print(path, pattern, "min/median/max candidate over baseline",
                      *(round(x, 3) for x in (min(ratios), median(ratios), max(ratios))), flush=True)


if __name__ == "__main__":
    main()
