"""Intel Mac fixed convolution study. Use the planar Python from the repo root."""

import csv
import hashlib
import io
import json
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "benchmarks/layout/planar"))
import run as planar

WORK = ROOT / "target/fixed-fma"
REV = "b6d84e488023bb8a22e45076860e5c0dc35b0470"
MANIFEST = Path("benchmarks/Cargo.toml")
CORE = Path("crates/chunkprocessing/src/convolution/mod.rs")
FLAGS = ["-Ctarget-feature=+avx,+fma"]


def command(*args, cwd=ROOT):
    print(*args, flush=True)
    subprocess.run(args, cwd=cwd, check=True)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def original():
    # git archive excludes benchmarks. Restore just its manifest and lockfile.
    source = WORK / "original"
    source.mkdir(parents=True, exist_ok=True)
    archive = subprocess.check_output(["git", "archive", REV, "crates"], cwd=ROOT)
    subprocess.run(["tar", "-xf", "-"], cwd=source, input=archive, check=True)
    for path in (MANIFEST, Path("benchmarks/Cargo.lock")):
        (source / path).parent.mkdir(exist_ok=True)
        (source / path).write_bytes(
            subprocess.check_output(["git", "show", f"{REV}:{path.as_posix()}"], cwd=ROOT)
        )
    return source


def build(name):
    flags = FLAGS if name == "fma" else []
    target = WORK / name
    common = ["--manifest-path", MANIFEST, "--release", "--locked", "--target-dir", target]
    if name == "fallback":
        # Cargo disallows --no-default-features with -p on a path dependency.
        # Build a small existing binary to obtain the dispatch-free rlib.
        command("cargo", "build", *common, "--no-default-features", "--bin", "cp-maximum")
        release = target / "release"
        library, = release.rglob("libchunkprocessing-*.rlib")
        shutil.copyfile(library, release / "libchunkprocessing.rlib")
        return
    source = original() if name in ("base", "fma") else ROOT
    command(
        "cargo", "rustc", *common, "-p", "chunkprocessing", "--lib", "--",
        "--emit=asm", f"-Cmetadata={name}", *flags, cwd=source,
    )


def link(name):
    release = WORK / name / "release"
    flags = FLAGS if name == "fma" else []
    deps = sorted({str(p.parent) for p in release.rglob("*.rlib")})
    paths = ["-Ldependency=" + p for p in deps]
    wrapper = WORK / f"lib{name}.rlib"
    command(
        "rustc", "--edition=2021", "-O", "--crate-type=rlib", "--crate-name", name,
        HERE / "kernel.rs", "--extern", f"chunkprocessing={release}/libchunkprocessing.rlib",
        *paths, *flags, "--emit=link,asm", "--out-dir", WORK,
    )
    return wrapper, paths


def inputs():
    visits = next((ROOT / "benchmarks/results/cpu").glob(
        "macos-i5-5287u-planar-cbe7f7f/*/visits.jsonl"
    ))
    checks = {}
    for line in visits.read_text().splitlines():
        r = json.loads(line)
        if r["case"] == "conv" and r["side"] in (256, 512):
            checks[r["side"]] = r["checks"]
    for n in (256, 512):
        x, y = planar.fixtures(n)["conv"]
        x.tofile(WORK / f"{n}.in")
        y.tofile(WORK / f"{n}.out")
        for suffix, key in [("in", "input_sha256"), ("out", "output_sha256")]:
            assert digest(WORK / f"{n}.{suffix}") == checks[n][key]
    return checks


def measure(name, directory):
    base, deps = link("base")
    trial, paths = link(name)
    exe = WORK / ("pair-" + name)
    if sys.platform == "win32":
        exe = exe.with_suffix(".exe")
    command(
        "rustc", "--edition=2021", "-O", HERE / "compare.rs", "--extern", f"base={base}",
        "--extern", f"trial={trial}", *deps, *paths, "-o", exe,
    )
    checks = inputs()
    directory.mkdir(parents=True, exist_ok=False)
    info = dict(
        control=REV, trial=name, numpy=planar.np.__version__, checks=checks,
        executable=digest(exe), core=digest((WORK / "original" if name == "fma" else ROOT) / CORE),
        revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        status=subprocess.check_output(["git", "status", "--short"], text=True).splitlines(),
    )
    (directory / "build.json").write_text(json.dumps(info, indent=2) + "\n")
    groups = {}
    with (directory / "raw.csv").open("w") as out:
        for launch in range(1, 5):
            data = subprocess.check_output([exe, str(launch)], text=True, cwd=WORK)
            out.write(data if launch == 1 else data.split("\n", 1)[1])
            for row in csv.DictReader(io.StringIO(data)):
                if row["phase"] == "sample":
                    key = (row["case"], row["w"], launch)
                    pair = groups.setdefault(key, {"base": [], "trial": []})
                    pair[row["profile"]].append(int(row["elapsed_ns"]) / int(row["calls"]))
    assert len(groups) == 20
    with (directory / "launches.csv").open("w") as f:
        print("case,width,launch,base_ns,trial_ns,speedup", file=f)
        for key, pair in groups.items():
            assert all(len(v) == 7 for v in pair.values())
            b, t = map(median, pair.values())
            print(*key, round(b, 2), round(t, 2), round(b / t, 3), sep=",", file=f)
    print((directory / "launches.csv").read_text())


if __name__ == "__main__":
    name, folder = sys.argv[1:]
    assert name in ("fma", "dispatch", "fallback")
    if name == "fma":
        build("base")
    build(name)
    measure(name, Path(folder))
