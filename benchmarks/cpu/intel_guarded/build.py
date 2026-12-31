"""Build separate core and caller crates so the driver never enables FMA globally."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WORK = ROOT / "target/intel-guarded"
EXE = WORK / ("measure.exe" if sys.platform == "win32" else "measure")
BASE = "092ab2d95eb505e00aa14c81ae2ef340aa85f2cc"
PROFILES = ["shipping", "guarded", "portable"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def command(*args):
    print(*args, flush=True)
    subprocess.run(args, cwd=ROOT, check=True)


def build(name):
    target = WORK / name
    src = ROOT
    if name == "shipping":
        src = WORK / BASE
        src.mkdir(parents=True, exist_ok=True)
        archive = WORK / "base.tar"
        command("git", "archive", "-o", archive, BASE, "crates")
        command("tar", "-xf", archive, "-C", src)
        (src / "benchmarks").mkdir(exist_ok=True)
        for file in ("Cargo.toml", "Cargo.lock"):
            (src / "benchmarks" / file).write_bytes(subprocess.check_output(
                ["git", "show", f"{BASE}:benchmarks/{file}"], cwd=ROOT))
    common = ["--manifest-path", src / "benchmarks/Cargo.toml", "--release", "--locked",
              "--target-dir", target]
    if name == "portable":
        command("cargo", "build", *common, "--no-default-features", "--bin", "cp-maximum")
    else:
        command("cargo", "rustc", *common, "-p", "chunkprocessing", "--lib",
                "--", "-Cmetadata=study_" + name)
    lib, = target.rglob("libchunkprocessing-*.rlib")
    command("rustc", "--edition=2021", "-O", "--crate-type=rlib", "--crate-name", name,
            HERE / "kernel.rs", "--extern", f"chunkprocessing={lib}",
            *dependencies(target), "--emit=link,asm", "--out-dir", WORK)


def dependencies(folder):
    return sorted({"-Ldependency=" + str(p.parent) for p in folder.rglob("*.rlib")})


def link():
    hashes = {}
    args = []
    for name in PROFILES:
        lib, = (WORK / name).rglob("libchunkprocessing-*.rlib")
        wrapper = WORK / f"lib{name}.rlib"
        args.extend(["--extern", f"{name}={wrapper}", *dependencies(WORK / name)])
        hashes[name] = dict(core=digest(lib), wrapper=digest(wrapper))
    if sys.platform == "win32":
        args.append(f"-Clink-arg=/MAP:{WORK / 'measure.map'}")
    command("rustc", "--edition=2021", "-O", HERE / "measure.rs", *args, "-o", EXE)
    hashes["binary"] = digest(EXE)
    hashes["baseline"] = BASE
    (WORK / "build.json").write_text(json.dumps(hashes, indent=2) + "\n")


if __name__ == "__main__":
    WORK.mkdir(exist_ok=True, parents=True)
    for action in sys.argv[1:] or [*PROFILES, "link"]:
        if action == "link":
            link()
        else:
            assert action in PROFILES
            build(action)
