"""Build independent x86-64 libraries without feature unification."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WORK = ROOT / "target/intel-filters"
EXE = "measure.exe" if sys.platform == "win32" else "measure"
PROFILES = {
    "shipping": [],
    "fma": ["-Ctarget-feature=+avx,+fma"],
    "avx2": ["-Ctarget-feature=+avx,+avx2,-fma"],
    "both": ["-Ctarget-feature=+avx,+avx2,+fma"],
    "native": ["-Ctarget-cpu=native"],
    "portable": [],
}


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def command(*args):
    print(*args, flush=True)
    subprocess.run(args, cwd=ROOT, check=True)


def build():
    for name, flags in PROFILES.items():
        target = WORK / name
        common = ["--manifest-path", "benchmarks/Cargo.toml", "--release", "--locked",
                  "--target-dir", target]
        if name == "portable":
            command("cargo", "build", *common, "--no-default-features", "--bin", "cp-maximum")
        else:
            command("cargo", "rustc", *common, "-p", "chunkprocessing", "--lib",
                    "--", "-Cmetadata=study_" + name, *flags)


def link(here=HERE, work=WORK):
    work.mkdir(parents=True, exist_ok=True)
    externs = []
    deps = set()
    hashes = {}
    for name, flags in PROFILES.items():
        release = WORK / name / "release"
        library, = release.rglob("libchunkprocessing-*.rlib")
        paths = {"-Ldependency=" + str(p.parent) for p in release.rglob("*.rlib")}
        deps.update(paths)
        command("rustc", "--edition=2021", "-O", "--crate-type=rlib", "--crate-name", name,
                here / "kernel.rs", "--extern", f"chunkprocessing={library}",
                *sorted(paths), *flags, "--emit=link,asm", "--out-dir", work)
        wrapper = work / f"lib{name}.rlib"
        externs.extend(["--extern", f"{name}={wrapper}"])
        hashes[name] = dict(flags=flags, core=digest(library), wrapper=digest(wrapper))
    maps = [f"-Clink-arg=/MAP:{work / 'measure.map'}"] if sys.platform == "win32" else []
    command("rustc", "--edition=2021", "-O", here / "measure.rs", *externs, *sorted(deps),
            *maps, "-o", work / EXE)
    hashes["binary"] = digest(work / EXE)
    (work / "build.json").write_text(json.dumps(hashes, indent=2) + "\n")


if __name__ == "__main__":
    if "--link-only" not in sys.argv:
        build()
    if "--build-only" not in sys.argv:
        link()
