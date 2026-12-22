"""Build and check the native component on its actual runner."""

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from packages import ROOT, asset

BUILD = ROOT / "build/packages"
TIFF_REVISION = "39e1615f2f94d68b27ccc6f69615943907a38ee5"


def run(*args, cwd=ROOT, **env):
    subprocess.run(args, cwd=cwd, check=True, env={**os.environ, **env})


def output(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def stage_native(component, rid, package):
    target = BUILD / "target"
    if component == "tiff":
        fork = ROOT.parent / "geotiff-rust"
        if output("git", "-C", fork, "rev-parse", "HEAD") != TIFF_REVISION or output(
            "git", "--no-optional-locks", "-C", fork, "status", "--porcelain"
        ):
            raise ValueError(f"Need clean geotiff-rust {TIFF_REVISION}")
    cargo = Path(os.environ.get("CARGO_HOME", Path.home() / ".cargo")).resolve()
    flags = [f"--remap-path-prefix={ROOT}=/src", f"--remap-path-prefix={cargo}=/cargo"]
    if component == "tiff":
        flags.append(f"--remap-path-prefix={fork}=/geotiff-rust")
    if component == "core":
        args = ["-p", "chunkprocessing-ffi"]
        header = ROOT / "crates/chunkprocessing-ffi/include/chunkprocessing.h"
    else:
        args = ["--manifest-path", f"{component}/Cargo.toml"]
        header = ROOT / component / "include" / f"{component}.h"
    run(
        "cargo",
        "build",
        "--release",
        "--locked",
        *args,
        "--target-dir",
        target,
        CARGO_ENCODED_RUSTFLAGS="\x1f".join(flags),
        MACOSX_DEPLOYMENT_TARGET="11.0",
    )
    lib = package / asset(component, rid)
    shutil.copyfile(target / "release" / lib.name, lib)
    if rid.startswith("osx"):
        arch = "arm64" if rid == "osx-arm64" else "x86_64"
        if output("lipo", "-archs", lib) != arch or not re.search(
            r"\bminos 11\.0\b", output("otool", "-l", lib)
        ):
            raise ValueError("Check architecture and deployment target")
        run("install_name_tool", "-id", "@rpath/" + lib.name, lib)
        run("codesign", "--force", "--sign", "-", lib)
        run("codesign", "--verify", "--strict", lib)
        linked = output("otool", "-L", lib).splitlines()
        if not linked[1].strip().startswith("@rpath/" + lib.name + " ") or any(
            not line.strip().startswith(("/usr/lib/", "/System/Library/"))
            for line in linked[2:]
        ):
            raise ValueError(linked)

    declarations = output(
        "clang",
        "-E",
        "-P",
        "-ffreestanding",
        "-Wno-pragma-once-outside-header",
        "-x",
        "c",
        header,
    )
    names = set(re.findall(r"\b(cp_\w+)\s*\(", declarations))
    if not names:
        raise ValueError(f"No declarations in {header}")
    # Resolve each symbol in a child so even Windows releases the file before cleanup.
    run(
        sys.executable,
        "-I",
        "-c",
        "import ctypes, sys; lib = ctypes.CDLL(sys.argv[1]); [getattr(lib,n) for n in sys.argv[2:]]",
        lib,
        *sorted(names),
    )
    if rid != "win-x64":
        args = ["-gUj"] if rid.startswith("osx") else ["-D", "--defined-only"]
        exports = set(
            re.findall(r"\b_?(cp_\w+)$", output("nm", *args, lib), re.MULTILINE)
        )
        if names != exports:
            raise ValueError(f"Export mismatch: {names ^ exports}")
