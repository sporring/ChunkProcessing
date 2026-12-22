"""Build the two local numerical candidates on Apple Silicon. No upload step."""

import hashlib
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import tomllib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BUILD = ROOT / "build/packages"
LIB = "libchunkprocessing_ffi.dylib"
VERSION = tomllib.loads((ROOT / "crates/chunkprocessing/Cargo.toml").read_text())[
    "package"
]["version"]


def run(*args, cwd=ROOT, **env):
    subprocess.run(args, cwd=cwd, check=True, env={**os.environ, **env})


def output(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def stage_native(stage):
    target = BUILD / "target"
    # Avoid embedding this developer's paths in diagnostics or enabling native-only ISA flags.
    cargo = Path(os.environ.get("CARGO_HOME", Path.home() / ".cargo")).resolve()
    flags = [f"--remap-path-prefix={ROOT}=/src", f"--remap-path-prefix={cargo}=/cargo"]

    run(
        "cargo",
        "build",
        "--release",
        "--locked",
        "-p",
        "chunkprocessing-ffi",
        "--target-dir",
        target,
        CARGO_ENCODED_RUSTFLAGS="\x1f".join(flags),
        MACOSX_DEPLOYMENT_TARGET="11.0",
    )
    lib = stage / "chunkprocessing" / LIB
    shutil.copyfile(target / "release" / LIB, lib)
    if output("lipo", "-archs", lib) != "arm64" or not re.search(
        r"\bminos 11\.0\b", output("otool", "-l", lib)
    ):
        raise ValueError(
            "Check architecture and deployment target before tagging the wheel"
        )
    run("install_name_tool", "-id", "@rpath/" + LIB, lib)
    run("codesign", "--force", "--sign", "-", lib)
    run("codesign", "--verify", "--strict", lib)
    linked = output("otool", "-L", lib).splitlines()
    if not linked[1].strip().startswith("@rpath/" + LIB + " ") or any(
        not line.strip().startswith(("/usr/lib/", "/System/Library/"))
        for line in linked[2:]
    ):
        raise ValueError(linked)
    header = ROOT / "crates/chunkprocessing-ffi/include/chunkprocessing.h"
    declared = set(
        re.findall(r"\b(cp_\w+)\s*\(", output("clang", "-E", "-P", "-x", "c", header))
    )
    exported = {
        s[1:] for s in output("nm", "-gUj", lib).splitlines() if s.startswith("_cp_")
    }
    if not declared or declared != exported:
        raise ValueError(f"Native export mismatch: {declared ^ exported}")


def stage_files(stage):
    package = stage / "chunkprocessing"
    package.mkdir()
    shutil.copyfile(
        ROOT / "bindings/python/chunkprocessing.py", package / "__init__.py"
    )
    shutil.copy(ROOT / "bindings/python/_native.py", package)
    shutil.copy(HERE / "README.md", stage)
    shutil.copy(HERE / "wheel_setup.py", stage / "setup.py")
    shutil.copy(HERE / "wheel.toml", stage / "pyproject.toml")
    shutil.copy(ROOT / "LICENSE", stage)
    # Retain the numerical credits and full FFT licenses, excluding storage and benchmarks.
    notices = (ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
    sections = []
    for start, end in [
        ("## Morphology parameters", "# qim3d integration tests"),
        (
            "# Seeded noise and histogram fixtures",
            "# StackProcessing outer product baseline",
        ),
        ("# Optional FFT dependencies", "# Batched matrix and histogram benchmark"),
    ]:
        sections.append(notices[notices.index(start) : notices.index(end)].strip())
    (stage / "NOTICE.txt").write_text("\n\n".join(sections) + "\n", encoding="utf-8")


def source_archive(dest):
    # Use the working sources, including uncommitted changes. The extracted
    # archive can also be built without a Git checkout or neighbouring projects.
    patterns = [
        "Cargo.lock",
        "Cargo.toml",
        "LICENSE",
        "THIRD_PARTY_NOTICES.md",
        "crates/*/Cargo.toml",
        "crates/*/src/**/*.rs",
        "crates/*/include/*.h",
        "crates/*/tests/**/*.rs",
        "tests/support/*.rs",
        "tests/fixtures/*.json",
        "bindings/generate_scalar.py",
        "bindings/dotnet/*.csproj",
        "bindings/dotnet/*.cs",
        "bindings/dotnet/*.fsx",
        "bindings/python/_native.py",
        "bindings/python/chunkprocessing.py",
        "bindings/python/test_*.py",
        "distribution/*.py",
        "distribution/*.toml",
        "distribution/*.targets",
        "distribution/README.md",
        "distribution/test/**/*.py",
        "distribution/test/*.cs",
        "distribution/test/*.csproj",
        "spec/packages.md",
        "docs/PACKAGING.md",
    ]
    stem = f"chunkprocessing-{VERSION}-source"
    with zipfile.ZipFile(dest / (stem + ".zip"), "w", zipfile.ZIP_DEFLATED) as archive:
        for pattern in patterns:
            for path in sorted(ROOT.glob(pattern)):
                archive.write(path, f"{stem}/{path.relative_to(ROOT)}")


def main():
    if (sys.platform, platform.machine()) != ("darwin", "arm64"):
        sys.exit("This local package profile requires macOS arm64")
    BUILD.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=BUILD) as folder:
        stage = Path(folder)
        dest = stage / "dist"
        dest.mkdir()
        stage_files(stage)
        stage_native(stage)
        run(
            sys.executable,
            "-m",
            "pip",
            "--no-cache-dir",
            "wheel",
            "--no-build-isolation",
            "--no-deps",
            "--no-index",
            "--wheel-dir",
            dest,
            ".",
            cwd=stage,
        )
        run(
            "dotnet",
            "pack",
            "bindings/dotnet/ChunkProcessing.csproj",
            "-c",
            "Release",
            "--artifacts-path",
            stage / "managed",
            "-o",
            dest,
            f"-p:NumericalPackageDir={stage}",
            f"-p:PathMap={ROOT}=/src",
            "-p:UseSharedCompilation=false",
            "-p:NuGetAudit=false",
            "-p:EnableSourceControlManagerQueries=false",
            "--disable-build-servers",
        )
        source_archive(dest)
        files = sorted(dest.iterdir())
        if {path.name for path in files} != {
            f"chunkprocessing-{VERSION}-py3-none-macosx_11_0_arm64.whl",
            f"ChunkProcessing.{VERSION}.nupkg",
            f"chunkprocessing-{VERSION}-source.zip",
        }:
            raise ValueError("Candidate versions differ")
        sums = "".join(
            f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n"
            for path in files
        )
        (dest / "SHA256SUMS").write_text(sums, encoding="ascii")
        out = BUILD / VERSION
        out.mkdir(exist_ok=True)
        for path in dest.iterdir():
            path.replace(out / path.name)
        print(out, sums, sep="\n")


if __name__ == "__main__":
    main()
