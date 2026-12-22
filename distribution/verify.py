"""Verify local candidates with the interpreter where the wheel was installed."""

import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEST = HERE / "test"
LIB = "libchunkprocessing_ffi.dylib"
ASSET = Path("runtimes/osx-arm64/native") / LIB


def verify_files(feed):
    for line in (feed / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        if hashlib.sha256((feed / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch: {name}")
    (wheel,) = feed.glob("*.whl")
    (nuget,) = feed.glob("*.nupkg")
    with zipfile.ZipFile(wheel) as py, zipfile.ZipFile(nuget) as net:
        data = py.read(f"chunkprocessing/{LIB}")
        if net.read(str(ASSET)) != data:
            raise ValueError("Native builds differ")
        for name in ("NOTICE.txt", "LICENSE"):
            (entry,) = [
                x for x in py.namelist() if x.endswith(".dist-info/licenses/" + name)
            ]
            if not net.read(name) or py.read(entry) != net.read(name):
                raise ValueError(f"Check {name}")
        net.getinfo("lib/net10.0/ChunkProcessing.xml")
        for archive in (py, net):
            if any(
                "chunkprocessing_" in name.lower() and LIB not in name
                for name in archive.namelist()
            ):
                raise ValueError("Unexpected component in numerical package")
        import chunkprocessing as cp

        package = Path(cp.__file__).parent
        for name in ("__init__.py", "_native.py", LIB):
            if (package / name).read_bytes() != py.read("chunkprocessing/" + name):
                raise ValueError(f"Installed file does not match wheel: {name}")
    return data


def verify(feed, work):
    env = os.environ.copy()
    for key in (
        "PYTHONPATH",
        "CHUNKPROCESSING_LIB",
        "DYLD_LIBRARY_PATH",
        "DOTNET_ADDITIONAL_DEPS",
    ):
        env.pop(key, None)
    env["NUGET_PACKAGES"] = str(work / "nuget")

    def run(*cmd, **extra):
        subprocess.run(cmd, check=True, cwd=work, env={**env, **extra})

    native = verify_files(feed)
    python = (sys.executable, "-I", "-B")
    run(*python, TEST / "installed.py")
    run(*python, TEST / "failure.py", CHUNKPROCESSING_LIB=str(work / "absent"))
    for test in sorted((HERE.parent / "bindings/python").glob("test_*.py")):
        run(*python, TEST / "binding_suite.py", test)

    # No project reference, pre-existing local package cache or additional feeds.
    for name in ("Probe.csproj", "Program.cs"):
        shutil.copy(TEST / name, work)
    run("dotnet", "restore", "--source", feed, "-p:NuGetAudit=false")
    run(
        "dotnet",
        "build",
        "-c",
        "Release",
        "--no-restore",
        "-p:UseSharedCompilation=false",
        "--disable-build-servers",
    )
    run("dotnet", "bin/Release/net10.0/Probe.dll")
    run(
        "dotnet",
        "publish",
        "-c",
        "Release",
        "--no-restore",
        "--no-build",
        "-o",
        "publish",
    )
    moved = work / "relocated"
    (work / "publish").rename(moved)
    asset = moved / ASSET
    if asset.read_bytes() != native:
        raise ValueError("Published asset differs from the wheel")
    run("codesign", "--verify", "--strict", asset)
    run("dotnet", moved / "Probe.dll")
    # FSI resolves native libraries next to its referenced assembly.
    fsi = work / "fsi"
    fsi.mkdir()
    shutil.copy(moved / "ChunkProcessing.dll", fsi)
    shutil.copy(asset, fsi)
    for script in sorted((HERE.parent / "bindings/dotnet").glob("*.fsx")):
        if script.name not in (
            "check.fsx",
            "stream.fsx",
        ):  # Those require StackProcessing.
            run(
                "dotnet",
                "fsi",
                f"--reference:{fsi / 'ChunkProcessing.dll'}",
                "--exec",
                script,
            )

    asset.rename(work / "withheld.dylib")
    run("dotnet", moved / "Probe.dll", "--missing")

    # A loadable library with a different ABI must also fail before mutation.
    stub = work / "wrong.c"
    stub.write_text("int cp_v1_abi(void) { return 99; }\n")
    run("clang", "-dynamiclib", stub, "-o", asset)
    run("dotnet", moved / "Probe.dll", "--missing")
    run(*python, TEST / "failure.py", CHUNKPROCESSING_LIB=str(asset))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        verify(Path(sys.argv[1]).resolve(), Path(tmp))
    print("Both installed numerical packages passed")
