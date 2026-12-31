"""Names and integrity checks shared by the native jobs, packer and verifier."""

import hashlib
import platform
import re
import sys
from email.parser import BytesParser
from pathlib import Path

import tomllib



def python_version(version):
    """Spell Cargo/NuGet development releases in Python's canonical form."""
    return re.sub(r"-dev\.(\d+)$", r".dev\1", version)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
VERSION = tomllib.loads(
    (ROOT / "crates/chunkprocessing/Cargo.toml").read_text(encoding="utf-8")
)["package"]["version"]
PYTHON_VERSION = python_version(VERSION)
TARGETS = {
    "osx-arm64": "macosx_11_0_arm64",
    "osx-x64": "macosx_11_0_x86_64",
    "linux-x64": "manylinux_2_35_x86_64",
    "win-x64": "win_amd64",
}
STORAGE = ("tiff", "zarr", "hdf5")


def host(system=sys.platform, machine=None):
    machine = machine or platform.machine()
    rid = {
        ("darwin", "arm64"): "osx-arm64",
        ("darwin", "x86_64"): "osx-x64",
        ("win32", "amd64"): "win-x64",
        ("linux", "x86_64"): "linux-x64",
    }.get((system, machine.lower()))
    if not rid or sys.maxsize < 2**32:
        raise ValueError(f"Unsupported package host {system} {machine}")
    return rid


def module(component):
    return "chunkprocessing" + ("" if component == "core" else "_" + component)


def package(component):
    return "ChunkProcessing" + (
        "" if component == "core" else "." + component.capitalize()
    )


def asset(component, rid):
    stem = "chunkprocessing_" + ("ffi" if component == "core" else component)
    if rid == "win-x64":
        return stem + ".dll"
    return "lib" + stem + (".so" if rid == "linux-x64" else ".dylib")


def wheel(component, rid):
    return f"{module(component)}-{PYTHON_VERSION}-py3-none-{TARGETS[rid]}.whl"


def check_wheel(archive, component, rid):
    """Keep the internal tag and stand-alone native payload in sync with NuGet."""
    meta = f"{module(component)}-{PYTHON_VERSION}.dist-info/WHEEL"
    tags = BytesParser().parsebytes(archive.read(meta)).get_all("Tag")
    if tags != [f"py3-none-{TARGETS[rid]}"]:
        raise ValueError(f"Unexpected wheel platform for {component} {rid}: {tags}")
    path = f"{module(component)}/{asset(component, rid)}"
    native = [
        name
        for name in archive.namelist()
        if name.endswith((".dll", ".dylib", ".so")) or ".so." in name
    ]
    if native != [path]:
        raise ValueError(f"Unexpected native libraries in {archive.filename}: {native}")
    return archive.read(path)


def nuget(component):
    return f"{package(component)}.{VERSION}.nupkg"


def checksums(directory):
    lines = []
    # Windows Path ordering folds case. The same manifest must verify on Linux.
    for path in sorted(directory.iterdir(), key=lambda entry: entry.name):
        if path.name == "SHA256SUMS":
            continue
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Unexpected entry {path}")
        with path.open("rb") as f:
            lines.append(
                f"{hashlib.file_digest(f, 'sha256').hexdigest()}  {path.name}\n"
            )
    return "".join(lines).encode("ascii")


def write_manifest(directory, revision):
    (directory / "REVISION").write_bytes((revision + "\n").encode("ascii"))
    (directory / "SHA256SUMS").write_bytes(checksums(directory))


def validate(directory, revision=None):
    if (directory / "SHA256SUMS").read_bytes() != checksums(directory):
        raise ValueError(f"Incomplete or corrupt artifact {directory}")
    if (
        revision
        and (directory / "REVISION").read_text(encoding="ascii").strip() != revision
    ):
        raise ValueError("Artifact revision differs from checkout")


if __name__ == "__main__":
    import argparse
    import os

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("feed", type=Path)
    parser.add_argument("--rid", choices=TARGETS)
    args = parser.parse_args()
    if args.rid and args.rid != host():
        parser.error("Runner architecture mismatch")
    validate(args.feed, os.environ.get("GITHUB_SHA"))
    print("Validated", args.feed, (args.feed / "REVISION").read_text().strip())
