"""Install and exercise local candidates. Run with the target Python -I."""

import argparse
import importlib
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

# With -I only the packaging tools, never bindings/python, are added to the path.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from packages import (
    HERE,
    ROOT,
    STORAGE,
    TARGETS,
    VERSION,
    asset,
    check_wheel,
    host,
    module,
    nuget,
    validate,
    wheel,
)

TEST = HERE / "test"
RID = host()
PYTHON = (sys.executable, "-I", "-B")


def incompatible_library_cases(api_revision):
    """Exercise ABI, revision and export checks in their initialization order."""
    if not isinstance(api_revision, int) or api_revision < 2:
        raise ValueError("Expected a supported positive API revision")
    old = sorted({n for n in (1, 2, 3, 4, 5, api_revision - 1) if n < api_revision})
    return [
        (99, None, "ABI 99"),
        (1, 3, "ABI 1"),
        (2, 5, "ABI 2"),
        (3, None, "cp_v1_api_revision"),
        *((3, revision, f"revision {revision}") for revision in old),
        (3, api_revision, "Missing required native export"),
        (3, api_revision + 1, "Missing required native export"),
    ]


def verify_files(feed, components, rids, *, installed=True, revision=None):
    validate(feed, revision or os.environ.get("GITHUB_SHA"))
    expected = {wheel(c, r) for c in components for r in rids}
    if expected != {f.name for f in feed.glob("*.whl")}:
        raise ValueError("Unexpected wheel set")
    if {nuget(c) for c in components} != {f.name for f in feed.glob("*.nupkg")}:
        raise ValueError("Unexpected NuGet package set")
    for c in components:
        with zipfile.ZipFile(feed / nuget(c)) as net:
            if c == "core":
                net.getinfo("lib/net10.0/ChunkProcessing.xml")
            elif any(n.endswith("ChunkProcessing.dll") for n in net.namelist()):
                raise ValueError("Duplicate managed library")
            for rid in rids:
                lib = asset(c, rid)
                with zipfile.ZipFile(feed / wheel(c, rid)) as py:
                    data = check_wheel(py, c, rid)
                    if net.read(f"runtimes/{rid}/native/{lib}") != data:
                        raise ValueError(f"Native builds differ for {c} {rid}")
                    for name in ("NOTICE.txt", "LICENSE"):
                        (entry,) = [
                            x
                            for x in py.namelist()
                            if x.endswith(".dist-info/licenses/" + name)
                        ]
                        if not net.read(name) or py.read(entry) != net.read(name):
                            raise ValueError(f"Check {name}")
                    if installed and rid == RID:
                        folder = (
                            Path(importlib.import_module(module(c)).__file__)
                            .resolve()
                            .parent
                        )
                        if not folder.is_relative_to(Path(sys.prefix).resolve()):
                            raise ValueError(
                                f"Unexpected installation location: {folder}"
                            )
                        for name in (
                            "__init__.py",
                            "_asset.py",
                            lib,
                            *(["_native.py"] if c == "core" else []),
                        ):
                            if (folder / name).read_bytes() != py.read(
                                f"{module(c)}/{name}"
                            ):
                                raise ValueError(
                                    f"Installed file differs from wheel: {name}"
                                )


def run(*cmd, cwd, **extra):
    env = os.environ.copy()
    for name in (
        "PYTHONPATH",
        "DYLD_LIBRARY_PATH",
        "DOTNET_ADDITIONAL_DEPS",
        "CHUNKPROCESSING_LIB",
        *(f"CHUNKPROCESSING_{c.upper()}_LIB" for c in STORAGE),
    ):
        env.pop(name, None)
    subprocess.run(cmd, check=True, cwd=cwd, env={**env, **extra})


def check_python(feed, work, storage):
    run(*PYTHON, TEST / "installed.py", cwd=work)
    run(
        *PYTHON, TEST / "failure.py", cwd=work, CHUNKPROCESSING_LIB=str(work / "absent")
    )
    for test in sorted((ROOT / "bindings/python").glob("test_*.py")):
        run(*PYTHON, TEST / "binding_suite.py", test, cwd=work)
    if storage:
        for c in STORAGE:
            site = work / c
            run(
                *PYTHON,
                "-m",
                "pip",
                "--no-cache-dir",
                "install",
                "--no-index",
                "--no-deps",
                "--target",
                site,
                feed / wheel(c, RID),
                cwd=work,
            )
            run(*PYTHON, TEST / "storage.py", site, c, cwd=work)
            run(
                *PYTHON,
                TEST / "storage.py",
                site,
                c,
                cwd=work,
                **{f"CHUNKPROCESSING_{c.upper()}_LIB": str(work / "absent")},
            )


def managed(feed, work, formats):
    project = work / ("probe-" + formats)
    project.mkdir()
    for name in ("Probe.csproj", "Program.cs"):
        shutil.copy(TEST / name, project)

    def dotnet(*args):
        if args[0] in ("restore", "build", "publish"):
            args = (*args, f"-p:CandidateVersion={VERSION}")
        run("dotnet", *args, cwd=project, NUGET_PACKAGES=str(work / "nuget"))

    select = f"-p:Formats={formats}"
    dotnet("restore", select, "--source", feed, "-p:NuGetAudit=false")
    dotnet(
        "build",
        select,
        "-c",
        "Release",
        "--no-restore",
        "-p:UseSharedCompilation=false",
        "--disable-build-servers",
    )
    dotnet("bin/Release/net10.0/Probe.dll", formats)
    dotnet(
        "publish",
        select,
        "-c",
        "Release",
        "--no-restore",
        "--no-build",
        "-o",
        "publish",
    )
    moved = project / "relocated"
    (project / "publish").rename(moved)
    dotnet(moved / "Probe.dll", formats)

    # FSI resolves native libraries next to its referenced assembly.
    fsi = project / "fsi"
    fsi.mkdir()
    dll = fsi / "ChunkProcessing.dll"
    shutil.copy(moved / dll.name, dll)
    directory = moved / "runtimes" / RID / "native"
    for c in ("core", *STORAGE):
        path = directory / asset(c, RID)
        if c in ("core", formats) or formats == "all":
            with zipfile.ZipFile(feed / nuget(c)) as package:
                if path.read_bytes() != package.read(
                    f"runtimes/{RID}/native/{path.name}"
                ):
                    raise ValueError(f"Published {c} differs")
            if RID.startswith("osx"):
                run("codesign", "--verify", "--strict", path, cwd=project)
            shutil.copy(path, fsi)
        elif path.exists():
            raise ValueError(f"Unrequested {c} library")
    if formats == "core":
        for script in sorted((ROOT / "bindings/dotnet").glob("*.fsx")):
            if script.name not in ("check.fsx", "stream.fsx"):
                dotnet("fsi", f"--reference:{dll}", "--exec", script)
        path = directory / asset("core", RID)
        path.rename(project / "withheld")
        dotnet(moved / "Probe.dll", "--missing")
        stub = project / "wrong.c"
        flags = ["-dynamiclib"] if RID.startswith("osx") else ["-shared"]
        if RID == "win-x64":
            flags += ["-nostdlib", "-fuse-ld=lld", "-Wl,/noentry"]
        # Fresh processes prevent a previously resolved P/Invoke or CDLL
        # from hiding an incompatible replacement at the same path.
        api_revision = importlib.import_module("chunkprocessing").API_REVISION
        for abi, revision, reason in incompatible_library_cases(api_revision):
            code = (
                "#ifdef _WIN32\n#define API __declspec(dllexport)\n"
                "#else\n#define API\n#endif\n"
                f"API unsigned cp_v1_abi(void) {{return {abi};}}\n"
            )
            if revision is not None:
                code += f"API unsigned cp_v1_api_revision(void) {{return {revision};}}\n"
            stub.write_text(code, encoding="utf-8")
            run("clang", *flags, stub, "-o", path, cwd=project)
            dotnet(moved / "Probe.dll", "--missing", reason)
            run(*PYTHON, TEST / "failure.py", reason, cwd=project, CHUNKPROCESSING_LIB=str(path))
    if formats == "all":
        for c in STORAGE:
            script = ROOT / c / "tests/accept.py"
            if c == "tiff":
                run(*PYTHON, script, "-v", cwd=project, CP_TIFF_NET=str(dll))
            else:
                run(*PYTHON, script, dll, cwd=project)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("feed", type=Path)
    parser.add_argument("--storage", action="store_true")
    parser.add_argument(
        "--combined", action="store_true", help="Require all four targets"
    )
    args = parser.parse_args()
    feed = args.feed.resolve()
    components = ("core", *STORAGE) if args.storage else ("core",)
    verify_files(feed, components, TARGETS if args.combined else [RID])
    with tempfile.TemporaryDirectory() as tmp:
        check_python(feed, Path(tmp), args.storage)
        for selection in components:
            managed(feed, Path(tmp), selection)
        if args.storage:
            managed(feed, Path(tmp), "all")
    print("Installed package checks passed on", RID)
