"""Build on this host or assemble verified runner wheels into a local feed."""

import argparse
import csv
import os
import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

from native import BUILD, run, stage_native
from packages import (
    HERE,
    PYTHON_VERSION,
    ROOT,
    STORAGE,
    TARGETS,
    VERSION,
    asset,
    check_wheel,
    host,
    module,
    nuget,
    package,
    validate,
    wheel,
    write_manifest,
)

DESCRIPTIONS = {
    "core": "Low-level scientific image processing and FFT with caller-owned buffers",
    "tiff": "TIFF and BigTIFF page reading and writing",
    "zarr": "Local Zarr v3 storage blocks and resident arrays",
    "hdf5": "HDF5 dataset region reading and writing",
}


def notices(component):
    if component == "core":
        text = (ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
        return (
            "\n\n".join(
                text[text.index(start) : text.index(end)].strip()
                for start, end in [
                    ("## Morphology parameters", "# qim3d integration tests"),
                    (
                        "# Seeded noise and histogram fixtures",
                        "# StackProcessing outer product baseline",
                    ),
                    (
                        "# Optional FFT dependencies",
                        "# Batched matrix and histogram benchmark",
                    ),
                ]
            )
            + "\n"
        )
    # Conservative union for this component across all four targets.
    directory = ROOT / "notices"
    with (directory / "dependencies.tsv").open(encoding="utf-8") as f:
        ids = {
            int(i)
            for row in csv.DictReader(f, delimiter="\t")
            if component in row["components"].split(",")
            for i in row["text_ids"].split(",")
        }
    texts = re.split(
        r"(?m)(?=^=== \d+ ===$)",
        (directory / "licenses.txt").read_text(encoding="utf-8"),
    )
    if not ids or any(not texts[i].startswith(f"=== {i} ===") for i in ids):
        raise ValueError(f"Check dependency notice inventory for {component}")
    return "".join(texts[i] for i in [0, *sorted(ids)])


def readme(component):
    if component == "core":
        return (HERE / "README.md").read_text(encoding="utf-8")
    return (
        f"# {package(component)} {VERSION}\n\n{DESCRIPTIONS[component]}. "
        f"In Python import `{module(component)}`. The .NET add-on includes "
        "the matching numerical package as a dependency. See the "
        f"[format guide](https://github.com/sporring/ChunkProcessing/tree/main/{component}).\n\n"
        "Distributed under MPL-2.0. Keep the matching source ZIP and notices.\n"
    )


def common(stage, component):
    (stage / "LICENSE").write_bytes(
        (ROOT / "LICENSE").read_text(encoding="utf-8").encode("utf-8")
    )
    for name, text in [
        ("README.md", readme(component)),
        ("NOTICE.txt", notices(component)),
    ]:
        (stage / name).write_bytes(text.encode("utf-8"))


def repair_linux(component, original, dest):
    """Check policy before accepting a manylinux tag. Never vendor silently."""
    audit = [sys.executable, "-m", "auditwheel"]
    platform = TARGETS["linux-x64"]
    run(*audit, "show", original)
    run(
        *audit,
        "repair",
        "--only-plat",
        "--plat",
        platform,
        "--wheel-dir",
        dest,
        original,
    )
    repaired = dest / wheel(component, "linux-x64")
    if not repaired.is_file():
        raise ValueError(f"Missing audited wheel {repaired.name}")
    with zipfile.ZipFile(original) as before, zipfile.ZipFile(repaired) as after:
        native = check_wheel(after, component, "linux-x64")
        path = f"{module(component)}/{asset(component, 'linux-x64')}"
        if native != before.read(path):
            raise ValueError(
                "Audit changed the native payload. Review build dependencies."
            )
    run(*audit, "show", repaired)


def build_wheel(stage, dest, component, rid):
    stage.mkdir()
    common(stage, component)
    name = module(component)
    folder = stage / name
    folder.mkdir()
    stage_native(component, rid, folder)
    bindings = ROOT / "bindings/python"
    shutil.copyfile(bindings / (name + ".py"), folder / "__init__.py")
    if component == "core":
        shutil.copy(bindings / "_native.py", folder)
    (folder / "_asset.py").write_text(
        f'from pathlib import Path\nLIBRARY = str(Path(__file__).with_name("{asset(component, rid)}"))\n',
        encoding="utf-8",
    )
    setup = (HERE / "wheel_setup.py").read_text(encoding="utf-8")
    # Keep unaudited Linux binaries out of the candidate directory.
    platform = "linux_x86_64" if rid == "linux-x64" else TARGETS[rid]
    output = stage / "raw" if rid == "linux-x64" else dest
    (stage / "setup.py").write_text(
        setup.replace("@PLATFORM@", platform), encoding="utf-8"
    )
    project = (
        (HERE / "wheel.toml")
        .read_text(encoding="utf-8")
        .format(
            name=name.replace("_", "-"),
            module=name,
            description=DESCRIPTIONS[component],
            asset=asset(component, rid),
        )
    )
    if component == "core":
        project += "\n[project.optional-dependencies]\n" + "".join(
            f'{fmt} = ["chunkprocessing-{fmt}=={PYTHON_VERSION}"]\n' for fmt in STORAGE
        )
    (stage / "pyproject.toml").write_text(project, encoding="utf-8")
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
        output,
        ".",
        cwd=stage,
    )
    if rid == "linux-x64":
        repair_linux(
            component, output / f"{name}-{PYTHON_VERSION}-py3-none-{platform}.whl", dest
        )
    if not (dest / wheel(component, rid)).is_file():
        raise ValueError(f"Unexpected wheel for {component} {rid}")


def pack(stage, dest, component, rids):
    stage.mkdir()
    common(stage, component)
    for rid in rids:
        name = asset(component, rid)
        directory = stage / "runtimes" / rid / "native"
        directory.mkdir(parents=True)
        with zipfile.ZipFile(dest / wheel(component, rid)) as whl:
            data = check_wheel(whl, component, rid)
            (directory / name).write_bytes(data)
            for filename in ("NOTICE.txt", "LICENSE"):
                entry = f"{module(component)}-{PYTHON_VERSION}.dist-info/licenses/{filename}"
                if whl.read(entry) != (stage / filename).read_bytes():
                    raise ValueError(f"Different {filename} on {rid}")
    options = []
    if component != "core":
        # A runtime-only package. The exact dependency supplies the only managed assembly.
        (stage / "_._").touch()  # NuGet marker for a runtime-only framework group.
        spec = stage / "addon.nuspec"
        template = (HERE / "addon.nuspec").read_text(encoding="utf-8")
        spec.write_text(
            template.format(
                id=package(component),
                version=VERSION,
                description=DESCRIPTIONS[component],
            ),
            encoding="utf-8",
        )
        options = ["--no-build", f"-p:NuspecFile={spec}", f"-p:NuspecBasePath={stage}"]
    run(
        "dotnet",
        "pack",
        "bindings/dotnet/ChunkProcessing.csproj",
        "-c",
        "Release",
        "--artifacts-path",
        stage.parent / "managed",
        "-o",
        dest,
        *options,
        f"-p:NumericalPackageDir={stage}",
        f"-p:PathMap={ROOT}=/src",
        "-p:UseSharedCompilation=false",
        "-p:NuGetAudit=false",
        "-p:EnableSourceControlManagerQueries=false",
        "--disable-build-servers",
    )
    with zipfile.ZipFile(dest / nuget(component)) as archive:
        if component == "core":
            table = "ChunkProcessing.Memory.csv"
            if archive.read(table) != (ROOT / "bindings/dotnet" / table).read_bytes():
                raise ValueError("Mismatched numerical memory table")
        files = {f for f in archive.namelist() if f.startswith("runtimes/")}
        expected = {f"runtimes/{rid}/native/{asset(component, rid)}" for rid in rids}
        if files != expected:
            raise ValueError(f"Check {component} runtime assets: {files ^ expected}")
        for path in expected:
            if archive.read(path) != (stage / path).read_bytes():
                raise ValueError(f"Repacked asset changed: {path}")


def source_archive(dest, storage):
    # Use the working sources, including uncommitted changes. The extracted
    # core can also be built without Git. TIFF still needs its pinned checkout.
    patterns = [
        "Cargo.lock",
        "Cargo.toml",
        "LICENSE",
        "README.md",
        "THIRD_PARTY_NOTICES.md",
        "crates/*/Cargo.toml",
        "crates/*/src/**/*.rs",
        "crates/*/include/*.h",
        "crates/*/tests/**/*.rs",
        "tests/support/*.rs",
        "tests/fixtures/*.json",
        "bindings/README.md",
        "bindings/generate_scalar.py",
        "bindings/dotnet/*.csproj",
        "bindings/dotnet/ChunkProcessing.Memory.csv",
        "bindings/dotnet/*.cs",
        "bindings/dotnet/*.fsx",
        "bindings/python/_native.py",
        "bindings/python/chunkprocessing.py",
        "bindings/python/test_*.py",
        "distribution/*.py",
        "distribution/*.toml",
        "distribution/*.targets",
        "distribution/*.nuspec",
        "distribution/README.md",
        "distribution/test/**/*.py",
        "distribution/test/requirements.txt",
        "distribution/test/*.cs",
        "distribution/test/*.csproj",
        "spec/**/*.md",
        "docs/API.md",
        "docs/MIGRATION.md",
        "docs/CONSUMER_PROMPTS.md",
        "docs/STACKPROCESSING_HANDOVER.md",
        "docs/TYPE_AUDIT.md",
        "CHANGELOG.md",
        "docs/PACKAGING.md",
    ]
    if storage:
        patterns.extend(
            [
                "notices/**/*.txt",
                "notices/*.tsv",
                "notices/README.md",
                "benchmarks/tiff/heap.rs",
                "benchmarks/tiff/deflate.rs",
                "tests/fixtures/*.txt",
            ]
        )
        for fmt in STORAGE:
            patterns.append(f"bindings/python/chunkprocessing_{fmt}.py")
            patterns.extend(
                f"{fmt}/{pattern}"
                for pattern in [
                    "Cargo.*",
                    "README.md",
                    "src/**/*.rs",
                    "tests/*.rs",
                    "tests/*.py",
                    "tests/*.fsx",
                    "include/*.h",
                    "licenses/*.txt",
                ]
            )
    stem = f"chunkprocessing-{VERSION}-source"
    with zipfile.ZipFile(dest / (stem + ".zip"), "w", zipfile.ZIP_DEFLATED) as archive:
        for pattern in patterns:
            for path in sorted(ROOT.glob(pattern)):
                archive.write(path, f"{stem}/{path.relative_to(ROOT)}")


def collect(parts, dest, revision, components):
    for rid in TARGETS:
        directory = parts / f"wheels-{rid}"
        validate(directory, revision)
        names = {wheel(c, rid) for c in components}
        if {f.name for f in directory.iterdir()} != names | {"REVISION", "SHA256SUMS"}:
            raise ValueError(f"Unexpected wheel set for {rid}")
        for name in names:
            shutil.copyfile(directory / name, dest / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--storage", action="store_true", help="Include TIFF, Zarr and HDF5"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--wheels", action="store_true", help="Native runner stage only")
    mode.add_argument(
        "--assemble", type=Path, help="Directory holding all four runner artifacts"
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--rid", choices=TARGETS, help="Assert native runner architecture"
    )
    args = parser.parse_args()
    rid = host()
    if args.rid and args.rid != rid:
        parser.error(f"Expected {args.rid}, found {rid}")
    components = ("core", *STORAGE) if args.storage else ("core",)
    revision = os.environ.get("GITHUB_SHA", "local-working-tree")
    if args.assemble and revision == "local-working-tree":
        parser.error("Set GITHUB_SHA to the exact source revision for aggregation")
    out = args.out or BUILD / (
        f"wheels-{rid}" if args.wheels else VERSION + ("-all" if args.storage else "")
    )
    BUILD.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=BUILD) as folder:
        stage = Path(folder)
        dest = stage / "dist"
        dest.mkdir()
        if args.assemble:
            collect(args.assemble, dest, revision, components)
        else:
            for c in components:
                build_wheel(stage / c, dest, c, rid)
        if not args.wheels:
            for c in components:
                pack(stage / ("net-" + c), dest, c, TARGETS if args.assemble else [rid])
            source_archive(dest, args.storage)
        write_manifest(dest, revision)
        out.mkdir(parents=True, exist_ok=True)
        if {f.name for f in out.iterdir()} - {f.name for f in dest.iterdir()}:
            raise ValueError(f"Use a dedicated empty output directory: {out}")
        for path in dest.iterdir():
            path.replace(out / path.name)
        validate(out, revision)
        print(out)


if __name__ == "__main__":
    main()
