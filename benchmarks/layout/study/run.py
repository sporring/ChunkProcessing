"""Single-worker Apple M1 evidence collection. See README.md."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import traceback
import zipfile
from datetime import UTC, datetime
from pathlib import Path

from evidence import AC, REP, L, paired, power_ok, read, required, select, sha

ROOT = L.parents[1]
REPORT = ROOT.parent / "ChunkProcessingReport"
BASE = "481183430e0431421224803c8b221d57f5c14d91"
PY = [sys.executable, "-B"]
LIMITS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS",
)
FILES = [
    "LICENSE",
    "THIRD_PARTY_NOTICES.md",
    "Cargo.toml",
    "Cargo.lock",
    "crates/*/Cargo.toml",
    "crates/*/src/**/*.rs",
    "bindings/python/chunkprocessing.py",
    "bindings/python/_native.py",
    "bindings/dotnet/*.cs",
    "bindings/dotnet/*.csproj",
    "bindings/dotnet/ChunkProcessing.Memory.csv",
    "benchmarks/Cargo.*",
    "benchmarks/rustc_deps.py",
    "benchmarks/main.rs",
    "benchmarks/convolution.rs",
    "benchmarks/run.py",
    "benchmarks/arrays.py",
    "benchmarks/cp_matlab.m",
    "benchmarks/itk.cxx",
    "benchmarks/CMakeLists.txt",
    "benchmarks/fft/Program.cs",
    "benchmarks/median/float*",
    "benchmarks/layout/*.*",
    "benchmarks/layout/study/*.*",
    "benchmarks/layout/release/*.*",
    "benchmarks/layout/ac-repeat/*.*",
    "benchmarks/layout/ac/*.*",
    "benchmarks/layout/ac*/SHA256SUMS",
    "benchmarks/layout/ac*/raw/*",
    "benchmarks/layout/ac*/summary/*.csv",
]


def now():
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def output(*args, cwd=ROOT):
    return subprocess.check_output(args, cwd=cwd, text=True).strip()


def log(path, **entry):
    with path.open("a") as f:
        print(json.dumps(dict(utc=now(), **entry), default=str), file=f)


def fingerprint(root):
    paths = sorted({p for pattern in FILES for p in root.glob(pattern) if p.is_file()})
    return {str(p.relative_to(root)): sha(p) for p in paths}


def snapshot(out, tools):
    src = out / "source"
    revision = output("git", "rev-parse", "HEAD")
    (out / "status.txt").write_text(
        output("git", "status", "--porcelain=v1", "-uall") + "\n"
    )
    hashes = fingerprint(ROOT)
    for name in hashes:
        (src / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, src / name)
    if hashes != fingerprint(src):
        raise ValueError("Source changed during snapshot")
    manifest = json.dumps(hashes, indent=2)
    (out / "source.json").write_text(manifest)
    build = "dev-" + revision + "-" + hashlib.sha256(manifest.encode()).hexdigest()[:16]
    for folder in (AC, REP):
        for line in (folder.parent / "SHA256SUMS").read_text().splitlines():
            digest, name = line.split("  ", 1)
            if (
                name.startswith(str(folder.relative_to(ROOT)) + "/")
                and sha(src / name) != digest
            ):
                raise ValueError(f"Archive changed: {name}")
    # Capture the table renderer, its license, expected fragments and the
    # manuscript line index. Never run a script in the report repository.
    for p in [
        REPORT / "evidence/generate-v010.py",
        REPORT / "evidence/LICENSE",
        *sorted((REPORT / "results").glob("*.tex")),
    ]:
        dest = out / "paper" / p.relative_to(REPORT)
        if p.name == "generate-v010.py":
            # Use the numerical renderer. generate.py validates a specific ZIP.
            dest = dest.with_name("generate.py")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, dest)
    from evidence import index_claims

    index_claims(REPORT / "main.tex", out)
    if "rust" in tools:
        base = out / "historical"
        base.mkdir()
        with tempfile.TemporaryFile() as f:
            subprocess.run(
                ["git", "archive", BASE, "crates/chunkprocessing/src"],
                cwd=ROOT,
                stdout=f,
                check=True,
            )
            f.seek(0)
            subprocess.run(["tar", "-xf", "-"], cwd=base, stdin=f, check=True)
    return {
        "revision": revision,
        "build": build,
        "baseline": BASE,
        "dirty": bool((out / "status.txt").read_text().strip()),
        "report": output("git", "rev-parse", "HEAD", cwd=REPORT),
        "manuscript_sha256": sha(REPORT / "main.tex"),
    }


def power(out, stage):
    batt = output("pmset", "-g", "batt")
    custom = output("pmset", "-g", "custom")
    log(out / "pmset.jsonl", stage=stage, batt=batt, custom=custom)
    source = re.search("drawing from '([^']+)'", batt)[1]
    mode = re.search(r"AC Power:[^:]*?lowpowermode\s+(\d+)", custom)[1]
    power_ok(source, mode)


def managed_settings(tiered):
    # F# Interactive and the temporary FFT project launch outside MSBuild
    # defaults for the benchmark executables. Set this before starting either.
    return {"DOTNET_TieredCompilation": "1" if tiered else "0"}


def environment(args, out, tools):
    if sys.platform != "darwin" or platform.machine() != "arm64":
        raise RuntimeError("Run on Apple M1 using native arm64 Python")
    power(out, "start")
    needed = ["rustc", "cargo", "tar", "cc", "sw_vers"]
    if "dotnet" in tools:
        needed += ["dotnet"]
    if "itk" in tools:
        needed += ["cmake", "otool"]
    if "matlab" in tools:
        needed += [os.environ["MATLAB"]]
    missing = [k for k in needed if not shutil.which(k)]
    versions = {}
    for pkg in ["numpy", "scipy", "tifffile"]:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            if (
                pkg == "numpy"
                or pkg == "scipy"
                and "python" in paired(tools)
                and "fft" not in tools
                or pkg == "tifffile"
                and "rust" in tools
            ):
                missing.append(pkg)
    if "rust" in tools:
        if not args.emd.is_file():
            missing.append(f"{args.emd} (use --emd, see EMD-5880 URL in README.md)")
        elif sha(args.emd) != read(AC / "acquisition.csv")[0]["compressed_sha256"]:
            missing.append("original EMD-5880 compressed map (SHA-256 differs)")
        for name in ["bone_128x128x128", "fly_150x256x256"]:
            path = ROOT.parent / f"qim3d/qim3d/examples/{name}.tif"
            if not path.is_file():
                missing.append(str(path))
            else:
                versions[path.name] = sha(path)
    if (
        "itk" in tools
        and not (Path(os.environ["ITK_DIR"]) / "ITKConfig.cmake").is_file()
    ):
        missing.append("ITKConfig.cmake (set ITK_DIR)")
    if args.packages:
        for name in [
            "*.whl" if "python" in paired(tools) else "",
            "*.nupkg" if "dotnet" in tools else "",
        ]:
            if name and len(list(args.packages.glob(name))) != 1:
                missing.append(f"one core {name} in {args.packages}")
    if not args.smoke and shutil.disk_usage(out).free < 12 * 2**30:
        missing.append("12 GiB free disk space")
    if missing:
        raise RuntimeError("Missing prerequisites: " + ", ".join(missing))
    if "matlab" in tools:
        versions["matlab"] = output(
            os.environ["MATLAB"],
            "-singleCompThread",
            "-batch",
            "disp(version);disp(ver('images').Version);assert(maxNumCompThreads==1);"
            "assert(license('test','image_toolbox'));assert(exist('medfilt3','file')~=0)",
        )
    hardware = [
        x.strip()
        for x in output("system_profiler", "SPHardwareDataType").splitlines()
        if re.match(r"\s*(Chip|Memory|Model Identifier|Total Number of Cores):", x)
    ]
    if "Chip: Apple M1" not in hardware:
        raise RuntimeError(f"Expected Apple M1, got {hardware}")
    cmds = ["sw_vers", "rustc -Vv", "rustc --print cfg", "cargo -V", "cc --version"]
    if "dotnet" in tools:
        cmds += ["dotnet --info"]
        versions["dotnet_runtime"] = {
            k: os.environ.get(k, "runtime default")
            for k in ("DOTNET_TieredCompilation", "DOTNET_ReadyToRun")
        }
    if "itk" in tools:
        cmds += ["cmake --version"]
    versions.update({c: output(*c.split()) for c in cmds})
    versions.update(
        hardware=hardware,
        python=sys.version,
        interpreter=sys.executable,
        workers={k: os.environ[k] for k in LIMITS},
    )
    (out / "host.json").write_text(json.dumps(versions, indent=2))
    if "rust" in tools or "python" in paired(tools):
        subprocess.run(
            PY
            + [
                "-c",
                "import numpy"
                + (
                    ", scipy.ndimage, scipy.fft"
                    if "python" in paired(tools) and "fft" not in tools
                    else ""
                )
                + (", tifffile" if "rust" in tools else ""),
            ],
            check=True,
        )


def execute(out, cwd, *cmd):
    print(now(), *cmd, flush=True)
    log(out / "commands.jsonl", cwd=cwd, command=cmd)
    power(out, str(cmd[-1]))
    with (out / "console.log").open("a") as f:
        print(now(), *cmd, file=f, flush=True)
        with subprocess.Popen(cmd, cwd=cwd, stdout=f, stderr=subprocess.STDOUT) as p:
            try:
                while True:
                    try:
                        rc = p.wait(timeout=30)
                        break
                    except subprocess.TimeoutExpired:
                        power(out, "monitor")
            except BaseException:
                p.terminate()
                raise
    log(out / "commands.jsonl", exit=rc)
    power(out, "end")
    if rc:
        raise RuntimeError(f"Exit {rc} running {cmd}. See console.log")


def collect(args, out, tools, work, meta):
    shutil.copytree(out / "source", work)
    b = work / "benchmarks/layout"
    rel = b / "release"
    rep = b / "ac-repeat"
    release = b / "build/release"
    repeatdir = b / "build/ac-repeat"
    raw, repeat = out / "raw", out / "repeat"
    for p in [release, repeatdir, raw, repeat, out / "logs"]:
        p.mkdir(parents=True)
    os.environ.update(
        CP_RAW=str(raw),
        CP_REPEAT=str(repeat),
        CP_HOST="m1",
        CP_BUILD=meta["build"],
        CP_SELECTED=" ".join(sorted(tools)),
    )
    from adapters import bindings, stage

    stage(work, out)
    run = lambda *cmd: execute(out, work, *cmd)

    def driver(path, *args):
        run(*PY, path, *map(str, args))
        if (raw / "failures.csv").exists():
            raise ValueError(f"Failed primary launch, see {raw}/failures.csv")

    flags = ["rustc", "--edition=2021", "-C", "opt-level=3"]
    matrix = not args.fft_only and tools & {"rust", "scipy", "itk", "matlab"}
    if matrix:
        run("sh", rel / "compile.sh")
        flags.append(f"@{release}/deps.args")
        (lib,) = (release / "rust/release").rglob("libchunkprocessing-*.rlib")
        for name in ("extra", "real"):
            run(
                *flags,
                "--extern",
                f"chunkprocessing={lib}",
                rel / (name + ".rs"),
                "-o",
                release / name,
            )
    if "rust" in tools:
        run("sh", rep / "build-layout.sh")
        run(
            *flags,
            "--crate-name",
            "baseline",
            "--crate-type",
            "rlib",
            out / "historical/crates/chunkprocessing/src/lib.rs",
            "-o",
            repeatdir / "libbaseline.rlib",
        )
        driver(rep / "plane.py", "build")
        run(
            *flags,
            "--cfg",
            "cp_baseline",
            "--extern",
            f"baseline={repeatdir}/libbaseline.rlib",
            "--extern",
            f"chunkprocessing={repeatdir}/libchunkprocessing.rlib",
            repeatdir / "plane.rs",
            "-o",
            repeatdir / "plane",
        )
        execute(
            out,
            ROOT,
            *PY,
            work / "benchmarks/median/float_inputs.py",
            repeatdir / "inputs",
        )
        for line in (REP / "median-inputs.sha256").read_text().splitlines():
            digest, name = line.split("  ")
            if sha(repeatdir / "inputs" / name) != digest:
                raise ValueError("Unmatched input " + name)
        shutil.copyfile(REP / "median-inputs.sha256", repeat / "median-inputs.sha256")
        shutil.copyfile(args.emd, release / "emd_5880.map.gz")
        driver(rel / "controls.py", "build")
    if "itk" in tools:
        itk = "-DITK_DIR=" + os.environ["ITK_DIR"]
        fft_dir = release / "itk-fft"
        run(
            "cmake", "-S", b / "study", "-B", fft_dir, "-DCMAKE_BUILD_TYPE=Release", itk
        )
        run("cmake", "--build", fft_dir)
        run("otool", "-L", fft_dir / "resident-itk")
    if "itk" in tools and matrix:
        run("sh", rel / "itk.sh", itk)
        for directory, target in [(rel, release / "extra-itk"), (b, repeatdir / "itk")]:
            run(
                "cmake",
                "-S",
                directory,
                "-B",
                target,
                "-DCMAKE_BUILD_TYPE=Release",
                itk,
            )
            run("cmake", "--build", target)
    if tools & {"direct", "rust", "fft"}:
        run(
            "cargo",
            "build",
            "--release",
            "--locked",
            "--manifest-path",
            "benchmarks/Cargo.toml",
            "--bin",
            "cp-direct",
            "--features",
            "fft",
            "--target-dir",
            work / "direct-build",
        )
        shutil.copy2(work / "direct-build/release/cp-direct", release / "cp-direct")
    if paired(tools) - {"rust", "direct"}:
        bindings(args, work, out, paired(tools), run)

    def binaries():
        return {
            str(p.relative_to(work)): sha(p)
            for p in sorted((b / "build").rglob("*"))
            if p.is_file()
            and (
                os.access(p, os.X_OK)
                or p.suffix
                in {".dll", ".dylib", ".rlib", ".py", ".fsx", ".m", ".rs", ".cs", ".sh"}
            )
        }

    before = binaries()
    (out / "binaries.json").write_text(json.dumps(before, indent=2))
    if tools & {"matlab", "scipy", "itk", "fft", "direct", "rust"}:
        driver(b / "study/external_fft.py")
    if "rust" in tools:
        driver(
            rel / "stream.py", *([16, 35] if args.smoke else [512, 512, 1024, 32, 35])
        )
    if "dotnet" in tools:
        driver(rel / "fft.py", 16 if args.smoke else 512)
    if matrix:
        sizes = [16] if args.smoke else [256, 512]
        driver(rel / "external.py", "all", *sizes)
        for n in sizes:
            driver(
                rel / "extra.py",
                n,
                "prepare",
                "labels",
                *(["median"] if n <= 256 else []),
            )
    if "rust" in tools:
        driver(rel / "controls.py", "run")
        driver(rel / "acquired.py")
        driver(rep / "run.py", "layout")
        driver(rep / "plane.py", "run")
    if tools & {"direct", "rust"}:
        driver(b / "study/direct.py", "--collect")
    if not args.fft_only and paired(tools) - {"rust", "direct"}:
        driver(rep / "binding_trials.py", "all")
        if "matlab" in tools:
            driver(rep / "binding_trials.py", "matlab")
    if "rust" in tools:
        driver(rep / "run.py", "depth")
    if before != binaries():
        raise ValueError("An executable or staged driver changed during measurement")
    power(out, "complete")
    if fingerprint(out / "source") != json.loads((out / "source.json").read_text()):
        raise ValueError("Source snapshot changed")


def archive(out):
    files = sorted(p for p in out.rglob("*") if p.is_file())
    sums = out / "SHA256SUMS"
    sums.write_text("".join(f"{sha(p)}  {p.relative_to(out)}\n" for p in files))
    dest = out.with_suffix(".zip")
    with zipfile.ZipFile(dest, "x") as z:
        for path in [*files, sums]:
            info = zipfile.ZipInfo(str(path.relative_to(out.parent)))
            z.writestr(info, path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(dest) as z:
        if z.testzip():
            raise ValueError("Archive verification failed")
    print(dest, sha(dest))


def reuse_rust(path, out):
    """Keep the original ZIP. Import only verified data, never execute a prior driver."""
    target = out / "rust-reference.zip"
    shutil.copyfile(path, target)
    with zipfile.ZipFile(target) as z:
        (header,) = [
            p for p in z.namelist() if p.count("/") == 1 and p.endswith("/run.json")
        ]
        root = header.removesuffix("run.json")
        previous = json.loads(z.read(header))
        if (
            previous["status"] != "complete"
            or set(previous["tools"]) != select(["rust"])
            or previous["bindings"] != "development from snapshot"
        ):
            raise ValueError("Expected a complete --tool rust development archive")
        for line in z.read(root + "SHA256SUMS").decode().splitlines():
            digest, name = line.split("  ", 1)
            if hashlib.sha256(z.read(root + name)).hexdigest() != digest:
                raise ValueError("Reference checksum mismatch " + name)

        def numerical(manifest):
            return {
                k: v
                for k, v in manifest.items()
                if not k.startswith("benchmarks/layout/study/")
            }

        if numerical(json.loads(z.read(root + "source.json"))) != numerical(
            json.loads((out / "source.json").read_text())
        ):
            raise ValueError(
                "Rust reference code, bindings or benchmark inputs changed. Include rust in --tool instead."
            )
        host = json.loads(z.read(root + "host.json"))
        current = json.loads((out / "host.json").read_text())
        for k in ("hardware", "sw_vers", "rustc -Vv", "numpy", "scipy"):
            if host[k] != current[k]:
                raise ValueError(f"Different {k} in Rust reference")
        return {
            "build": previous["build"],
            "start": previous["start"],
            "sha256": sha(target),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tool",
        action="append",
        help="rust (includes Python and .NET), python, dotnet, scipy/numpy, itk, matlab, all. Repeat or comma-separate.",
    )
    parser.add_argument(
        "--fft-only",
        action="store_true",
        help="refresh Rust, Python and .NET FFT measurements, optionally adding --tool itk",
    )
    parser.add_argument(
        "--direct-only",
        action="store_true",
        help="direct Rust supplement for the resident FFT and binding tables",
    )
    parser.add_argument("--emd", type=Path, default=L / "build/release/emd_5880.map.gz")
    parser.add_argument(
        "--reuse-rust",
        type=Path,
        metavar="ZIP",
        help="include matching prior --tool rust development measurements with fresh external runs",
    )
    parser.add_argument(
        "--packages",
        type=Path,
        help="Directory containing published core wheel and/or nupkg",
    )
    parser.add_argument(
        "--version",
        default="0.2.0",
        help="Expected package version with --packages (default: %(default)s)",
    )
    parser.add_argument(
        "--tiered",
        action="store_true",
        help="enable tiered compilation for a separate .NET comparison",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--replay", action="store_true")
    mode.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    tools = set() if args.replay else select(args.tool)
    if args.direct_only:
        if (
            args.tool
            or args.fft_only
            or args.packages
            or args.reuse_rust
            or args.replay
        ):
            parser.error("--direct-only measures the current Rust source in isolation")
        tools = {"direct"}
    if args.fft_only:
        if (args.tool and tools != {"itk"}) or args.replay or args.reuse_rust:
            parser.error("--fft-only supports Python and .NET plus optional --tool itk")
        tools = {"fft", "python", "dotnet"} | (tools & {"itk"})
    if args.reuse_rust and (
        not tools or tools - {"scipy", "matlab", "itk"} or args.packages
    ):
        parser.error(
            "--reuse-rust requires external tools only and development bindings"
        )
    kind = (
        "replay"
        if args.replay
        else "smoke"
        if args.smoke
        else "preflight"
        if args.preflight
        else "measurement"
    )
    if sys.version_info < (3, 11) or not __debug__:
        parser.error("Use Python >=3.11 with assertions enabled")
    for k in list(os.environ):
        if k.startswith(
            (
                "CP_",
                "CHUNKPROCESSING_",
                "CARGO_PROFILE_",
                "CARGO_TARGET_",
                "DYLD_LIBRARY_PATH",
                "DYLD_INSERT_LIBRARIES",
            )
        ) or k in (
            "PYTHONPATH",
            "PYTHONOPTIMIZE",
            "RUSTFLAGS",
            "CARGO_ENCODED_RUSTFLAGS",
            "CARGO_BUILD_TARGET",
            "CARGO_BUILD_RUSTFLAGS",
            "RUSTC_WRAPPER",
            "RUSTC_WORKSPACE_WRAPPER",
            "LD_LIBRARY_PATH",
        ):
            del os.environ[k]
    os.environ.update({k: "1" for k in LIMITS})
    os.environ.update(
        PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"],
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUNBUFFERED="1",
        DOTNET_NOLOGO="1",
        DOTNET_CLI_TELEMETRY_OPTOUT="1",
    )
    if "dotnet" in tools:
        os.environ.pop("COMPlus_TieredCompilation", None)
        os.environ.update(managed_settings(args.tiered))
    if args.smoke:
        os.environ["CP_SMOKE"] = "1"
    os.environ.setdefault("ITK_DIR", "/opt/homebrew/opt/itk/lib/cmake/ITK-5.4")
    os.environ.setdefault(
        "MATLAB", shutil.which("matlab") or "/Applications/MATLAB_R2026b.app/bin/matlab"
    )
    out = (
        ROOT
        / "target/manuscript"
        / (datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ") + "-" + kind)
    )
    out.mkdir(parents=True)
    from external_fft import schedule

    print(
        out,
        (6, 0) if args.fft_only else required(tools),
        "direct comparison processes:",
        (2 if args.smoke else 6) if tools & {"direct", "rust"} else 0,
        "additional resident FFT launches:",
        len(list(schedule(tools, args.smoke))),
        flush=True,
    )
    meta = {
        "mode": kind,
        "start": now(),
        "tools": sorted(tools),
        "argv": sys.argv,
        "bindings": "direct Rust only"
        if args.direct_only
        else "supplied " + args.version
        if args.packages
        else "development from snapshot",
        "status": "incomplete",
    }
    try:
        meta.update(snapshot(out, tools))
        (out / "run.json").write_text(json.dumps(meta, indent=2))
        shutil.copyfile(
            out / "source/benchmarks/layout/study/README.md", out / "README.md"
        )
        if not args.replay:
            environment(args, out, tools)
        if args.reuse_rust:
            meta["reference"] = reuse_rust(args.reuse_rust, out)
            (out / "run.json").write_text(json.dumps(meta, indent=2))
        if kind in ("measurement", "smoke"):
            with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
                collect(args, out, tools, Path(tmp) / "work", meta)
        if args.fft_only and kind in ("measurement", "smoke"):
            subprocess.run(
                [*PY, out / "source/benchmarks/layout/study/fft_update.py"], check=True
            )
        elif kind in ("measurement", "replay"):
            script = out / "source/benchmarks/layout/study/evidence.py"
            subprocess.run([*PY, script, "--assemble"], check=True)
        if tools & {"direct", "rust"} and kind == "smoke":
            subprocess.run(
                [*PY, out / "source/benchmarks/layout/study/direct.py", "--assemble"],
                check=True,
            )
        meta["status"] = "complete" if kind == "measurement" else kind + " passed"
    except BaseException:  # noqa: BLE001 - preserve partial data and return failure
        meta["error"] = traceback.format_exc()
        print(meta["error"], file=sys.stderr)
    finally:
        meta["end"] = now()
        (out / "run.json").write_text(json.dumps(meta, indent=2))
        archive(out)
    print(meta["status"])
    return int(meta["status"] == "incomplete")


if __name__ == "__main__":
    sys.exit(main())
