"""Edits to disposable driver copies only. Never edit the measurement archives."""

import difflib
import os
import shutil
import sys
import zipfile
from email.parser import BytesParser
from pathlib import Path
from xml.etree import ElementTree

from evidence import sha

LIB = "libchunkprocessing_ffi.dylib"


def change(file, before, after):
    text = file.read_text()
    if text.count(before) != 1:
        raise ValueError(f"Unexpected driver version in {file}: {before[:60]}")
    file.write_text(text.replace(before, after))


def stage(work, out):
    base = work / "benchmarks/layout"
    rep = base / "ac-repeat"
    release = base / "release"
    # Replace the tag-only guard by an exact check of the staged working sources.
    rec = release / "record.py"
    s = rec.read_text()
    change(
        rec, s[s.index("REV =") : s.index("ENV =")], 'REV = os.environ["CP_BUILD"]\n'
    )
    change(
        rec,
        s[s.index("    rev =") : s.index("    RAW.mkdir")],
        """    import json
    manifest = json.loads((repo / "source.json").read_text())
    for name, digest in manifest.items():
        if name.startswith(("crates/","bindings/")) and sha(repo/name)!=digest:
            raise RuntimeError(f"Source mismatch {name}")
""",
    )
    shutil.copyfile(out / "source.json", work / "source.json")
    change(
        rec,
        '    key = f"{study}',
        """    owner = "scipy" if backend.startswith("numpy") else backend
    if owner not in os.environ["CP_SELECTED"].split():
        return
    key = f"{study}""",
    )
    change(rec, "    log = OUT / (key", """    log = RAW.parent / "logs" / (key""")
    change(
        rec,
        "        samples, verification = check",
        """        if backend=="itk" and "work_units 1" not in log.read_text():
            raise ValueError("ITK worker count")
        samples, verification = check""",
    )
    change(
        rec,
        "    before = paging()",
        """    with (RAW.parent/"children.jsonl").open("a") as f:
        import json
        print(json.dumps({"key":key,"argv":list(map(str,cmd))}),file=f)
    before = paging()""",
    )
    file = rep / "build-layout.sh"
    file.write_text(
        "".join(
            line.replace("rustc --edition", 'rustc "@$l/build/release/deps.args" --edition')
            for line in file.read_text().splitlines(True)
            if not line.startswith(("test ", "git "))
        )
    )
    if os.environ.get("CP_SMOKE"):
        change(release / "external.py", "range(5 if n == 256 else 3)", "range(1)")
        change(release / "extra.py", "for rep in range(3):", "for rep in range(1):")
        change(rep / "binding_trials.py", "for run in (1, 2, 3):", "for run in (1,):")
        change(
            base / "layout.rs",
            "[(16, 64), (32, 128), (16, 256), (32, 512)]",
            "[(16, 64)]",
        )
        change(
            base / "layout.rs", "run(32, 128);\n        run(32, 512);", "run(32, 64);"
        )
        for path in (rep / "run.py", rep / "plane.py"):
            change(path, "range(1, 6)", "range(1, 2)")
        change(rep / "plane.py", "(128, 1024)[::", "(128,)[::")
        change(release / "real.rs", "const N: usize = 224;", "const N: usize = 16;")
        # Exercise the same sort, predictor and routes on an actual subvolume.
        change(
            release / "acquired.py",
            '    a = np.frombuffer(data, dtype="<f4")',
            '    a = np.frombuffer(data, dtype="<f4").reshape((224,)*3)[104:120,104:120,104:120]\n    a.tofile(source)',
        )
        path = release / "acquired.py"
        s = path.read_text()
        path.write_text(
            s[: s.index("    desc =")] + s[s.index("    desc =") :].replace("224", "16")
        )
    # Keep one peak per binding process. Several timed calls can share it.
    runner = rep / "run.py"
    change(
        runner,
        "                status = child.wait(timeout=30)",
        """                import time
                deadline = time.monotonic() + 30
                while True:
                    pid, rc, usage = os.wait4(child.pid, os.WNOHANG)
                    if pid:
                        status = child.returncode = os.waitstatus_to_exitcode(rc)
                        append("rss.csv", run=key, peak_rss_bytes=usage.ru_maxrss)
                        break
                    if time.monotonic() >= deadline:
                        raise subprocess.TimeoutExpired(cmd, 30)
                    time.sleep(0.05)""",
    )
    driver = rep / "binding_trials.py"
    change(
        driver,
        '    if "planes" in key:',
        """    name = key.removeprefix("mask-").split("-")[0]
    if {"arrays":"python","planes":"dotnet","itk":"itk"}[name] not in os.environ["CP_PAIRS"].split():
        return
    if "planes" in key:""",
    )
    change(
        driver,
        '    records = (DATA / "images.txt").read_text().splitlines()\n    assert len(records) == 12',
        """    records = (DATA / "images.txt").read_text().splitlines() if (DATA / "images.txt").exists() else []
    assert len(records) == 6 * len({"python","dotnet"} & set(os.environ["CP_PAIRS"].split()))""",
    )
    prepare = rep / "prepare.py"
    s = prepare.read_text()
    change(
        prepare,
        s[s.index("    wheel, package") : s.index('    for name in ("arrays.py"')],
        "",
    )
    # Keep the original setup, digest, FFT calls and verifier. Resolve our
    # already staged assembly rather than restoring a hard-coded package.
    fft = release / "fft.py"
    change(
        fft,
        '<PackageReference Include="ChunkProcessing" Version="[0.1.0]" />',
        '<Reference Include="ChunkProcessing"><HintPath>ChunkProcessing.dll</HintPath></Reference>',
    )
    s = fft.read_text()
    change(
        fft,
        s[s.index("    feed =") : s.index("\ndef verify")],
        """    subprocess.run(["dotnet","build","-c","Release"],cwd=project,check=True)
""",
    )
    change(
        fft,
        '    (project / "Program.cs").write_text(source)',
        """    probe = (BENCH / "layout" / "release" / "probe.cs").read_text()
    source = source.replace("    return;",probe+"\\n    return;",1)
    (project / "Program.cs").write_text(source)""",
    )
    (release / "probe.cs").write_text("""
    [DllImport("libSystem.B.dylib")] static extern uint _dyld_image_count();
    [DllImport("libSystem.B.dylib")] static extern IntPtr _dyld_get_image_name(uint i);
    var dir = AppContext.BaseDirectory;
    int seen = 0;
    for (uint i=0; i<_dyld_image_count(); ++i) {
        var path = Marshal.PtrToStringUTF8(_dyld_get_image_name(i));
        if (path.Contains("libchunkprocessing_ffi")) {
            if (path != dir+"libchunkprocessing_ffi.dylib") throw new Exception(path);
            ++seen;
        }
    }
    if (seen!=1 || typeof(Plane).Assembly.Location!=dir+"ChunkProcessing.dll")
        throw new Exception("Unexpected FFT assembly or library");
    System.IO.File.AppendAllText(System.Environment.GetEnvironmentVariable("CP_RAW")+"/fft-images.txt",dir+"libchunkprocessing_ffi.dylib"+System.Environment.NewLine);
""")
    with (out / "driver.patch").open("w") as f:
        for path in (
            sorted(base.glob("*.*"))
            + sorted(rep.glob("*.*"))
            + sorted(release.glob("*.*"))
        ):
            if path.is_file():
                name = str(path.relative_to(work))
                source = out / "source" / name
                before = source.read_text().splitlines(True) if source.exists() else []
                f.writelines(
                    difflib.unified_diff(
                        before, path.read_text().splitlines(True), name, name
                    )
                )


def bindings(args, work, out, tools, run):
    base = work / "benchmarks/layout"
    b = base / "build/ac-repeat"
    data = b / "bindings"
    managed = data / "managed"
    py = data / "python/chunkprocessing"
    managed.mkdir(parents=True)
    py.mkdir(parents=True)
    os.environ["CP_PAIRS"] = " ".join(sorted(tools))
    selected = tools & {"python", "dotnet"}
    files = []
    if selected and not args.packages:
        run("cargo", "build", "--locked", "--release", "-p", "chunkprocessing-ffi")
        lib = work / "target/release" / LIB
        if "python" in tools:
            shutil.copyfile(
                work / "bindings/python/chunkprocessing.py", py / "__init__.py"
            )
            shutil.copyfile(work / "bindings/python/_native.py", py / "_native.py")
            (py / "_asset.py").write_text(
                'from pathlib import Path\nLIBRARY = str(Path(__file__).with_name("'
                + LIB
                + '"))\n'
            )
            shutil.copyfile(lib, py / LIB)
        if "dotnet" in tools:
            run(
                "dotnet",
                "build",
                "bindings/dotnet/ChunkProcessing.csproj",
                "-c",
                "Release",
                "-p:NuGetAudit=false",
                "-o",
                managed,
            )
            shutil.copyfile(lib, managed / LIB)
    elif selected:
        # Use fixed member names. Avoid installing globally or extracting unrelated files.
        if "python" in tools:
            (wheel,) = args.packages.glob("*.whl")
            files.append(wheel)
            with zipfile.ZipFile(wheel) as z:
                folder = f"chunkprocessing-{args.version}.dist-info/"
                meta = BytesParser().parsebytes(z.read(folder + "METADATA"))
                if (
                    meta["Name"].lower() != "chunkprocessing"
                    or meta["Version"] != args.version
                ):
                    raise ValueError("Unexpected wheel identity")
                for name in ("__init__.py", "_native.py", "_asset.py", LIB):
                    (py / name).write_bytes(z.read("chunkprocessing/" + name))
        if "dotnet" in tools:
            (package,) = args.packages.glob("*.nupkg")
            files.append(package)
            with zipfile.ZipFile(package) as z:
                meta = ElementTree.fromstring(z.read("ChunkProcessing.nuspec"))
                if (
                    meta.findtext(".//{*}version") != args.version
                    or meta.findtext(".//{*}id") != "ChunkProcessing"
                ):
                    raise ValueError("Unexpected NuGet identity")
                for name in (
                    "lib/net10.0/ChunkProcessing.dll",
                    "runtimes/osx-arm64/native/" + LIB,
                ):
                    (managed / Path(name).name).write_bytes(z.read(name))
    files += sorted(py.glob("*")) + [
        p for p in (managed / "ChunkProcessing.dll", managed / LIB) if p.exists()
    ]
    (out / "repeat/packages.sha256").write_text(
        "".join(
            f"{sha(p)}  {p.relative_to(data) if p.is_relative_to(data) else p.name}\n"
            for p in files
        )
    )
    if "python" in tools:
        run(
            sys.executable,
            "-B",
            "-c",
            f"import sys; sys.path.insert(0,{str(py.parent)!r}); import chunkprocessing as cp; print(cp.__version__, cp.__file__); assert cp.__file__=={str(py / '__init__.py')!r}"
            + (f"; assert cp.__version__=={args.version!r}" if args.packages else ""),
        )
    if "dotnet" in tools:
        fft = base / "build/release/fft"
        fft.mkdir()
        shutil.copyfile(managed / "ChunkProcessing.dll", fft / "ChunkProcessing.dll")
        run(sys.executable, "-B", base / "release/fft.py", "build")
        app = fft / "bin/Release/net10.0"
        shutil.copyfile(managed / LIB, app / LIB)
        with (out / "raw/fft.sha256").open("w") as f:
            for file in ("ChunkProcessing.dll", LIB):
                if sha(app / file) != sha(managed / file):
                    raise ValueError(f"FFT mismatch {file}")
                print(sha(app / file), file, file=f)
    if "fft" in tools:
        return
    run(sys.executable, "-B", base / "ac-repeat/prepare.py")
    # Generate the same independent inputs even if Python isn't selected.
    if "python" not in tools:
        script = (base / "arrays.py").read_text().split("    scratch =")[0]
        script = script.replace("import chunkprocessing as cp", "").replace(
            "from scipy import ndimage", ""
        )
        run(
            sys.executable, "-B", "-c", f"import os; os.chdir({str(data)!r})\n" + script
        )
