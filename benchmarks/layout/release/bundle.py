"""Write a local companion archive. Extraction over the named release supplies the drivers."""

import subprocess
import sys
import zipfile

from record import BENCH, HERE, OUT, sha


def files():
    for path in sorted(HERE.rglob("*")):
        if path.is_file() and path.suffix in {
            ".py",
            ".rs",
            ".m",
            ".cpp",
            ".sh",
            ".csv",
            ".svg",
            ".txt",
            ".sha256",
            ".md",
        }:
            yield path


def main():
    subprocess.run([sys.executable, "-B", HERE / "verify.py"], check=True)
    OUT.mkdir(parents=True, exist_ok=True)
    root = BENCH.parent
    inputs = list(files())
    sources = [
        BENCH / "main.rs",
        BENCH / "convolution.rs",
        BENCH / "run.py",
        BENCH / "itk.cxx",
        BENCH / "arrays.py",
        BENCH / "cp_matlab.m",
        BENCH / "CMakeLists.txt",
        BENCH / "fft/Program.cs",
        BENCH / "fft/memory.csv",
        BENCH / "fft/memory.py",
        HERE.parent / "protocol.md",
        *[
            HERE.parent / name
            for name in (
                "controls.rs",
                "layout.rs",
                "owners.rs",
                "owners.py",
                "compare.py",
                "parity.rs",
                "owners.patch",
            )
        ],
    ]
    entries = [*inputs, *sources, root / "LICENSE"]
    manifest = HERE / "DRIVERS.sha256"
    drivers = [
        p
        for p in entries
        if p.suffix in {".py", ".rs", ".sh", ".cpp", ".cxx", ".m", ".cs", ".patch"}
        or p.name == "CMakeLists.txt"
    ]
    manifest.write_text(
        "".join(f"{sha(f)}  {f.relative_to(root)}\n" for f in sorted(set(drivers)))
    )
    data = HERE / "DATA.sha256"
    data.write_text(
        "".join(
            f"{sha(f)}  {f.relative_to(root)}\n"
            for f in sorted(set(inputs))
            if f.relative_to(HERE).parts[0] in {"raw", "summary"}
        )
    )
    target = OUT / "ChunkProcessing-v0.1.0-experiments.zip"
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(set(entries + [manifest, data])):
            z.write(path, path.relative_to(root))
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None
    print(target, sha(target))


if __name__ == "__main__":
    main()
