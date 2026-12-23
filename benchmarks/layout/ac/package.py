"""Combine the original companion archive and the separately verified AC rerun."""

import subprocess
import sys
import zipfile
from pathlib import Path

from compare_power import HERE, sha


def main():
    subprocess.run(
        [sys.executable, "-B", HERE / "compare_power.py", "--check"], check=True
    )
    root = HERE.parents[2]
    build = HERE.parent / "build/release"
    first = build / "ChunkProcessing-v0.1.0-experiments.zip"
    target = build / "ChunkProcessing-v0.1.0-ac-comparison.zip"
    manifest = HERE / "SHA256SUMS"
    paths = sorted(
        p
        for p in HERE.rglob("*")
        if p.is_file() and p.suffix in {".csv", ".svg", ".txt", ".py", ".md", ".sha256"}
    )
    manifest.write_text("".join(f"{sha(p)}  {p.relative_to(root)}\n" for p in paths))
    with (
        zipfile.ZipFile(first) as previous,
        zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as z,
    ):
        for name in previous.namelist():
            if (
                Path(name).is_absolute()
                or ".." in Path(name).parts
                or previous.read(name) != (root / name).read_bytes()
            ):
                raise ValueError(f"Original archive mismatch for {name}")
            z.writestr(name, previous.read(name))
        for p in paths + [manifest]:
            z.write(p, p.relative_to(root))
    with zipfile.ZipFile(target) as z:
        if z.testzip() is not None:
            raise ValueError("archive validation")
    print(target, sha(target))


if __name__ == "__main__":
    main()
