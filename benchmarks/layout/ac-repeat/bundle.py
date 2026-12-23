"""Write a local companion ZIP from the verified records and original benchmark drivers."""

import hashlib
import subprocess
import sys
import zipfile
from pathlib import Path


def main():
    here = Path(__file__).resolve().parent
    root = here.parents[2]
    subprocess.run([sys.executable, "-B", here / "verify.py"], check=True)
    names = (
        (here / "host.txt")
        .read_text()
        .split("Driver hashes relative to repository root\n")[1]
    )
    entries = {
        root / "LICENSE",
        here.parent / "protocol.md",
        root / "benchmarks/median/FLOAT.md",
    }
    for record in names.splitlines():
        checksum, name = record.split("  ", 1)
        p = root / name
        if hashlib.sha256(p.read_bytes()).hexdigest() != checksum:
            raise ValueError(name)
        entries.add(p)
    manifest = here / "SHA256SUMS"
    for p in here.rglob("*"):
        if p.suffix in {".csv", ".sha256", ".md", ".py", ".sh", ".txt"} and p.is_file():
            entries.add(p)
    manifest.write_text(
        "".join(
            f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(root)}\n"
            for p in sorted(entries)
        )
    )
    target = here.parent / "build" / "ChunkProcessing-ac-repeat.zip"
    target.parent.mkdir(exist_ok=True, parents=True)
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(entries | {manifest}):
            z.write(p, p.relative_to(root))
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None
    print(target, hashlib.sha256(target.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
