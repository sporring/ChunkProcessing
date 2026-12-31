"""Re-run the independent integration cases on the exact measured release cores."""
import json
from pathlib import Path
import sys

from build import PROFILES, ROOT, WORK, command, dependencies, digest

record = json.loads((Path(sys.argv[1]) / "host.json").read_text())
for name in PROFILES:
    folder = WORK / name
    lib, = folder.rglob("libchunkprocessing-*.rlib")
    assert digest(lib) == record["build"][name]["core"]
    dest = WORK / ("check-" + name)
    if sys.platform == "win32":
        dest = dest.with_suffix(".exe")
    command("rustc", "--edition=2021", "-O", "--test",
            ROOT / "crates/chunkprocessing/tests/guarded_runs.rs",
            "--extern", f"chunkprocessing={lib}", *dependencies(folder), "-o", dest)
    command(dest, "--test-threads=1")
