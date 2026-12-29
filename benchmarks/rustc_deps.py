"""Supply Cargo's locked dependencies to standalone rustc benchmark builds."""

import json
from pathlib import Path
import subprocess
import sys


def main(output, log=None):
    if log is None:
        log = Path(output).with_suffix(".jsonl")
        with log.open("w") as stream:
            subprocess.run(
                ["cargo", "build", "--release", "--locked", "--no-default-features",
                 "-p", "chunkprocessing", "--message-format=json-render-diagnostics"],
                cwd=Path(__file__).resolve().parents[1], stdout=stream, check=True,
            )
    # Use this build's artifacts only. A shared target can contain stale
    # hashes and rustc may place each dependency in a separate directory.
    libraries = set()
    with Path(log).open() as stream:
        for record in map(json.loads, stream):
            if record["reason"] == "compiler-artifact":
                libraries.update(Path(f) for f in record["filenames"] if f.endswith(".rlib"))
    complex_lib, = (p for p in libraries if p.name.startswith("libnum_complex-"))
    flags = ["--extern", f"num_complex={complex_lib}"]
    flags.extend(f"-Ldependency={d}" for d in sorted({p.parent for p in libraries}))
    Path(output).write_text("\n".join(flags) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
