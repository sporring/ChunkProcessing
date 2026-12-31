"""Compare bounded .NET batches with StackProcessing's F# isosurface extraction.

From the repository root, pass the release ChunkProcessing.dll, matching
native library and Chunk.Core.dll built as in bindings/README.md.
"""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
REVISION = "08fa6071"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("managed", "native", "chunk"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    source = subprocess.check_output(
        ["git", "-C", ROOT.parent / "stackProcessing", "show",
         f"{REVISION}:src/StackProcessing.Core/StackMesh.fs"],
        text=True,
    )
    reference = source[source.index("type Point3D"):source.index("let marchingCubesChunk")]
    driver = Path(__file__).with_name("compare.fsx").read_text(encoding="utf-8")
    (ROOT / "target").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT / "target") as temp:
        script = Path(temp) / "verify.fsx"
        script.write_text(
            "// SPDX-License-Identifier: MPL-2.0\n"
            f"// StackProcessing {REVISION}, StackMesh.fs\n"
            "open System\nopen ChunkProcessing\nopen Chunk\n" + reference + driver,
            encoding="utf-8",
        )
        for lib in (args.managed, args.native, args.chunk):
            shutil.copyfile(lib, script.parent / lib.name)
        env = dict(os.environ, DOTNET_TieredCompilation="0",
                   CHUNKPROCESSING_LIB=str(script.parent / args.native.name))
        subprocess.run(
            ["dotnet", "fsi", "--optimize+", f"--lib:{temp}",
             f"--reference:{script.parent / args.managed.name}",
             f"--reference:{script.parent / args.chunk.name}", "--exec", script],
            env=env, check=True,
        )


if __name__ == "__main__":
    main()
