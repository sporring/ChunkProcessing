"""Compile the diagnostic against the release build's own FFT libraries."""

import subprocess
import sys
import tempfile
from pathlib import Path

from controls import power


def compile_probe(build, path, name, *, portable=False):
    source = subprocess.check_output(
        ["git", "show", "1177ceb:crates/chunkprocessing/src/fft/transforms.rs"],
        text=True,
    )
    (path / "gather.rs").write_text(
        source[source.index("const GROUP:") : source.index("fn validate(")]
    )
    (path / f"{name}.rs").write_text(Path(__file__).with_name(f"{name}.rs").read_text())
    cmd = [
        "rustc",
        "--edition=2021",
        "--emit=link,asm=" + str(path / f"{name}.s"),
        "-Copt-level=3",
        str(path / f"{name}.rs"),
        "-o",
        str(path / name),
    ]
    if portable:
        cmd.extend(["--cfg", "fft_portable"])
    elif name == "phases":
        cmd.extend(["--cfg", 'feature="apple-neon"'])
    for p in sorted({p.parent for p in build.rglob("*.rlib")}):
        cmd.extend(["-L", f"dependency={p}"])
    deps = ["realfft", "rustfft"]
    if name == "slabs":
        deps.append("chunkprocessing")
    for dep in deps:
        (lib,) = build.rglob(f"lib{dep}-*.rlib")
        cmd.extend(["--extern", f"{dep}={lib}"])
    subprocess.run(cmd, check=True)


def run(build, out):
    out.mkdir()
    with tempfile.TemporaryDirectory(dir=out) as d:
        path = Path(d)
        compile_probe(build, path, "axes")
        with (out / "axes.csv").open("x") as f:
            print(
                "side,launch,visit,order,method,x_ns,y_ns,z_ns,forward_ns,copy_ns,iz_ns,iy_ns,ix_ns,inverse_ns,contiguous_ns,scratch_bytes,verification",
                file=f,
                flush=True,
            )
            for i in range(3):
                power(out)
                subprocess.run([path / "axes", str(i)], stdout=f, check=True)
                power(out)
                print("Verified launch", i, flush=True)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
