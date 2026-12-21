"""Generate a temporary Release benchmark against the adjacent, read-only host."""

import argparse
import os
import re
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HOST = ROOT.parent / "stackProcessing" / "src"
SIZES = (4096, 65536, 262144, 1048576)


def derived_source():
    source = (HOST / "StackProcessing.Core/StackChunk.fs").read_text()
    start = source.index("let private sortValuesDescending3")
    helpers = source[
        start : source.index("let private symmetricMatrixEigensystemFloat32Stage", start)
    ]
    for name in ("system", "values", "vector"):
        start = source.index("let xxPixels = Chunk.span<float32>", start)
        end = source.index("            outputVector\n", start)
        body = textwrap.dedent("            " + source[start:end])
        body = re.sub(
            r"Chunk.span<float32> (matrix|tensor).Components\[(\d)\]", r"input[\2].AsSpan()", body
        )
        body = re.sub(r"Chunk.span<float32> output\[(\d+)\]", r"output[\1].AsSpan()", body)
        index = "eigenIndex " if name == "vector" else ""
        helpers += f"\nlet {name} {index}(input:single[][]) (output:single[][]) =\n"
        helpers += textwrap.indent(body, "    ")
        start = end
    # Change only the sort signature to diagnose boxing in the generic comparator.
    typed = helpers.replace(
        "sortValuesDescending3 a b c =", "sortValuesDescending3 (a:float) (b:float) (c:float) ="
    )
    assert helpers != typed
    helpers += "\nmodule Typed =\n" + textwrap.indent(typed, "    ") + "\n"
    replay = (HOST / "Chunk/ChunkReplay.fs").read_text()
    start = replay.index("            let low = float -sign")
    body = replay[start : replay.index("            dst\n", start)]
    helpers += "\nlet shortcut (sign:int) (prefix:uint64[]) (rank:uint64[]) (x:Span<uint16>) (y:Span<uint16>) =\n"
    helpers += textwrap.indent(textwrap.dedent(body), "    ")
    return (HERE / "Program.fs").read_text().replace("// HOST", helpers)


def prepare(work):
    work.mkdir(parents=True, exist_ok=True)
    (work / "Program.fs").write_text(derived_source())
    from xml.sax.saxutils import quoteattr

    project = quoteattr(str(ROOT / "bindings/dotnet/ChunkProcessing.csproj"))
    (work / "Batched.fsproj").write_text(f"""<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup>
    <TargetFramework>net10.0</TargetFramework>
    <OutputType>Exe</OutputType>
    <IsPackable>false</IsPackable>
  </PropertyGroup>
  <ItemGroup>
    <Compile Include="Program.fs" />
    <ProjectReference Include={project} />
  </ItemGroup>
</Project>""")
    subprocess.run(
        [
            "dotnet",
            "build",
            "Batched.fsproj",
            "-c",
            "Release",
            "-p:NuGetAudit=false",
            "--artifacts-path",
            "artifacts",
            "-p:UseSharedCompilation=false",
        ],
        cwd=work,
        check=True,
    )
    shutil.copy(os.environ["CHUNKPROCESSING_LIB"], work / "artifacts/bin/Batched/release")
    sys.path.insert(0, str(ROOT / "bindings/python"))
    from test_eigen import matrices

    matrices().T.copy().tofile(work / "edges")
    rng = np.random.default_rng(116)
    for k in range(6):
        rng.uniform(-1, 1, max(SIZES)).astype(np.float32).tofile(work / f"input{k}")


def errors(a, result, label=None):
    """Report maximum scaled errors on matrices outside the subnormal range."""
    mask = abs(a).max(axis=1) >= np.finfo(np.float32).tiny
    m = np.zeros((mask.sum(), 3, 3), float)
    i, j = np.triu_indices(3)
    m[:, i, j] = m[:, j, i] = a[mask]
    e, q = result[mask, :3].astype(float), result[mask, 3:].astype(float).reshape(-1, 3, 3)
    scale = abs(m).max(axis=(1, 2))
    t = q.transpose(0, 2, 1)
    maxima = [
        np.max(abs(e - np.linalg.eigvalsh(m)[:, ::-1]) / scale[:, None]),
        np.max(abs(q @ m - e[:, :, None] * q) / scale[:, None, None]),
        np.max(abs(q @ t - np.eye(3))),
        np.max(abs((t * e[:, None, :]) @ q - m) / scale[:, None, None]),
    ]
    if label:
        print(label, "value, residual, orthogonality, reconstruction", np.array(maxima))
    return maxima


def validate(work, scalar):
    sys.path.insert(0, str(ROOT / "bindings/python"))
    from test_eigen import check_eigen

    data = [np.memmap(work / f"input{k}", mode="r", dtype=np.float32) for k in range(6)]
    edges = np.fromfile(work / "edges", np.float32).reshape(6, -1).T
    for route in ["native", "FSharp"]:
        edge = np.fromfile(work / ("edges" + route), np.float32).reshape(12, -1).T
        if route == "native":
            check_eigen(edges, edge)
        errors(edges, edge, route + " edges")
    for n in SIZES:
        for route in ["FSharp", "native"] + (["scalar"] if scalar else []):

            def load(op, count, route=route, n=n):
                return (
                    np.memmap(work / f"{route}{op}{n}", mode="r", dtype=np.float32)
                    .reshape(count, n)
                    .T
                )

            full = load("" if route == "scalar" else "system", 12)
            if route != "scalar":
                np.testing.assert_array_equal(load("values", 3), full[:, :3])
                np.testing.assert_array_equal(load("vector", 3), full[:, 6:9])
            worst = []
            for i in range(0, n, 65536):
                a = np.stack([col[i : min(n, i + 65536)] for col in data], axis=1)
                result = full[i : i + 65536].copy()
                if route != "native":
                    rows = result[:, 3:].reshape(-1, 3, 3)
                    signs = np.take_along_axis(rows, abs(rows).argmax(axis=2)[:, :, None], axis=2)
                    rows *= np.sign(signs)
                check_eigen(a, result)
                worst.append(errors(a, result))
            print(n, route, "worst", np.max(worst, axis=0))
        print(f"Verified all {n} matrices", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    parser.add_argument("--scalar", type=Path)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    directory = args.work.resolve()
    if not args.validate_only:
        prepare(directory)
        with (directory / "raw.csv").open("w") as log:
            subprocess.run(
                ["dotnet", "artifacts/bin/Batched/release/Batched.dll"],
                cwd=directory,
                check=True,
                env=dict(os.environ, DOTNET_TieredCompilation="0"),
                stdout=log,
            )
            if args.scalar:
                subprocess.run([args.scalar.resolve()], cwd=directory, check=True, stdout=log)
    validate(directory, args.scalar is not None)
    shutil.copy(directory / "raw.csv", directory / "verified.csv")
