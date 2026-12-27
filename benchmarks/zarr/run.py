"""Run StackProcessing's ZarrPathBench with the real binding in an isolated build."""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[2]
STACK = ROOT.parent / "stackProcessing"
BENCH = STACK / "benchmarks/ZarrPathBench"
HOST = Path(os.environ.get("ZARR_HOST", STACK / "tmp/fft/bin/ZarrPathBench/release"))
TARGET = Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "zarr/target")) / "release"


def adapt(text):
    # Preserve the benchmark traversal, active lengths, timer and pool accounting.
    begin = text.index("    let handle =")
    member = text.index("    member _.Transfer", begin)
    text = (
        text[:begin]
        + """
    let handle =
        if local.IsSome then None
        else
            let mode =
                if not writing then ChunkProcessing.ZarrAccess.ReadOnly
                elif backend = "close" then ChunkProcessing.ZarrAccess.Close
                else ChunkProcessing.ZarrAccess.SyncAll
            let a = new ChunkProcessing.ZarrArray(Path.Combine(path,"0"),mode)
            let expected = if size = 1 then "uint8" else "uint16"
            if a.Shape.ToArray() <> [|1UL;1UL;uint64 layout[0];uint64 layout[1];uint64 layout[2]|] ||
               a.Chunks.ToArray() <> [|1UL;1UL;uint64 layout[3];uint64 layout[4];uint64 layout[5]|] ||
               a.DataType <> expected then failwith "Unexpected array metadata"
            Some a
"""
        + text[member:]
    )
    begin = text.index("            let pin = GCHandle.Alloc")
    end = text.index("    interface IDisposable", begin)
    text = (
        text[:begin]
        + """
            let indices = MemoryMarshal.Cast<int64,uint64>(ReadOnlySpan<int64>(key))
            if writing then handle.Value.WriteChunk(indices,ReadOnlySpan<byte>(data,0,length))
            else handle.Value.ReadChunkInto(indices,Span<byte>(data,0,length))

"""
        + text[end:]
    )
    return text.replace(
        "if handle <> 0n then probe_drop handle",
        "handle |> Option.iter (fun a -> a.Dispose())",
    )


def run(work):
    refs = [
        "Chunk.Core",
        "StackProcessing",
        "StackProcessing.Core",
        "SlimPipeline",
        "StackProcessing.Cost",
        "ZarrNET",
    ]
    xml = "".join(
        f'<Reference Include="{name}"><HintPath>{escape(str(HOST / (name + ".dll")))}</HintPath></Reference>'
        for name in refs
    )
    project = escape(str(ROOT / "bindings/dotnet/ChunkProcessing.csproj"))
    (work / "Program.fs").write_text(adapt((BENCH / "Program.fs").read_text()))
    (work / "ZarrPathBench.fsproj").write_text(f"""
<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup><OutputType>Exe</OutputType><TargetFramework>net10.0</TargetFramework></PropertyGroup>
  <ItemGroup><Compile Include="Program.fs"/><ProjectReference Include="{project}"/>{xml}</ItemGroup>
</Project>""")
    subprocess.run(
        [
            "dotnet",
            "build",
            "-c",
            "Release",
            "--artifacts-path",
            str(work / "artifacts"),
            "-p:NuGetAudit=false",
            "-p:UseSharedCompilation=false",
            "--disable-build-servers",
        ],
        cwd=work,
        stdout=sys.stderr,
        check=True,
    )
    out = work / "artifacts/bin/ZarrPathBench/release"
    # Use the host's runtime dependencies, leaving the two rebuilt assemblies intact.
    for dll in HOST.glob("*.dll"):
        if not (out / dll.name).exists():
            shutil.copyfile(dll, out / dll.name)
    shutil.copyfile(HOST / "ZarrPathBench.deps.json", out / "ZarrPathBench.deps.json")
    prefix, ext = (
        ("", "dll")
        if os.name == "nt"
        else ("lib", "dylib" if sys.platform == "darwin" else "so")
    )
    for lib in ["ffi", "zarr"]:
        filename = f"{prefix}chunkprocessing_{lib}.{ext}"
        src = TARGET / filename
        if not src.exists() and lib == "ffi":
            src = ROOT / "target/release" / filename
        shutil.copyfile(src, out / filename)
    env = dict(
        os.environ,
        DOTNET_TieredCompilation=os.environ.get("DOTNET_TieredCompilation", "0"),
        ZARR_BENCH_DLL=str(out / "ZarrPathBench.dll"),
        CARGO_TARGET_DIR=str(work / "native"),
    )
    subprocess.run(
        [sys.executable, "-B", str(BENCH / "compare.py"), *sys.argv[1:]],
        cwd=work,
        env=env,
        check=True,
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        run(Path(tmp))
