"""Extract only the measured F# routines from the read-only, pinned StackProcessing reference."""
from pathlib import Path
import subprocess as sp

rev = "6da38c0c40afdb518438ac85ae920bd9b3b6a846"
work = Path("target/stack-regressions/fsharp")
work.mkdir(exist_ok=True)


def extract(file, start, end):
    text = sp.check_output(["git", "-C", "../stackProcessing", "show",
                            f"{rev}:src/{file}.fs"], text=True)
    i = text.index(start)
    return text[i:text.index(end, i)]


uf = extract("Chunk/Chunk", "type DenseUInt32UnionFind", "let create<'T")
sauf = extract("StackProcessing.Core/StackConnectedComponents",
               "type private ConnectedComponentChunkWindow", "let private stitchConnected")
driver = Path(__file__).with_name("Local.fs").read_text()
(work / "Local.fs").write_text(driver.replace("// EXTRACT", uf + "\n" + sauf))
(work / "Local.fsproj").write_text("""<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup>
    <TargetFramework>net10.0</TargetFramework>
    <OutputType>Exe</OutputType>
  </PropertyGroup>
  <ItemGroup><Compile Include="Local.fs" /></ItemGroup>
</Project>""")
