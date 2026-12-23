"""Use the published numerical NuGet package, with the original Stream driver."""

import csv
import os
import subprocess
import sys

from record import BENCH, OUT, RAW, launch, sha, verify_source


def build():
    project = OUT / "fft"
    project.mkdir(exist_ok=True)
    source = (BENCH / "fft/Program.cs").read_text()
    # Keep numerical calls and times identical. Add a digest during untimed checking.
    source = source.replace(
        "double diff = 0, norm = 0;\n        for (int i = 0; i < n;",
        "ulong hash = 0;\n        double diff = 0, norm = 0;\n        for (int i = 0; i < n;",
    )
    source = source.replace(
        "double x = Sample(i,j)",
        "hash = unchecked((hash ^ BitConverter.SingleToUInt32Bits(plane[j])) * 1099511628211UL);\n                double x = Sample(i,j)",
    )
    source = source.replace(
        "{ms*inverse:F3},{allocated},{4*work.Length},{table.Length}",
        "{ms*inverse:F3},{allocated},{4*work.Length},{table.Length},{hash:x16},{Math.Sqrt(diff/norm):R}",
    )
    (project / "Program.cs").write_text(source)
    (project / "ReleaseFFT.csproj").write_text("""<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup>
    <TargetFramework>net10.0</TargetFramework>
    <OutputType>Exe</OutputType>
    <NuGetAudit>false</NuGetAudit>
  </PropertyGroup>
  <ItemGroup><PackageReference Include="ChunkProcessing" Version="[0.1.0]" /></ItemGroup>
</Project>""")
    feed = os.environ.get("CP_FEED", "https://api.nuget.org/v3/index.json")
    subprocess.run(
        ["dotnet", "restore", "--source", feed, "--packages", str(OUT / "packages")],
        cwd=project,
        check=True,
    )
    subprocess.run(
        ["dotnet", "build", "-c", "Release", "--no-restore"], cwd=project, check=True
    )
    assembly = project / "bin/Release/net10.0"
    files = [
        *list((OUT / "packages/chunkprocessing/0.1.0").glob("*.nupkg")),
        assembly / "ChunkProcessing.dll",
        *assembly.glob("runtimes/*/native/*"),
    ]
    (RAW / "fft.sha256").write_text(
        "".join(f"{sha(f)}  {f.relative_to(OUT)}\n" for f in files)
    )


def verify(text, side, layout):
    samples = []
    errors = []
    digests = set()
    for line in csv.reader(text.splitlines()[1:]):
        n, batch, i, fwd, inv, managed, scratch, table, digest, error = line
        if (
            int(n) != side
            or batch != str(layout == "batch")
            or int(i) != len(samples)
            or not float(error) < 2e-5
        ):
            raise ValueError(line)
        digests.add(digest)
        errors.append(float(error))
        samples.append(
            {
                "warmup": int(i == "0"),
                "call_ms": fwd,
                "inverse_ms": inv,
                "managed_bytes": managed,
                "scratch_bytes": scratch,
                "table_bytes": table,
                "checksum": digest,
                "copied_bytes": (
                    16 * side**2 * (1 + side // 2) if layout == "batch" else 0
                ),
            }
        )
    if len(samples) != 4 or len(digests) != 1:
        raise ValueError("FFT round count or digest")
    return samples, (
        "Program.cs Sample",
        "relative L2 < 2e-5",
        side**3,
        digests.pop(),
        "four round trips, relative errors " + " ".join(map(str, errors)),
    )


if __name__ == "__main__":
    verify_source()
    if sys.argv[1] == "build":
        build()
    else:
        dll = OUT / "fft/bin/Release/net10.0/ReleaseFFT.dll"
        n = int(sys.argv[1])
        for rep in range(3):
            for j, mode in enumerate(("planes", "batch")[:: (-1) ** rep]):
                launch(
                    "FFT",
                    "roundtrip",
                    "dotnet",
                    mode,
                    n,
                    n,
                    "",
                    rep,
                    j,
                    ["dotnet", dll, mode, str(n)],
                    verify,
                    side=n,
                    layout=mode,
                )
