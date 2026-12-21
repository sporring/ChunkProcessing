"""Run an opt-in comparison with StackProcessing's F# sparse loop on shared inputs."""

import argparse
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import dedent, indent

host = Path(__file__).resolve().parents[2] / "stackProcessing/src/Chunk"


def source():
    # Keep model preparation and arithmetic from the matching host. Supply
    # spans directly in place of its chunk rentals and reference counting.
    code = (host / "ChunkReplay.fs").read_text()
    ops = (host / "ChunkScalarOps.fs").read_text()
    clamps = ops[
        ops.index("    let inline clampRoundDoubleToInt64") : ops.index(
            "    let private readRealAsDouble"
        )
    ]
    model = code[
        code.index("    type private ExactEqualizationModel") : code.index(
            "    let private leftEdgeEqualizationModel"
        )
    ]
    helpers = code[
        code.index("    let private convertEqualizedGeneric") : code.index(
            "    let private histogramEqualizationSparseWithModel"
        )
    ]
    func = code[code.index("    let private histogramEqualizationSparseWithModel") :]
    signature = func[: func.index("        (chunk:")].replace(
        "histogramEqualizationSparseWithModel", "apply"
    )
    loop = func[func.index("            for i in") : func.index("            output\n")]
    return (
        """open System
open System.Collections.Generic
open System.Diagnostics
open ChunkProcessing
module ChunkScalarOps =
"""
        + clamps
        + "\n"
        + dedent(model + helpers + signature)
        + """
    (inputPixels:Span<'T>) (outputPixels:Span<'T>) =
    let ordered, indexByValue, cdfBefore, seen, keys, representativeValues, outputMinimum, scale = model
"""
        + indent(dedent(loop), "    ")
        + """
let bench bins n =
    let keys = Array.init bins (fun i -> uint64 i * 4096UL)
    let counts = Array.create bins 1UL
    let prefix = Array.zeroCreate<uint64> (bins+1)
    let rank = Array.zeroCreate<uint64> bins
    Native.PrepareEqualization(ReadOnlySpan counts,prefix.AsSpan(),rank.AsSpan())
    let model = exactEqualizationModel (Array.zip keys counts |> Map.ofArray)
    let src = Array.init n (fun i ->
        if bins=2 then [|0UL;2UL;2048UL;4094UL;4096UL|][i%5]
        else keys[((i%bins)*7919)%bins])
    let expected = src |> Array.map (fun x ->
        if bins=2 then 1024UL+x/2UL
        else (x/4096UL)*4095UL+2048UL - ((x/4096UL)%2UL))
    let dst = Array.zeroCreate<uint64> n
    let legacy () = apply model (src.AsSpan()) (dst.AsSpan())
    let native () = Native.EqualizeKeysInto(ReadOnlySpan src,ReadOnlySpan keys,ReadOnlySpan counts,
                                            ReadOnlySpan prefix,rank.AsSpan(),dst.AsSpan())
    for name,run in ["host",legacy; "native",native] do
        Array.fill dst 0 n 0UL
        let once () =
            let start = Stopwatch.GetTimestamp()
            run()
            Stopwatch.GetElapsedTime(start).TotalMilliseconds
        let first = once()
        if dst<>expected then failwith "Incorrect initial result"
        let warm = once()
        let samples = Array.zeroCreate<float> 7
        let before = GC.GetAllocatedBytesForCurrentThread()
        for i in 0..6 do samples[i] <- once()
        let bytes = GC.GetAllocatedBytesForCurrentThread() - before
        if dst<>expected then failwith "Incorrect final result"
        Array.sortInPlace samples
        printfn "%s,%d,%d,%.6f,%.6f,%.6f,%d" name bins n first warm samples[3] (bytes/7L)
printfn "route,bins,samples,first_ms,warm_ms,median_ms,managed_bytes"
for bins in [2;4096] do
    for n in [257;4096;65536;262144;1048576] do bench bins n
"""
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dll", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as work:
        script = Path(work) / "wide.fsx"
        script.write_text(source())
        subprocess.run(
            [
                "dotnet",
                "fsi",
                "--optimize+",
                f"--reference:{args.dll.resolve()}",
                "--exec",
                str(script),
            ],
            check=True,
            env={**os.environ, "DOTNET_TieredCompilation": "0"},
        )
