// Exercise the public stages, including their native loops and plane windows.
#r "FSharp.Control.AsyncSeq.dll"
#r "AsyncSeqExtensions.dll"
#r "SlimPipeline.dll"
#r "Chunk.Core.dll"
#r "StackProcessing.Cost.dll"
#r "StackProcessing.Core.dll"
#r "StackProcessing.dll"

open System
open System.IO
open System.Text.Json
open FSharp.Control
open StackCore

let fixture = File.ReadAllText(Path.Combine(__SOURCE_DIRECTORY__,"../../tests/fixtures/label-bridge.json")) |> JsonSerializer.Deserialize<JsonElement>
let mask = fixture.GetProperty("mask").Deserialize<int[]>() |> Array.map byte
let labels = fixture.GetProperty("labels").Deserialize<uint32[]>()
let run (stage:SlimPipeline.Stage<Chunk<byte>, Chunk<'T>>) =
    let input = Array.init 3 (fun z ->
        let p = Chunk.create<byte> (3UL,3UL,1UL)
        mask.AsSpan(9*z,9).CopyTo(Chunk.span p)
        p)
    let out = (stage.Build()).Apply false (AsyncSeq.ofSeq input) |> AsyncSeq.toArrayAsync |> Async.RunSynchronously
    try
        out |> Array.collect (fun p -> (Chunk.span p).ToArray())
    finally
        Array.iter Chunk.decRef out
        if input |> Array.exists (fun p -> p.RefCount.Value<>0) then failwith "Retained input"

for workers in [1;2] do
    StackProcessing.setWorkers workers
    for depth in [1;2;3] do
        let actual = run (StackProcessing.connectedComponents depth)
        if actual<>labels then failwithf "Labels at depth %d: %A" depth actual
        let distance = run (StackProcessing.signedDistanceBand 2u (uint depth))
        for i in 0..26 do
            let x,y,z = i%3,i/3%3,i/9
            let mutable best = if mask[i]<>0uy && z<>1 then 1 else 4
            for j in 0..26 do
                if (mask[i]=0uy)<>(mask[j]=0uy) then
                    best <- min best (pown (x-j%3) 2 + pown (y-j/3%3) 2 + pown (z-j/9) 2)
            let expected = if best>=4 then Single.NaN else sqrt(float32 best)*(if mask[i]=0uy then 1.f else -1.f)
            let value = distance[i]
            if not ((Single.IsNaN expected && Single.IsNaN value) || abs(expected-value)<1e-5f) then
                failwithf "Distance %d at depth %d: %g vs %g" i depth value expected
printfn "Labels and signed distances passed for two worker counts and three partitions"
