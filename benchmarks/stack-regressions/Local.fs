// The shim supplies preallocated output planes. Only the numerical loops,
// local maps and union-find from the pinned F# reference are timed.
open System
open System.Diagnostics
open System.IO
open System.Runtime.InteropServices

type Chunk<'T> = { Size:uint64*uint64*uint64; Data:'T[] }
module Chunk =
    let mutable available : Chunk<uint32>[] = [||]
    let mutable cursor = 0
    let create<'T> size =
        let c = available[cursor]
        cursor <- cursor + 1
        if c.Size <> size then failwith "shape mismatch"
        c
    let span<'T> (c:Chunk<'T>) = c.Data.AsSpan()
    let decRef _ = ()

// EXTRACT

let time side visit name f =
    let before = GC.GetAllocatedBytesForCurrentThread()
    let start = Stopwatch.GetTimestamp()
    let result = f()
    let ns = int64 (float (Stopwatch.GetTimestamp()-start)*1e9/float Stopwatch.Frequency)
    let bytes = GC.GetAllocatedBytesForCurrentThread()-before
    printfn "%d,ramp,%d,%s,%d,%d" side visit name ns bytes
    result

let run (w, first, second) =
    let area = w*w
    let size = uint64 w, uint64 w, 1UL
    let input = List.init (first+second) (fun z ->
        {Size=size; Data=Array.init area (fun i ->
            if (3*(i%w)+5*(i/w)+11*z)%256 >= 128 then 1uy else 0uy)})
    let a,b = List.splitAt first input
    Chunk.available <- Array.init (first+second) (fun _ -> {Size=size; Data=Array.zeroCreate area})
    let expected = File.ReadAllBytes($"target/stack-regressions/{w}.bin")
    for visit in 0..8 do
        Chunk.cursor <- 0
        let left,right = time w visit "local32" (fun () ->
            labelConnectedComponentChunkWindow a,labelConnectedComponentChunkWindow b)
        let stitcher = SlabStitcher()
        let offset = stitcher.Append([],0u,left)
        let next = time w visit "seam" (fun () -> stitcher.Append(left.LabelChunks,offset,right))
        let map,count = time w visit "compact" (fun () -> stitcher.Compact())
        time w visit "remap" (fun () ->
            for c in left.LabelChunks do remapLabels map offset c
            for c in right.LabelChunks do remapLabels map next c)
        for i in 0..Chunk.available.Length-1 do
            let bytes = MemoryMarshal.AsBytes<uint32>(Chunk.available[i].Data.AsSpan())
            if not (bytes.SequenceEqual(expected.AsSpan(i*area*4,area*4))) then
                failwith $"oracle mismatch on plane {i}"
        if visit=8 then eprintfn "w=%d objects=%d" w count

[<EntryPoint>]
let main args =
    let shapes = [(512,22,21);(1024,6,5)]
    (if int args[0]%2=0 then shapes else List.rev shapes) |> List.iter run
    0
