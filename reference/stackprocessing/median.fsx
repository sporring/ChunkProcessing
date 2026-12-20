// Optional parity probe. Use the original F# stages with the actual Chunk pool.
#r "FSharp.Control.AsyncSeq.dll"
#r "AsyncSeqExtensions.dll"
#r "SlimPipeline.dll"
#r "Chunk.Core.dll"
#r "StackProcessing.Cost.dll"
#r "StackProcessing.Core.dll"
#r "StackProcessing.dll"
open System
open StackCore
open FSharp.Control
open ChunkProcessing

if Environment.GetEnvironmentVariable("STACKPROCESSING_BACKEND") <> "stack" then
    failwith "Set STACKPROCESSING_BACKEND=stack to run original stages"

let compare (w,h,d,r) (sample:int -> 'T) (stage:SlimPipeline.Stage<Chunk<'T>,Chunk<'T>>)
            (apply:Shape3 -> uint64 -> Plane[] -> uint32 -> Chunk<'T> -> 'T[] -> unit) =
    let size = uint64 w, uint64 h, 1UL
    let shape = Shape3(uint64 d,uint64 h,uint64 w)
    let input = Array.init d (fun z ->
        let p = Chunk.create<'T> size
        let span = Chunk.span p
        for i in 0..w*h-1 do span[i] <- sample (z*w*h+i)
        p)
    let output = Chunk.create<'T> size
    try
        let stream = input |> Seq.map (fun p -> Chunk.incRef p |> ignore; p)
        let expected = (stage.Build()).Apply false (AsyncSeq.ofSeq stream)
                       |> AsyncSeq.toArrayAsync |> Async.RunSynchronously
        try
            if expected.Length <> d then failwith "Wrong depth"
            let struct(_,_,length) = Native.MedianRequirementsFor(shape,0UL,uint32 r)
            let scratch = Array.zeroCreate<'T> length
            for z in 0..d-1 do
                let struct(first,count,_) = Native.MedianRequirementsFor(shape,uint64 z,uint32 r)
                let planes = Array.init count (fun i ->
                    let k = int first + i
                    Plane(uint64 k,input[k].Bytes,input[k].ByteLength))
                apply shape (uint64 z) planes (uint32 r) output scratch
                let historical = (Chunk.span expected[z]).ToArray()
                let wanted =
                    if w=1 && h=1 && d=1 && r>0 then
                        if historical <> [|Unchecked.defaultof<'T>|] then
                            failwith "Recheck the original zero-extended singleton rule"
                        [|sample 0|]
                    else historical
                if expected[z].Size <> size || (Chunk.span output).ToArray() <> wanted then
                    failwithf "Mismatch %A %dx%dx%d z=%d r=%d" typeof<'T> w h d z r
        finally Array.iter Chunk.decRef expected
        if input |> Array.exists (fun p -> p.RefCount.Value<>1) then failwith "Retained input"
        for z in 0..d-1 do
            let a = Chunk.span input[z]
            for i in 0..w*h-1 do
                if a[i] <> sample (z*w*h+i) then failwith "Modified input"
    finally
        Chunk.decRef output
        Array.iter Chunk.decRef input

for workers in [1;3] do
    StackProcessing.setWorkers workers
    for (w,h,d,r) in [1,1,1,1; 7,3,2,4; 13,11,7,0; 13,11,7,1; 13,11,7,2; 13,11,7,3] do
        let dims = w,h,d,r
        compare dims (fun i -> byte (i*37)) (StackProcessing.medianUInt8 r)
            (fun s z p radius dst work -> Native.MedianPlaneInto(s,z,ReadOnlySpan p,radius,Chunk.span dst,work.AsSpan()))
        compare dims (fun i -> uint16 (i*12347)) (StackProcessing.medianUInt16 r)
            (fun s z p radius dst work -> Native.MedianPlaneInto(s,z,ReadOnlySpan p,radius,Chunk.span dst,work.AsSpan()))
        compare dims (fun i -> i*7919%1447-719) (StackProcessing.medianInt32 r)
            (fun s z p radius dst work -> Native.MedianPlaneInto(s,z,ReadOnlySpan p,radius,Chunk.span dst,work.AsSpan()))
        compare dims (fun i -> float32 (i*31%53-26)/11.f) (StackProcessing.medianFloat32 r)
            (fun s z p radius dst work -> Native.MedianPlaneInto(s,z,ReadOnlySpan p,radius,Chunk.span dst,work.AsSpan()))
    printfn "20 median comparisons and 4 singleton policy checks passed with %d reference workers" workers
