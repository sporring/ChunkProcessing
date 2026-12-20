// Explicit reference refresh against the built StackProcessing public stages.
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

let run (stage:SlimPipeline.Stage<'a,'b>) input =
    (stage.Build()).Apply false (AsyncSeq.ofSeq [input])
    |> AsyncSeq.toArrayAsync |> Async.RunSynchronously |> Array.exactlyOne

let chunk (data:byte[]) =
    let p = Chunk.create<byte> (256UL,256UL,1UL)
    data.AsSpan().CopyTo(Chunk.span p)
    p

let checkMask (expected:Chunk<byte>) (actual:byte[]) =
    try
        if not ((Chunk.span expected).SequenceEqual(actual)) then failwith "Mask mismatch"
    finally Chunk.decRef expected

let a = Array.init 65536 (fun i -> byte (i >>> 8))
let b = Array.init 65536 byte
let dst = Array.zeroCreate<byte> a.Length
for op,stage in [Logic.And,StackProcessing.maskAnd; Logic.Or,StackProcessing.maskOr; Logic.Xor,StackProcessing.maskXor] do
    Native.LogicInto(op, ReadOnlySpan a, ReadOnlySpan b, dst.AsSpan())
    checkMask (run stage (chunk a, chunk b)) dst
Native.NotInto(ReadOnlySpan b,dst.AsSpan())
checkMask (run StackProcessing.maskNot (chunk b)) dst
// The pairwise difference stage is private. Compare its truth table here.
Native.LogicInto(Logic.Difference, ReadOnlySpan a, ReadOnlySpan b, dst.AsSpan())
for i in 0..65535 do
    if dst[i] <> (if a[i]<>0uy && b[i]=0uy then 1uy else 0uy) then failwith "Difference"

let basis:VectorizedMatrix =
    { Rows=3u; Columns=3u; Values=[1.23; 2.5; -3.4; 4.1; -5.3; 6.7; 0.; 8.2; 9.] }
let weights = basis.Values |> List.map float32 |> List.toArray
let input (p:Chunk<float32>) : ReadOnlySpan<float32> = Span<float32>.op_Implicit(Chunk.span p)
let rng = Random(42)
for n in [1;31;131;65537] do
    let shape = uint64 n,1UL,1UL
    let components = Array.init 3 (fun _ ->
        let p = Chunk.create<float32> shape
        let span = Chunk.span p
        for i in 0..n-1 do span[i] <- float32 (2. * rng.NextDouble() - 1.)
        p)
    let vector = Chunk.toVectorImage (List.ofArray components)
    Array.iter Chunk.decRef components
    let output = Array.init 3 (fun _ -> Array.zeroCreate<float32> n)
    try
        Native.SquaredMagnitudeInto(input components[0],input components[1],input components[2],output[0].AsSpan())
        let norm = run StackProcessing.vectorMagnitudeSquaredFloat32 (Chunk.incRefVector vector)
        try
            if not ((Chunk.span norm).SequenceEqual(output[0])) then failwithf "Squared magnitude N=%d" n
        finally Chunk.decRef norm
        Native.Project3Into(input components[0],input components[1],input components[2],ReadOnlySpan weights,
                            output[0].AsSpan(),output[1].AsSpan(),output[2].AsSpan())
        let rotated = run (StackProcessing.projectVectorBasis basis) (Chunk.incRefVector vector)
        try
            for i in 0..2 do
                if not ((Chunk.span rotated.Components[i]).SequenceEqual(output[i])) then
                    failwithf "Projection N=%d row=%d" n i
        finally Chunk.decRefVector rotated
    finally Chunk.decRefVector vector
    if components |> Array.exists (fun p -> p.RefCount.Value<>0) then failwith "Retained component"

printfn "Masks, squared magnitude and all projection rows matched exactly"
