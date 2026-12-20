// Compare the new planner against positive-sigma StackProcessing stages.
// Zero is tested independently because the older public API rejects it.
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
    failwith "Use the original StackProcessing backend."

let mutable count = 0
for sigma in [0.1; 0.5; 0.6; 1.; 1.2; 1.5; 2.; 2.1; 2.5; 3.; 5.; 9.5; 15.; 31.] do
    for radius in 0..31 do
        let expected = StackConvolve.gaussianKernel sigma radius
        let pass = Native.PlanGaussianAxis(sigma, Nullable(uint (2*radius+1)))
        if pass.IsIdentity || pass.Radius <> radius || pass.Taps.ToArray() <> expected then
            failwithf "Tap mismatch at sigma %g radius %d" sigma radius
        count <- count + 1

let samples = [|46155us;32012us;29087us|]
let original () =
    let c = Chunk.create<uint16>(3UL,1UL,1UL)
    samples.AsSpan().CopyTo(Chunk.span c)
    let stage = StackProcessing.gaussianFilterXYZ<uint16> 1. None 1. (Some 1u) 1. (Some 1u)
    let o = (stage.Build()).Apply false (AsyncSeq.singleton c) |> AsyncSeq.toArrayAsync |> Async.RunSynchronously |> Array.exactlyOne
    try (Chunk.span o).ToArray()
    finally Chunk.decRef o

let expected = original()
let pass = Native.PlanGaussianAxis(1., Nullable())
let actual = Array.zeroCreate<uint16> samples.Length
let storage = Array.zeroCreate<byte> (samples.Length*2)
Buffer.BlockCopy(samples,0,storage,0,storage.Length)
let planes = [|Plane(0UL,storage,storage.Length)|]
Native.ConvolveAxisPlaneInto(1UL,1UL,3UL,0UL,ReadOnlySpan planes,Axis.X,pass.Taps,actual.AsSpan())
if actual <> expected then failwithf "Dedicated axis %A differs from original %A" actual expected
printfn "%d Gaussian kernels matched. Dedicated UInt16 witness %A" count actual
