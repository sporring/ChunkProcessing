// Explicit check against StackProcessing public stages using the real Chunk pool.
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
module SP = StackProcessing
if Environment.GetEnvironmentVariable("STACKPROCESSING_BACKEND") <> "stack" then
    failwith "Set STACKPROCESSING_BACKEND=stack to run original stages"
let run (stage:SlimPipeline.Stage<'a,'b>) input =
    (stage.Build()).Apply false (AsyncSeq.ofSeq input)
    |> AsyncSeq.toArrayAsync |> Async.RunSynchronously |> Array.exactlyOne
let chunk (data:'a[]) =
    let p = Chunk.create<'a> (uint64 data.Length,1UL,1UL)
    data.AsSpan().CopyTo(Chunk.span p)
    p
let take p =
    try (Chunk.span p).ToArray()
    finally Chunk.decRef p
let exact name actual expected =
    if actual<>expected then failwithf "%s: %A vs %A" name actual expected
let floats name (actual:float32[]) (expected:float32[]) =
    Array.iteri2 (fun i a b ->
        if not ((Single.IsNaN a && Single.IsNaN b) ||
                BitConverter.SingleToUInt32Bits(a)=BitConverter.SingleToUInt32Bits(b) ||
                (a<>0.f && b<>0.f && Single.IsFinite a && Single.IsFinite b && abs(a-b)<=1e-6f+1e-6f*abs b)) then
            failwithf "%s [%d]: %A vs %A" name i a b) actual expected
let values =
    [|Single.NaN;Single.NegativeInfinity;-400.f;-0.f;0.f;0.5f;1.5f;2.5f;3.5f;254.5f;255.5f
      65534.5f;65535.f;70000.f;Single.PositiveInfinity;2.9f;-2.3f|]
for n in [1;2;3;7;8;15;16;17;31;32;33;131] do
    for shift in 0..values.Length-1 do
        let src = Array.init n (fun i -> values[(i+shift)%values.Length])
        let byteDst,wordDst = Array.zeroCreate<byte> n,Array.zeroCreate<uint16> n
        Native.CastInto(ReadOnlySpan src,byteDst.AsSpan())
        Native.CastInto(ReadOnlySpan src,wordDst.AsSpan())
        exact "byte cast" byteDst (run (SP.cast<float32,byte>) [chunk src] |> take)
        exact "uint16 cast" wordDst (run (SP.cast<float32,uint16>) [chunk src] |> take)
        let wide = Array.zeroCreate<float32> n
        Native.CastInto(ReadOnlySpan byteDst,wide.AsSpan())
        floats "byte widening" wide (run (SP.cast<byte,float32>) [chunk byteDst] |> take)
        Native.CastInto(ReadOnlySpan wordDst,wide.AsSpan())
        floats "uint16 widening" wide (run (SP.cast<uint16,float32>) [chunk wordDst] |> take)
printfn "Cast stages matched at scalar and SIMD tails"

let a = Array.concat [values;[|1.f;0.f;-0.f;3.f|]]
let b = Array.init a.Length (fun i -> if i=3 then 0.f elif i=4 then -0.f else a[(i+5)%a.Length])
let dst = Array.zeroCreate<float32> a.Length
for op,stage in [Arithmetic.Minimum, SP.minOfPair<float32>; Arithmetic.Maximum,SP.maxOfPair<float32>
                 Arithmetic.Add,SP.addPair<float32>;Arithmetic.Subtract,SP.subPair<float32>
                 Arithmetic.Multiply,SP.mulPair<float32>;Arithmetic.DivideIeee,SP.divPair<float32>] do
    Native.ArithmeticInto(op,ReadOnlySpan a,ReadOnlySpan b,dst.AsSpan())
    floats (string op) dst (run stage [chunk a,chunk b] |> take)
for op,stage in [Unary.Sqrt,SP.sqrt<float32>;Unary.Abs,SP.abs<float32>
                 Unary.Log,SP.log<float32>;Unary.Square,SP.squareFloat32] do
    Native.UnaryInto(op, ReadOnlySpan a,dst.AsSpan())
    floats (string op) dst (run stage [chunk a] |> take)
Native.ArithmeticInto(Arithmetic.DivideIeee,1.f,ReadOnlySpan a,dst.AsSpan())
floats "left divide" dst (run (SP.scalarDiv<float32> 1.) [chunk a] |> take)
Native.ArithmeticInto(Arithmetic.Subtract,2.f,ReadOnlySpan a,dst.AsSpan())
floats "left subtract" dst (run (SP.scalarSub<float32> 2.) [chunk a] |> take)
Native.ShiftScaleInto(ReadOnlySpan a,1.f,-0.5f,dst.AsSpan())
floats "shift-scale" dst (run (SP.shiftScale<float32> 1. -0.5) [chunk a] |> take)
for lo,hi in [(-1.,5.);(0.,1.);(-0.,1.);(-1.,0.);(-1.,-0.);(0.,-0.);(-0.,0.)] do
    for v in [0.f;-0.f;Single.NaN] do
        let bounded = Array.append a [|v|]
        let result = Array.zeroCreate<float32> bounded.Length
        Native.ClampInto(ReadOnlySpan bounded,float32 lo,float32 hi,result.AsSpan())
        floats "clamp" result (run (SP.clamp<float32> lo hi) [chunk bounded] |> take)
let mask = Array.zeroCreate<byte> a.Length
for op,stage in [Relation.Equal,SP.equal<float32>;Relation.NotEqual,SP.notEqual<float32>
                 Relation.Greater,SP.greater<float32>;Relation.GreaterEqual,SP.greaterEqual<float32>
                 Relation.Less,SP.less<float32>;Relation.LessEqual,SP.lessEqual<float32>] do
    Native.CompareInto(op,ReadOnlySpan a,ReadOnlySpan b,mask.AsSpan())
    exact (string op) mask (run stage [chunk a,chunk b] |> take)
Native.RangeInto(ReadOnlySpan a,0.f,1.5f,mask.AsSpan())
exact "range" mask (run (SP.thresholdRange<float32> 0. 1.5) [chunk a] |> take)
let pixels = Array.init 256 byte
let target = Array.zeroCreate<byte> pixels.Length
for level in [0uy;1uy;128uy;255uy] do
    Native.ThresholdInto(ReadOnlySpan pixels,level,target.AsSpan())
    exact "threshold" target (run (SP.threshold<byte> (float level)) [chunk pixels] |> take)
printfn "Pointwise stages matched"

let near a b =
    if not (Double.IsFinite a && Double.IsFinite b && abs(a-b)<=1e-10*(1.+abs b)) then
        failwithf "%.16g vs %.16g" a b
let parts = [|[|3.f;-4.f|];[|1.5f;0.f;8.f;2.f;17.f|];[|-11.f|]|]
let stats = run (SP.computeStats<float32>()) (Array.map chunk parts)
let measured = parts |> Array.map (fun x -> Native.StatisticsOf(ReadOnlySpan x)) |> Array.reduce (fun x y -> Native.Merge(x,y))
exact "count" measured.Count stats.NumPixels
for x,y in [measured.Sum,stats.Sum;measured.Min,stats.Min;measured.Max,stats.Max;measured.Mean,stats.Mean
            measured.Variance,stats.Var;measured.StdDev,stats.Std] do near x y
let planes = Array.init 5 (fun j -> Array.init 131 (fun i -> float32 (i*j-100)/11.f))
for name,op in ["identity",Projection.Identity;"abs",Projection.Abs;"square",Projection.Square
                "sqrtabs",Projection.SqrtAbs;"logabs",Projection.LogAbs] do
    let sum = Array.zeroCreate<float32> 131
    for p in planes do Native.AccumulateProjection(ReadOnlySpan p,op,sum.AsSpan())
    floats name sum (run (SP.sumProjection<float32> name) (Array.map chunk planes) |> take)
let mutable state = Moments3()
let vectors = parts |> Array.map (fun x ->
    let y = x |> Array.map (fun v -> v/3.f)
    let z = x |> Array.map (fun v -> v*v)
    Native.UpdateCovariance3(&state,ReadOnlySpan x,ReadOnlySpan y,ReadOnlySpan z)
    let components = [chunk x;chunk y;chunk z]
    let v = Chunk.toVectorImage components
    List.iter Chunk.decRef components
    v)
let expected = run SP.covarianceMatrix vectors
let rows = Array.zeroCreate<double> 9
Native.Covariance3Into(&state,rows.AsSpan())
exact "covariance" (List.ofArray rows) expected.Values
let signed = [|-32768s;-32768s;-1s;0s;1s;32767s|]
let histogram = run (SP.imageHistogramDense<int16>()) [chunk signed]
let bins = Array.zeroCreate<uint64> 65536
Native.HistogramInto(ReadOnlySpan signed,bins.AsSpan())
for i in 0..65535 do
    exact "histogram" bins[i] (histogram.Counts |> Map.tryFind (int16 (i-32768)) |> Option.defaultValue 0UL)
printfn "Statistics, ordered projections, population covariance and signed histogram matched"
