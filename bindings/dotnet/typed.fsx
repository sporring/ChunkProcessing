open System
open System.IO
open System.Text.Json
open ChunkProcessing

let check ok = if not ok then failwith "Typed span contract failed"
let rejects f =
    try f(); failwith "Expected invalid arguments"
    with :? ArgumentException -> ()
let data = JsonSerializer.Deserialize<JsonElement>(File.ReadAllText(Path.Combine(__SOURCE_DIRECTORY__, "../../tests/fixtures/typed-spans.json")))
let values<'T> (key:string) = data.GetProperty(key).Deserialize<'T[]>()
let x = values<int> "samples"
let edges = values<double> "left_edges"
let counts = values<uint64> "seed"
for i in 0..x.Length-1 do
    Native.AccumulateBinnedInto(ReadOnlySpan<int>(x,i,1),ReadOnlySpan edges,counts.AsSpan())
check (counts = values<uint64> "counts")
Native.AccumulateBinnedInto(ReadOnlySpan<int>.Empty,ReadOnlySpan edges,counts.AsSpan())
rejects(fun () -> Native.AccumulateBinnedInto(ReadOnlySpan x,ReadOnlySpan [|1.;1.;2.;3.|],counts.AsSpan()))
check (counts = values<uint64> "counts")
try
    Native.AccumulateBinnedInto(ReadOnlySpan x,ReadOnlySpan [|0.|],[|UInt64.MaxValue|].AsSpan())
    failwith "Expected overflow"
with :? OverflowException -> ()

let bytes key = values<int> key |> Array.map byte
let ramp = bytes "ramp"
let dst = Array.create (ramp.Length+2) 99uy
Native.StretchInto(ReadOnlySpan ramp,0.,6.,3.,0.,dst.AsSpan(1,ramp.Length))
check (dst[1..ramp.Length] = bytes "inverted_0_6_to_3_0" && dst[0]=99uy && dst[ramp.Length+1]=99uy)
rejects(fun () -> Native.StretchInto(ReadOnlySpan ramp,0.,6.,3.,0.,ramp.AsSpan()))
rejects(fun () -> Native.StretchInto(ReadOnlySpan ramp,1.,1.,3.,0.,dst.AsSpan(1,ramp.Length)))
check (ramp = bytes "ramp")
let levels = values<uint32> "stretch_u32"
let identity = Array.zeroCreate<uint32> levels.Length
Native.StretchInto(ReadOnlySpan levels,0.,float UInt32.MaxValue,0.,float UInt32.MaxValue,identity.AsSpan())
check (identity = levels)
let low = values<int> "stretch_i32"
let reversed = Array.zeroCreate<int> low.Length
Native.StretchInto(ReadOnlySpan low,float low[0],float low[2],1.,-1.,reversed.AsSpan())
check (reversed = [|1;0;-1|])
let close = values<double> "stretch_f64"
let fraction = Array.zeroCreate<double> close.Length
Native.StretchInto(ReadOnlySpan close,close[0],close[2],0.,1.,fraction.AsSpan())
check (fraction = [|0.;0.5;1.|])
let signed = Array.zeroCreate<int> 5
Native.CastInto(ReadOnlySpan [|Double.NaN;-2.5;1.5;16777217.;Double.PositiveInfinity|],signed.AsSpan())
check (signed=[|0;-2;2;16777217;Int32.MaxValue|])
let s = Native.StatisticsOf(ReadOnlySpan [|1e15;1e15+0.125;1e15+0.25|])
check (s.Variance=0.015625 && s.Count=3UL)
let sum = [|-16777216.f|]
Native.AccumulateProjection(ReadOnlySpan [|16777217u|],Projection.Identity,sum.AsSpan())
check (sum[0]=0.f)

// Resolve every concrete cast once in this test, then call the typed delegate.
type Cast<'T,'U> = delegate of ReadOnlySpan<'T> * Span<'U> -> unit
let resolve<'D when 'D :> Delegate> name =
    let signature = typeof<'D>.GetMethod("Invoke").GetParameters() |> Array.map (fun p -> p.ParameterType)
    typeof<Native>.GetMethod(name,signature).CreateDelegate<'D>()
type Stretch<'T,'U> = delegate of ReadOnlySpan<'T> * double * double * double * double * Span<'U> -> unit
let pair<'T,'U> () =
    let stretch = resolve<Stretch<'T,'U>> "StretchInto"
    let ramp = Array.init 37 (fun i -> Convert.ChangeType(i,typeof<'T>) :?> 'T)
    let target = Array.create 39 (Convert.ChangeType(99,typeof<'U>) :?> 'U)
    stretch.Invoke(ReadOnlySpan ramp,0.,36.,72.,0.,target.AsSpan(1,37))
    for i in 0..38 do check (Convert.ToInt32(box target[i]) = (if i=0 || i=38 then 99 else 74-2*i))

    if typeof<'T> <> typeof<'U> then
        let convert = resolve<Cast<'T,'U>> "CastInto"
        let output = Array.copy target
        convert.Invoke(ReadOnlySpan ramp,output.AsSpan(1,37))
        for i in 0..38 do check (Convert.ToInt32(box output[i]) = (if i=0 || i=38 then 99 else i-1))

        // Every mixed pair agrees when both stages are exact. Exercise
        // fractional and clipped maps on the unconditional fusion pairs.
        let map = resolve<Stretch<'T,'T>> "StretchInto"
        let mid = Array.zeroCreate<'T> ramp.Length
        let compare lo hi start finish =
            stretch.Invoke(ReadOnlySpan ramp,lo,hi,start,finish,target.AsSpan(1,37))
            map.Invoke(ReadOnlySpan ramp,lo,hi,start,finish,mid.AsSpan())
            convert.Invoke(ReadOnlySpan mid,output.AsSpan(1,37))
            check (Array.forall2 (fun x y -> Object.Equals(x,y)) target output)
        compare 0. 32. 64. 0.
        let safe =
            match typeof<'T>.Name, typeof<'U>.Name with
            | "Double", _ -> true
            | ("Single" | "Int32"), ("SByte" | "Byte" | "Int16" | "UInt16") -> true
            | "UInt32", ("Byte" | "UInt16") -> true
            | "Int16", ("SByte" | "Byte") -> true
            | "UInt16", "Byte" -> true
            | _ -> false
        if safe then
            compare 1. 33. 255. 0.
            compare 1. 33. 0.5 16.5
            compare 1. 33. -1e10 1e10

type Stats<'T> = delegate of ReadOnlySpan<'T> -> Statistics
type Project<'T> = delegate of ReadOnlySpan<'T> * Projection * Span<float32> -> unit
type Binned<'T> = delegate of ReadOnlySpan<'T> * ReadOnlySpan<double> * Span<uint64> -> unit
let casts<'T> () =
    let input = Array.init 5 (fun i -> Convert.ChangeType(i,typeof<'T>) :?> 'T)
    let stats = resolve<Stats<'T>> "StatisticsOf"
    let s = stats.Invoke(ReadOnlySpan input)
    check (s.Count=5UL && s.Mean=2. && s.Variance=2.5)
    let project = resolve<Project<'T>> "AccumulateProjection"
    let acc = Array.create 5 1.f
    project.Invoke(ReadOnlySpan input,Projection.Square,acc.AsSpan())
    check (acc=[|1.f;2.f;5.f;10.f;17.f|])
    let bin = resolve<Binned<'T>> "AccumulateBinnedInto"
    let b = Array.create 4 1UL
    bin.Invoke(ReadOnlySpan input,ReadOnlySpan edges,b.AsSpan())
    check (b=[|1UL;4UL;3UL;1UL|])
    let stretch = resolve<Stretch<'T,'T>> "StretchInto"
    let output = Array.zeroCreate<'T> 5
    stretch.Invoke(ReadOnlySpan input,0.,4.,4.,0.,output.AsSpan())
    for i in 0..4 do check (Convert.ToInt32(box output[i])=4-i)
    pair<'T,byte>(); pair<'T,sbyte>(); pair<'T,uint16>(); pair<'T,int16>()
    pair<'T,uint32>(); pair<'T,int>(); pair<'T,float32>(); pair<'T,double>()
casts<byte>(); casts<sbyte>(); casts<uint16>(); casts<int16>()
casts<uint32>(); casts<int>(); casts<float32>(); casts<double>()

let floats = [|Single.NegativeInfinity;0.5f;1.5f;2.5f;300.f;Single.PositiveInfinity;Single.NaN|]
let pixels = Array.create 9 77uy
Native.StretchInto(ReadOnlySpan floats,0.,300.,0.,300.,pixels.AsSpan(1,7))
check (pixels=[|77uy;0uy;0uy;2uy;2uy;255uy;255uy;0uy;77uy|])
for bound in [0.;Double.NaN;Double.PositiveInfinity] do
    rejects(fun () -> Native.StretchInto(ReadOnlySpan floats,0.,bound,0.,1.,pixels.AsSpan(1,7)))
rejects(fun () -> Native.StretchInto(ReadOnlySpan floats,0.,1.,0.,1.,pixels.AsSpan()))
rejects(fun () -> Native.StretchInto(ReadOnlySpan floats,0.,1.,0.,1.,
    System.Runtime.InteropServices.MemoryMarshal.AsBytes(floats.AsSpan()).Slice(1,7)))
check (pixels=[|77uy;0uy;0uy;2uy;2uy;255uy;255uy;0uy;77uy|])

let exercise () =
    let bins = Array.zeroCreate<uint64> edges.Length
    let img = Array.create 257 2us
    let d = Array.zeroCreate<uint16> img.Length
    let a = Array.zeroCreate<float32> img.Length
    let run () =
        Native.AccumulateBinnedInto(ReadOnlySpan img,ReadOnlySpan edges,bins.AsSpan())
        Native.StretchInto(ReadOnlySpan img,0.,4.,0.,10.,d.AsSpan())
        Native.StretchInto(ReadOnlySpan img,0.,4.,0.,10.,a.AsSpan())
        Native.CastInto(ReadOnlySpan img,a.AsSpan())
        Native.AccumulateProjection(ReadOnlySpan img,Projection.Square,a.AsSpan())
        let stats = Native.StatisticsOf(ReadOnlySpan img)
        check (stats.Mean=2. && d[256]=5us && a[256]=6.f)
    for i in 1..100 do run()
    let before = GC.GetAllocatedBytesForCurrentThread()
    for i in 1..100 do run()
    check (GC.GetAllocatedBytesForCurrentThread()=before)
    check (bins[1]=200UL*257UL)
System.Threading.Tasks.Parallel.For(0,4,fun _ -> exercise()) |> ignore
printfn "Typed spans, all cast pairs, guard and allocation checks passed"
