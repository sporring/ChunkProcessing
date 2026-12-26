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
let pair<'T,'U> () =
    if typeof<'T> <> typeof<'U> then
        let convert = resolve<Cast<'T,'U>> "CastInto"
        let input = Array.init 37 (fun i -> Convert.ChangeType(i,typeof<'T>) :?> 'T)
        let output = Array.create 39 (Convert.ChangeType(99,typeof<'U>) :?> 'U)
        convert.Invoke(ReadOnlySpan input,output.AsSpan(1,37))
        for i in 0..38 do check (Convert.ToInt32(box output[i]) = (if i=0 || i=38 then 99 else i-1))
type Stats<'T> = delegate of ReadOnlySpan<'T> -> Statistics
type Project<'T> = delegate of ReadOnlySpan<'T> * Projection * Span<float32> -> unit
type Binned<'T> = delegate of ReadOnlySpan<'T> * ReadOnlySpan<double> * Span<uint64> -> unit
type Stretch<'T> = delegate of ReadOnlySpan<'T> * double * double * double * double * Span<'T> -> unit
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
    let stretch = resolve<Stretch<'T>> "StretchInto"
    let output = Array.zeroCreate<'T> 5
    stretch.Invoke(ReadOnlySpan input,0.,4.,4.,0.,output.AsSpan())
    for i in 0..4 do check (Convert.ToInt32(box output[i])=4-i)
    pair<'T,byte>(); pair<'T,sbyte>(); pair<'T,uint16>(); pair<'T,int16>()
    pair<'T,uint32>(); pair<'T,int>(); pair<'T,float32>(); pair<'T,double>()
casts<byte>(); casts<sbyte>(); casts<uint16>(); casts<int16>()
casts<uint32>(); casts<int>(); casts<float32>(); casts<double>()

let exercise () =
    let bins = Array.zeroCreate<uint64> edges.Length
    let img = Array.create 257 2us
    let d = Array.zeroCreate<uint16> img.Length
    let a = Array.zeroCreate<float32> img.Length
    let run () =
        Native.AccumulateBinnedInto(ReadOnlySpan img,ReadOnlySpan edges,bins.AsSpan())
        Native.StretchInto(ReadOnlySpan img,0.,4.,0.,10.,d.AsSpan())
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
