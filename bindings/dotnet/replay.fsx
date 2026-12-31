open System
open System.IO
open System.Text.Json
open ChunkProcessing
let check value = if not value then failwith "Replay or noise contract failed"
let rejects f =
    try f(); failwith "Expected invalid arguments"
    with :? ArgumentException -> ()
let data = JsonSerializer.Deserialize<JsonElement>(File.ReadAllText(Path.Combine(__SOURCE_DIRECTORY__, "../../tests/fixtures/replay.json")))
let values<'T> (key:string) = data.GetProperty(key).Deserialize<'T[]>()
let c = values<uint64> "counts"
let x = values<double> "input"
let k = values<double> "coordinates"
let p,r = Array.create 3 99UL,Array.create 2 99UL
rejects(fun () -> Native.PrepareEqualization(ReadOnlySpan c,p.AsSpan(),p.AsSpan(1)))
try
    Native.PrepareEqualization(ReadOnlySpan [|UInt64.MaxValue;1UL|],p.AsSpan(),r.AsSpan())
    failwith "Overflow not reported"
with :? OverflowException -> ()
check (p=[|99UL;99UL;99UL|] && r=[|99UL;99UL|])
for replay in 1..2 do
    Native.PrepareEqualization(ReadOnlySpan c,p.AsSpan(),r.AsSpan())
    check (p=[|0UL;2UL;4UL|] && r=[|0UL;0UL|])
    let output = Array.create 5 77.
    for i in 0..2 do
        Native.EqualizeKeysInto(ReadOnlySpan<double>(x,i,1),ReadOnlySpan k,ReadOnlySpan c,ReadOnlySpan p,r.AsSpan(),output.AsSpan(i+1,1))
    check (output[1..3]=values<double> "sparse" && r=[|0UL;0UL|])
    rejects(fun () -> Native.EqualizeBinsInto(ReadOnlySpan x,ReadOnlySpan k,ReadOnlySpan c,ReadOnlySpan p,r.AsSpan(),x.AsSpan()))
    Native.EqualizeBinsInto(ReadOnlySpan x,ReadOnlySpan k,ReadOnlySpan c,ReadOnlySpan p,r.AsSpan(),output.AsSpan(1,3))
    check (output[1..3]=values<double> "binned" && r=[|1UL;0UL|] && output[0]=77. && output[4]=77.)
    check (x=values<double> "input" && c=values<uint64> "counts")
let checkWorker () =
    let counts = Array.create 256 1UL
    let prefix = Array.zeroCreate<uint64> 257
    let rank = Array.zeroCreate<uint64> 256
    let a = Array.init 259 byte
    let dst = Array.zeroCreate<byte> a.Length
    let rng = RandomGenerator(41UL)
    let run () =
        Native.PrepareEqualization(ReadOnlySpan counts,prefix.AsSpan(),rank.AsSpan())
        Native.EqualizeDenseInto(ReadOnlySpan a,ReadOnlySpan counts,ReadOnlySpan prefix,rank.AsSpan(),dst.AsSpan())
        Native.AddNormalInto(ReadOnlySpan a,0.,3.,rng,dst.AsSpan())
        Native.AddPoissonInto(ReadOnlySpan a,35.,rng,dst.AsSpan())
        Native.SaltAndPepperInto(ReadOnlySpan a,0.4,1.,255.,rng,dst.AsSpan())
    for i in 1..20 do run()
    let before = GC.GetAllocatedBytesForCurrentThread()
    for i in 1..100 do run()
    check (GC.GetAllocatedBytesForCurrentThread()=before)
    let split = Array.zeroCreate<byte> a.Length
    let fresh = RandomGenerator(41UL)
    Native.SaltAndPepperInto(ReadOnlySpan a,0.4,1.,255.,fresh,dst.AsSpan())
    for i in [125;0] do
        let n = if i=0 then 125 else a.Length-i
        Native.SaltAndPepperInto(ReadOnlySpan<byte>(a,i,n),0.4,1.,255.,41UL,uint64 i,split.AsSpan(i,n))
    check (dst=split)
    rejects(fun () -> Native.AddNormalInto(ReadOnlySpan a,0.,1.,0UL,0UL,a.AsSpan()))
    let seeded = RandomGenerator(5UL)
    rejects(fun () -> Native.AddNormalInto(ReadOnlySpan a,0.,1.,seeded,a.AsSpan()))
    rejects(fun () -> Native.AddPoissonInto(ReadOnlySpan a,Double.NaN,seeded,dst.AsSpan()))
    Native.AddPoissonInto(ReadOnlySpan<byte>.Empty,5.,seeded,Span<byte>.Empty)
    Native.AddPoissonInto(ReadOnlySpan a,0.,seeded,dst.AsSpan())
    Native.AddNormalInto(ReadOnlySpan a,1.,0.,seeded,dst.AsSpan())
    Native.SaltAndPepperInto(ReadOnlySpan a,0.,1.,255.,seeded,dst.AsSpan())
    check (a=dst)
    Native.AddPoissonInto(ReadOnlySpan a,35.,5UL,0UL,dst.AsSpan())
    for i in [0;125] do
        let n = if i=0 then 125 else a.Length-i
        Native.AddPoissonInto(ReadOnlySpan<byte>(a,i,n),35.,seeded,split.AsSpan(i,n))
    check (dst=split)
    Native.AddNormalInto(ReadOnlySpan a,0.,3.,seeded,dst.AsSpan())
    Native.AddNormalInto(ReadOnlySpan a,0.,3.,5UL,uint64 a.Length,split.AsSpan())
    check (dst=split)
    Native.SaltAndPepperInto(ReadOnlySpan a,0.2,0.,255.,seeded,dst.AsSpan())
    Native.SaltAndPepperInto(ReadOnlySpan a,0.2,0.,255.,5UL,uint64 (2*a.Length),split.AsSpan())
    check (dst=split)
    let automatic = RandomGenerator()
    Native.AddPoissonInto(ReadOnlySpan a,4.,automatic,dst.AsSpan())
    Native.AddPoissonInto(ReadOnlySpan a,4.,automatic,split.AsSpan())
    check (dst<>split)
System.Threading.Tasks.Parallel.For(0,4,fun _ -> checkWorker()) |> ignore
printfn "Equalization replay, seeded noise, disjoint workers and allocation checks passed"

// Resolve the concrete span overloads in this test only.
type Dense<'T> = delegate of ReadOnlySpan<'T> * ReadOnlySpan<uint64> * ReadOnlySpan<uint64> * Span<uint64> * Span<'T> -> unit
type Coordinates<'T,'K> = delegate of ReadOnlySpan<'T> * ReadOnlySpan<'K> * ReadOnlySpan<uint64> * ReadOnlySpan<uint64> * Span<uint64> * Span<'T> -> unit
type Normal<'T> = delegate of ReadOnlySpan<'T> * double * double * RandomGenerator * Span<'T> -> unit
type Poisson<'T> = delegate of ReadOnlySpan<'T> * double * RandomGenerator * Span<'T> -> unit
type Replace<'T> = delegate of ReadOnlySpan<'T> * double * double * double * RandomGenerator * Span<'T> -> unit
let resolve<'D when 'D :> Delegate> name =
    let signature = typeof<'D>.GetMethod("Invoke").GetParameters() |> Array.map (fun p -> p.ParameterType)
    typeof<Native>.GetMethod(name,signature).CreateDelegate<'D>()

let all<'T> () =
    let convert (i:int) = Convert.ChangeType(i,typeof<'T>) :?> 'T
    let sample = Array.create 10 (convert 10)
    let target = Array.create 12 (convert 99)
    let number i = Convert.ToDouble(box target[i])
    let checkValues expected =
        check (number 0=99. && number 11=99.)
        check (Array.init 10 (fun i -> Convert.ToInt32(box target[i+1])) = expected)
    // Independently calculated Philox outputs for seed and offset zero.
    let normal = resolve<Normal<'T>> "AddNormalInto"
    normal.Invoke(ReadOnlySpan sample,0.,3.,RandomGenerator(0UL),target.AsSpan(1,10))
    checkValues [|16;9;13;11;4;7;12;13;7;9|]
    let poisson = resolve<Poisson<'T>> "AddPoissonInto"
    poisson.Invoke(ReadOnlySpan sample,2.,RandomGenerator(0UL),target.AsSpan(1,10))
    checkValues [|16;14;11;10;11;11;14;11;12;14|]
    let replace = resolve<Replace<'T>> "SaltAndPepperInto"
    replace.Invoke(ReadOnlySpan sample,0.5,2.,24.,RandomGenerator(0UL),target.AsSpan(1,10))
    checkValues [|24;10;2;10;10;24;10;10;24;10|]
    let keyMap = resolve<Coordinates<'T,'T>> "EqualizeKeysInto"
    let binMap = resolve<Coordinates<'T,double>> "EqualizeBinsInto"
    let input = Array.map convert [|0;5;0|]
    let keys = Array.map convert [|0;10|]
    Native.PrepareEqualization(ReadOnlySpan c,p.AsSpan(),r.AsSpan())
    keyMap.Invoke(ReadOnlySpan input,ReadOnlySpan keys,ReadOnlySpan c,ReadOnlySpan p,r.AsSpan(),target.AsSpan(1,3))
    check (number 2=5.)
    binMap.Invoke(ReadOnlySpan input,ReadOnlySpan k,ReadOnlySpan c,ReadOnlySpan p,r.AsSpan(),target.AsSpan(1,3))
    let floats = typeof<'T> = typeof<double> || typeof<'T> = typeof<float32>
    check (Array.init 3 (fun i -> number (i+1)) = (if floats then [|1.25;3.75;1.25|] else [|1.;4.;1.|]))
    if not floats && sizeof<'T> <= 2 then
        let dense = resolve<Dense<'T>> "EqualizeDenseInto"
        let bins = 1 <<< (8*sizeof<'T>)
        let histogram = Array.create bins 1UL
        let prefix,rank = Array.zeroCreate (bins+1),Array.zeroCreate bins
        Native.PrepareEqualization(ReadOnlySpan histogram,prefix.AsSpan(),rank.AsSpan())
        dense.Invoke(ReadOnlySpan sample,ReadOnlySpan histogram,ReadOnlySpan prefix,rank.AsSpan(),target.AsSpan(1,10))
        checkValues (Array.create 10 10)
all<byte>(); all<sbyte>(); all<uint16>(); all<int16>()
all<uint32>(); all<int>(); all<float32>(); all<double>()
printfn "All replay and noise overloads passed"
