// Run with the matched Release host from bindings/README.md.
#r "Chunk.Core.dll"
#r "ChunkProcessing.dll"
open System
open System.Diagnostics
open System.Globalization
open ChunkProcessing
module K = ChunkCore.ChunkFunctions
CultureInfo.CurrentCulture <- CultureInfo.InvariantCulture

let measure name n (routes:(string*(unit -> Chunk.Chunk<uint16>))[]) =
    let samples = Array.init routes.Length (fun _ -> ResizeArray<float>())
    let allocations = Array.zeroCreate<int64> routes.Length
    for pass in 0..10 do
        let results = ResizeArray<Chunk.Chunk<uint16>>()
        try
            for i in 0..routes.Length-1 do
                let index = if pass%2=0 then i else routes.Length-1-i
                let _,run = routes[index]
                let before = GC.GetAllocatedBytesForCurrentThread()
                let start = Stopwatch.GetTimestamp()
                let result = run()
                let ms = Stopwatch.GetElapsedTime(start).TotalMilliseconds
                let bytes = GC.GetAllocatedBytesForCurrentThread()-before
                results.Add result
                samples[index].Add ms
                if pass>0 then allocations[index] <- allocations[index]+bytes
            if results.Count>1 && not ((Chunk.span results[0]).SequenceEqual(Chunk.span results[1])) then
                failwithf "Unequal output for %s" name
        finally
            for result in results do Chunk.decRef result
    for i in 0..routes.Length-1 do
        let ts = samples[i].ToArray()
        let sorted = Array.sort ts[1..]
        printfn "%s,%d,%s,%.7f,%.7f,%d,%s" name n (fst routes[i]) ts[0]
            ((sorted[4]+sorted[5])/2.) (allocations[i]/10L)
            (ts[1..] |> Array.map (sprintf "%.7f") |> String.concat ",")

let run n =
    let size = uint64 n,1UL,1UL
    let x = Chunk.create<uint16> size
    try
        Random(42).NextBytes(x.Bytes.AsSpan(0,x.ByteLength))
        let rented (f:Chunk.Chunk<uint16> -> unit) () =
            let dst = Chunk.create<uint16> size
            try
                f dst
                dst
            with _ ->
                Chunk.decRef dst
                reraise()
        let raw () = (Chunk.span x).ToArray()
        let original = raw()
        let keys = Array.init 256 (fun i -> uint16 (i*256))
        let edges = Array.map double keys
        let masses = Array.create 256 4UL
        let dense = Array.init 65536 (fun i -> if i%4096=0 then 2UL else 0UL)
        let compare name counts (host:Chunk.Chunk<uint16> -> Chunk.Chunk<uint16>) apply =
            let prefix = Array.zeroCreate<uint64> (Array.length counts+1)
            let rank = Array.zeroCreate<uint64> counts.Length
            Native.PrepareEqualization(ReadOnlySpan counts,prefix.AsSpan(),rank.AsSpan())
            measure name n [|"host", (fun () -> host x); "rust",rented (apply prefix rank)|]
        compare "dense" dense (K.histogramEqualizationDenseMapper (K.UInt16Counts dense))
            (fun (p:uint64[]) (r:uint64[]) dst ->
                Native.EqualizeDenseInto(Span<uint16>.op_Implicit(Chunk.span x),ReadOnlySpan dense,
                                         ReadOnlySpan p,r.AsSpan(),Chunk.span dst))
        compare "keys" masses (K.histogramEqualizationSparseMapper (Map.ofArray (Array.zip keys masses)))
            (fun (p:uint64[]) (r:uint64[]) dst ->
                Native.EqualizeKeysInto(Span<uint16>.op_Implicit(Chunk.span x),ReadOnlySpan keys,
                                        ReadOnlySpan masses,ReadOnlySpan p,r.AsSpan(),Chunk.span dst))
        compare "bins" masses (K.histogramEqualizationLeftEdgesMapper {LeftEdges=edges;Counts=masses})
            (fun (p:uint64[]) (r:uint64[]) dst ->
                Native.EqualizeBinsInto(Span<uint16>.op_Implicit(Chunk.span x),ReadOnlySpan edges,
                                        ReadOnlySpan masses,ReadOnlySpan p,r.AsSpan(),Chunk.span dst))
        // Compare whole and split outputs. Both timed paths use the same Rust build.
        for mode,lambda in ["normal",0.;"salt",0.;"poisson2",2.;"poisson30",30.;"poisson1e4",1e4] do
            let generate block =
                let rng = RandomGenerator(27UL)
                fun (dst:Chunk.Chunk<uint16>) ->
                    for i in 0..block..n-1 do
                        let count = min block (n-i)
                        let src = Span<uint16>.op_Implicit((Chunk.span x).Slice(i,count))
                        let y = (Chunk.span dst).Slice(i,count)
                        match mode with
                        | "normal" -> Native.AddNormalInto(src,0.,10.,rng,y)
                        | "salt" -> Native.SaltAndPepperInto(src,0.2,0.,65535.,rng,y)
                        | _ -> Native.AddPoissonInto(src,lambda,rng,y)
            measure mode n [|"whole",rented (generate n); "split",rented (generate 251)|]
        if original<>raw() then failwith "Source changed"
    finally Chunk.decRef x

printfn "operation,elements,route,warm_ms,median_ms,managed_bytes,run1,run2,run3,run4,run5,run6,run7,run8,run9,run10"
for n in [257;65536;262144] do run n
