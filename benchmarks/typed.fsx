// Use the matched Release host from bindings/README.md. No client rebuilds in timing.
#r "Chunk.Core.dll"
#r "ChunkProcessing.dll"
open System
open System.Diagnostics
open System.Globalization
open ChunkProcessing
module K = ChunkCore.ChunkFunctions
CultureInfo.CurrentCulture <- CultureInfo.InvariantCulture

let check ok = if not ok then failwith "Routes disagree"
let measure name n batch (host:unit->unit) (native:unit->unit) verify =
    let samples = Array.init 2 (fun _ -> ResizeArray<float>())
    let allocations = Array.zeroCreate<int64> 2
    let routes = [|host;native|]
    for pass in 0..10 do
        for r in (if pass%2=0 then [|0;1|] else [|1;0|]) do
            let run = routes[r]
            let before = GC.GetAllocatedBytesForCurrentThread()
            let t = Stopwatch.GetTimestamp()
            for _ in 1..batch do run()
            let elapsed = Stopwatch.GetElapsedTime(t).TotalMilliseconds
            if pass>0 then allocations[r] <- allocations[r]+GC.GetAllocatedBytesForCurrentThread()-before
            samples[r].Add(elapsed / float batch)
        verify()
    for r in 0..1 do
        let a = samples[r].ToArray()
        let sorted = Array.sort a[1..]
        printfn "%s,%d,%d,%s,%.7f,%.7f,%d,%s" name n batch (if r=0 then "baseline" else "typed")
            a[0] ((sorted[4]+sorted[5])/2.) (allocations[r]/int64(10*batch))
            (a[1..] |> Array.map (sprintf "%.7f") |> String.concat ",")

let compareStats (a:K.ChunkStats) (b:Statistics) =
    let near x y = abs(x-y) <= 1e-10*(1.+abs x)
    check (a.NumPixels=b.Count && a.Sum=b.Sum && a.Min=b.Min && a.Max=b.Max &&
           near a.Mean b.Mean && near a.Var b.Variance && near a.Std b.StdDev)

let run n =
    let size = uint64 n,1UL,1UL
    let u8 = Chunk.create<byte> size
    let u16 = Chunk.create<uint16> size
    try
        let rng = Random 42
        rng.NextBytes(u8.Bytes.AsSpan(0,u8.ByteLength))
        rng.NextBytes(u16.Bytes.AsSpan(0,u16.ByteLength))
        let batch = max 1 (1000000/n)
        let mutable h = K.computeStats u8
        let mutable r = Statistics()
        measure "stats_u8" n batch
            (fun () -> h <- K.computeStats u8)
            (fun () -> r <- Native.StatisticsOf(ReadOnlySpan<byte>(u8.Bytes,0,n)))
            (fun () -> compareStats h r)
        measure "stats_u16" n batch
            (fun () -> h <- K.computeStats u16)
            (fun () -> r <- Native.StatisticsOf(Span<uint16>.op_Implicit(Chunk.span u16)))
            (fun () -> compareStats h r)
        let a,b = Array.zeroCreate<float32> n, Array.zeroCreate<float32> n
        measure "cast_u8_f32" n batch
            (fun () -> K.castUInt8SpanToFloat32 (ReadOnlySpan<byte>(u8.Bytes,0,n)) (a.AsSpan()))
            (fun () -> Native.CastInto(ReadOnlySpan<byte>(u8.Bytes,0,n),b.AsSpan()))
            (fun () -> check (a=b))
        Array.Clear a
        Array.Clear b
        measure "square_projection_u16" n batch
            (fun () ->
                let x = Chunk.span u16
                for i in 0..n-1 do
                    let y = double x[i]
                    a[i] <- a[i]+float32(y*y))
            (fun () -> Native.AccumulateProjection(Span<uint16>.op_Implicit(Chunk.span u16),Projection.Square,b.AsSpan()))
            (fun () -> check (a=b))
        for bins in [16;4096] do
            let edges = Array.init bins (fun i -> float i * 65536. / float bins)
            let current : K.LeftEdgeHistogram = { LeftEdges=edges; Counts=Array.zeroCreate bins }
            let counts = Array.zeroCreate<uint64> bins
            measure (sprintf "binned_u16_%d" bins) n (max 1 (100000 / (n+bins)))
                (fun () -> K.addLeftEdgesInto current (K.histogramLeftEdgeCounts edges u16))
                (fun () -> Native.AccumulateBinnedInto(Span<uint16>.op_Implicit(Chunk.span u16), ReadOnlySpan edges, counts.AsSpan()))
                (fun () -> check (current.Counts=counts))
        let output = Array.zeroCreate<uint16> n
        let fused = Array.zeroCreate<uint16> n
        // Same affine kernel, isolate removing both conversions and rentals.
        measure "stretch_u16" n batch
            (fun () ->
                let src = Chunk.create<float32> size
                try
                    let dst = Chunk.create<float32> size
                    try
                        Native.CastInto(Span<uint16>.op_Implicit(Chunk.span u16),Chunk.span src)
                        Native.StretchInto(Span<float32>.op_Implicit(Chunk.span src),512.,60000.,65535.,0.,Chunk.span dst)
                        Native.CastInto(Span<float32>.op_Implicit(Chunk.span dst),output.AsSpan())
                    finally Chunk.decRef dst
                finally Chunk.decRef src)
            (fun () -> Native.StretchInto(Span<uint16>.op_Implicit(Chunk.span u16),512.,60000.,65535.,0.,fused.AsSpan()))
            (fun () -> check (output=fused))
    finally
        Chunk.decRef u8
        Chunk.decRef u16

printfn "operation,elements,batch,route,warm_ms,median_ms,managed_bytes,run1,run2,run3,run4,run5,run6,run7,run8,run9,run10"
for n in [257;262144] do run n
