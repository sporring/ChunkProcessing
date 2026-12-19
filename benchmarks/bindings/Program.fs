// Time the synchronous wrapper over actual pooled StackProcessing rentals.
open System
open System.Diagnostics
open System.IO
open ChunkProcessing

[<EntryPoint>]
let main args =
    if not Native.IsAvailable || args[0] <> "convolve" then failwith "Expected native convolution"
    let d,h,w,k = int args[1],int args[4],int args[5],int args[6]
    let rent z =
        Chunk.create<float32> (uint64 w, uint64 h, 1UL)
        |> Chunk.withIndex (0,0,z)
        |> Chunk.withSourceDepth (uint d)
    let src = Array.init d rent
    let dst = Array.init d rent
    try
        use input = File.OpenRead(args[2])
        for p in src do input.ReadExactly(p.Bytes,0,p.ByteLength)
        let table = src |> Array.mapi (fun z p -> Plane(uint64 z, p.Bytes, p.ByteLength))
        let taps = Array.zeroCreate<float32> (k*k*k)
        use weights = new BinaryReader(File.OpenRead(args[7]))
        for i in 0..taps.Length-1 do taps[i] <- weights.ReadSingle()
        for trial in 1..10 do
            let allocated = GC.GetAllocatedBytesForCurrentThread()
            let start = Stopwatch.GetTimestamp()
            for z in 0..d-1 do
                let first = max 0 (z-k/2)
                let count = min d (z+k/2+1) - first
                Native.ConvolvePlaneInto(uint64 d,uint64 h,uint64 w,uint64 z,
                    ReadOnlySpan<Plane>(table,first,count),uint64 k,uint64 k,uint64 k,
                    ReadOnlySpan<float32>(taps),Chunk.span dst[z])
            let ms = Stopwatch.GetElapsedTime(start).TotalMilliseconds
            let bytes = GC.GetAllocatedBytesForCurrentThread() - allocated
            if trial > 3 && bytes <> 0L then failwithf "Managed hot loop allocated %d bytes" bytes
            printfn "ms %.7f" ms
        use output = File.Create(args[3])
        for p in dst do output.Write(p.Bytes,0,p.ByteLength)
    finally
        Array.iter Chunk.decRef src
        Array.iter Chunk.decRef dst
    0
