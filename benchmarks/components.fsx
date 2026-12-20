// One synchronous call per sample. Keep validation outside the timed interval.
#r "Chunk.Core.dll"
open System
open System.Diagnostics
open ChunkProcessing

let trial f =
    let before = GC.GetAllocatedBytesForCurrentThread()
    let start = Stopwatch.GetTimestamp()
    let result = f()
    let elapsed = Stopwatch.GetElapsedTime(start)
    let bytes = GC.GetAllocatedBytesForCurrentThread() - before
    result,elapsed.TotalMilliseconds,bytes

let compare name n baseline candidate verify =
    for i in 0..5 do
        let (a,t,ma),(b,u,mb) =
            if i%2=0 then trial baseline,trial candidate
            else
                let second = trial candidate
                trial baseline,second
        verify a b
        printfn "%s,%d,%d,%.6f,%.6f,%d,%d" name n i t u ma mb

let rgb n =
    let src = Array.init (3*n+1) (fun i -> byte (i*37))
    let lut = Array.init 768 (fun i -> byte (i*17+i/256))
    let a,b = Array.create (3*n+1) 99uy, Array.create (3*n+1) 99uy
    let baseline () =
        for j in 0..3..3*n-1 do
            a[j] <- lut[int src[j]]
            a[j+1] <- lut[256+int src[j+1]]
            a[j+2] <- lut[512+int src[j+2]]
    let candidate () =
        Native.MapRgbInto(ReadOnlySpan(src,0,3*n),ReadOnlySpan lut,b.AsSpan(0,3*n))
    compare "rgb_map" n baseline candidate (fun () () ->
        if not (a.AsSpan().SequenceEqual(b)) || b[3*n]<>99uy then failwith "Packed RGB mismatch")

let magnitude side =
    let shape = uint64 side,uint64 side,1UL
    let n = side*side
    let parts = Array.init 3 (fun k ->
        let p = Chunk.create<float32> shape
        let values = Chunk.span p
        for i in 0..n-1 do values[i] <- float32 ((i*(k+1))%251-125)
        p)
    let vector = Chunk.toVectorImage (Array.toList parts)
    Array.iter Chunk.decRef parts
    let baseline () = Chunk.vectorMagnitudeFloat32 vector
    let candidate () =
        let dst = Chunk.create<float32> shape
        try
            Native.MagnitudeInto(Span<float32>.op_Implicit(Chunk.span parts[0]),Span<float32>.op_Implicit(Chunk.span parts[1]),Span<float32>.op_Implicit(Chunk.span parts[2]),Chunk.span dst)
            dst
        with _ ->
            Chunk.decRef dst
            reraise()
    try
        compare "magnitude" n baseline candidate (fun a b ->
            try
                if not ((Chunk.span a).SequenceEqual(Chunk.span b)) then failwith "Magnitude mismatch"
            finally
                Chunk.decRef a
                Chunk.decRef b)
    finally Chunk.decRefVector vector
    if parts |> Array.exists (fun p -> p.RefCount.Value<>0) then failwith "Retained component"

printfn "operation,samples,trial,fsharp_ms,native_ms,fsharp_allocated,native_allocated"
for side in [64;1024] do
    rgb (side*side)
    magnitude side
