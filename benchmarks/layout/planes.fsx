open System
open System.Diagnostics
open System.IO
open System.Runtime.InteropServices
open ChunkProcessing

let shape = Shape3(32UL,128UL,128UL)
let area = 128*128
let measure name =
    let bytes = File.ReadAllBytes(name+".raw")
    let src = MemoryMarshal.Cast<byte,float32>(bytes.AsSpan()).ToArray()
    let expected = File.ReadAllBytes(name+".ref")
    let planes = Array.init 32 (fun i ->
        Plane(uint64 i,bytes.AsSpan(i*area*4,area*4).ToArray(),area*4))
    let dst = Array.zeroCreate<float32> src.Length
    let scratch = Array.zeroCreate<float32> 125
    let volume () =
        Native.MedianInto(shape,ReadOnlySpan src,2u,dst.AsSpan(),scratch.AsSpan(),false)
    let slices () =
        for z in 0..31 do
            let first = max (z-2) 0
            let count = min (z+3) 32 - first
            Native.MedianPlaneInto(shape,uint64 z,ReadOnlySpan(planes,first,count),2u,
                dst.AsSpan(z*area,area),scratch.AsSpan())
    let calls = [|("NetVolume",volume);("NetPlanes",slices)|]
    for rep in 0..6 do
        for j in 0..1 do
            let label,call = calls[(j+rep)%2]
            Array.fill dst 0 dst.Length Single.NaN
            let before = GC.GetAllocatedBytesForCurrentThread()
            let start = Stopwatch.GetTimestamp()
            call()
            let elapsed = int64 (Stopwatch.GetElapsedTime(start).TotalNanoseconds)
            let allocated = GC.GetAllocatedBytesForCurrentThread()-before
            if not (MemoryMarshal.AsBytes<float32>(dst.AsSpan()).SequenceEqual(expected.AsSpan())) then
                failwith "incorrect output"
            if rep>0 && allocated<>0L then failwith $"allocated {allocated}"
            printfn "%s,%s,%d,%d" name label rep elapsed
measure "ramp"
measure "uniform"
