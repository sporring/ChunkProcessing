open System
open System.Diagnostics
open System.IO
open System.Runtime.InteropServices
open ChunkProcessing

// Benchmark-only adapter to the same checked native symbol used by Python.
[<DllImport("chunkprocessing_ffi", CallingConvention=CallingConvention.Cdecl)>]
extern int cp_v1_label_u8(uint64 d, uint64 h, uint64 w, nativeint src,
                          uint64 n, byte k, byte bits, nativeint dst, uint64 m,
                          nativeint work, uint64 len, uint64& count)
let measure (name:string) (level:single) =
    let area = 128*128
    let src = MemoryMarshal.Cast<byte,single>((File.ReadAllBytes(name+".raw")).AsSpan()).ToArray()
    let expected = File.ReadAllBytes(name+".mask")
    let mask = Array.zeroCreate<byte> src.Length
    let planes = Array.chunkBySize area src
    let cut = MathF.BitIncrement(level)
    let volume () = Native.ThresholdInto(ReadOnlySpan src,cut,mask.AsSpan())
    let slices () =
        for z in 0..31 do
            Native.ThresholdInto(ReadOnlySpan planes[z],cut,mask.AsSpan(z*area,area))
    let calls = [| "NetVolume",volume; "NetPlanes",slices |]
    for rep in 0..6 do
        for j in 0..1 do
            let label,call = calls[(j+rep)%2]
            Array.fill mask 0 mask.Length 2uy
            let start = Stopwatch.GetTimestamp()
            call()
            let elapsed = int64 (Stopwatch.GetElapsedTime(start).TotalNanoseconds)
            if not (mask.AsSpan().SequenceEqual(expected.AsSpan())) then failwith "mask mismatch"
            printfn "threshold,%s,%s,%d,%d" name label rep elapsed
    let labels = Array.zeroCreate<int> mask.Length
    let parents = Array.zeroCreate<uint32> (mask.Length/2+1)
    let target = File.ReadAllBytes(name+".labels")
    let total = MemoryMarshal.Cast<byte,int>(target.AsSpan()).ToArray() |> Array.max |> uint64
    let apply () =
        use input = fixed mask
        use output = fixed labels
        use work = fixed parents
        let mutable count = 0UL
        let n = uint64 mask.Length
        let status = cp_v1_label_u8(32UL,128UL,128UL,NativeInterop.NativePtr.toNativeInt input,
                                    n,1uy,32uy,NativeInterop.NativePtr.toNativeInt output,n,
                                    NativeInterop.NativePtr.toNativeInt work,uint64 parents.Length,&count)
        if status<>0 then failwith $"status {status}"
        count
    for rep in 0..6 do
        Array.fill labels 0 labels.Length -1
        let start = Stopwatch.GetTimestamp()
        let count = apply()
        let elapsed = int64 (Stopwatch.GetElapsedTime(start).TotalNanoseconds)
        if count<>total || not (MemoryMarshal.AsBytes<int>(labels.AsSpan()).SequenceEqual(target.AsSpan())) then failwith "label mismatch"
        printfn "labels,%s,NetABI,%d,%d" name rep elapsed
measure "ramp" 127.f
measure "uniform" 0.125f
