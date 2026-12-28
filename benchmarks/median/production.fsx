// Run twice against matching managed/native builds. See PRODUCTION.md at 2bb1331.
open System
open System.Diagnostics
open System.IO
open System.Runtime.InteropServices
open ChunkProcessing

let path name = Path.Combine(fsi.CommandLineArgs[1], name)
let shape = Shape3(7UL, 1024UL, 1024UL)
let center = 3UL
let area = 1024 * 1024

let measure name bits side =
    let radius = uint32 (side / 2)
    let struct(first, count, minimum) = Native.MedianRequirementsFor(shape, center, radius)
#if BASELINE
    let build, n = "baseline", minimum
#else
    let build = "production"
    let n =
        if bits = 8 then Native.MedianPreferredScratchLength<byte>(shape, radius)
        else Native.MedianPreferredScratchLength<uint16>(shape, radius)
#endif
    let size = area * (bits / 8)
    let source = File.ReadAllBytes(path $"{name}-{bits}.raw")
    if source.Length <> 7 * size then failwith "Invalid source"
    let planes = Array.init count (fun i ->
        let z = first + uint64 i
        Plane(z, source.AsSpan(int z * size, size).ToArray(), size))
    let work = Array.create (n * (bits / 8)) 73uy
    let dst = Array.zeroCreate<byte> size
    let run () =
        if bits = 8 then
            Native.MedianPlaneInto(shape, center, ReadOnlySpan planes, radius, dst.AsSpan(), work.AsSpan())
        else
            Native.MedianPlaneInto(shape, center, ReadOnlySpan planes, radius,
                MemoryMarshal.Cast<byte,uint16>(dst.AsSpan()), MemoryMarshal.Cast<byte,uint16>(work.AsSpan()))
    let file = path $"{name}-{bits}-{side}.baseline"
#if BASELINE
    run()
    let expected = Array.copy dst
    File.WriteAllBytes(file, expected)
#else
    let expected = File.ReadAllBytes(file)
#endif
    for trial in 0..6 do
        for i in 0..size-1 do dst[i] <- ~~~expected[i]
        let before = GC.GetAllocatedBytesForCurrentThread()
        let start = Stopwatch.GetTimestamp()
        run()
        let ns = int64 (Stopwatch.GetElapsedTime(start).TotalNanoseconds)
        let allocated = GC.GetAllocatedBytesForCurrentThread() - before
        if not (dst.AsSpan().SequenceEqual(expected.AsSpan())) then failwith $"Mismatch in {file}"
        for p in planes do
            if not (p.Storage.AsSpan().SequenceEqual(source.AsSpan(int p.Z * size, size))) then
                failwith "Input modified"
        if trial >= 2 && allocated <> 0L then failwith "Unexpected managed allocation"
        printfn "%s,%s,%d,%d,%d,%d,%d,%d" build name bits side trial ns allocated work.Length

printfn "build,input,bits,side,trial,ns,managed_bytes,scratch_bytes"
for name in ["wide_ramp"; "wide"] do
    for bits in [8; 16] do
        for side in [3; 5; 7] do measure name bits side
