// Run with the matching Release DLL, native library and DOTNET_TieredCompilation=0.
open System
open System.Diagnostics
open ChunkProcessing

let bench n =
    let count = n*n
    let shape = Shape2(uint64 n,uint64 n)
    let volume = Shape3(1UL,uint64 n,uint64 n)
    let pixels = Array.init count (fun i -> single ((i*17 + i/n*31)%997))
    let buffer () = Array.zeroCreate<single> count
    let x,y,z = buffer(),buffer(),buffer()
    let a,b = buffer(),buffer()
    let plane () = Native.GradientInto(shape,pixels,a,b)
    let depthOne () = Native.GradientInto(volume,pixels,x,y,z)
    let cases = [| plane;depthOne |]
    for f in cases do f()
    if x<>a || y<>b || Array.exists ((<>) 0.f) z then failwith "Gradient mismatch"
    let times = Array.init 2 (fun _ -> Array.zeroCreate<float> 31)
    for i in 0..33 do
        for j in 0..1 do
            let k = (i+j)%2
            let f = cases[k]
            let start = GC.GetAllocatedBytesForCurrentThread()
            let t = Stopwatch.GetTimestamp()
            f()
            let dt = Stopwatch.GetElapsedTime(t).TotalMilliseconds
            let allocated = GC.GetAllocatedBytesForCurrentThread()-start
            if i>=3 then
                if allocated<>0L then failwithf "Allocated %d" allocated
                times[k][i-3] <- dt
    for k in 0..1 do
        let t = Array.sort times[k]
        printfn ".NET,%d,%d,%.6f,%d,0" n (k+2) t[15] (count*4*(k+2))

printfn "binding,width,rank,median_ms,output_bytes,managed_bytes"
for n in [256;512;1024] do bench n
