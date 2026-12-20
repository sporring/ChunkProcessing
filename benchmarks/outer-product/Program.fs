// SPDX-License-Identifier: MPL-2.0
// SIMD baseline adapted from StackProcessing d1cda8f1, StackChunk.fs,
// structureTensorOuterProductFloat32. Only active spans enter either kernel.
open System
open System.Diagnostics
open System.Globalization
open System.Numerics
open System.Runtime.CompilerServices
open ChunkProcessing

[<MethodImpl(MethodImplOptions.NoInlining)>]
let simd (src:single[][]) (dst:single[][]) =
    let gx = src[0].AsSpan()
    let gy = src[1].AsSpan()
    let gz = src[2].AsSpan()
    let xx = dst[0].AsSpan()
    let xy = dst[1].AsSpan()
    let xz = dst[2].AsSpan()
    let yy = dst[3].AsSpan()
    let yz = dst[4].AsSpan()
    let zz = dst[5].AsSpan()
    let width = Vector<single>.Count
    let finish = gx.Length - gx.Length % width
    let mutable i = 0
    while i < finish do
        let x = Vector<single>(gx.Slice(i,width))
        let y = Vector<single>(gy.Slice(i,width))
        let z = Vector<single>(gz.Slice(i,width))
        (x*x).CopyTo(xx.Slice(i,width))
        (x*y).CopyTo(xy.Slice(i,width))
        (x*z).CopyTo(xz.Slice(i,width))
        (y*y).CopyTo(yy.Slice(i,width))
        (y*z).CopyTo(yz.Slice(i,width))
        (z*z).CopyTo(zz.Slice(i,width))
        i <- i + width
    while i < gx.Length do
        let x,y,z = gx[i],gy[i],gz[i]
        xx[i] <- x*x
        xy[i] <- x*y
        xz[i] <- x*z
        yy[i] <- y*y
        yz[i] <- y*z
        zz[i] <- z*z
        i <- i+1

[<MethodImpl(MethodImplOptions.NoInlining)>]
let native (src:single[][]) (dst:single[][]) =
    Native.OuterProduct3Into(
        ReadOnlySpan src[0], ReadOnlySpan src[1], ReadOnlySpan src[2],
        dst[0].AsSpan(), dst[1].AsSpan(), dst[2].AsSpan(),
        dst[3].AsSpan(), dst[4].AsSpan(), dst[5].AsSpan())

let measure width height reverse =
    let n = width*height
    let rng = Random(42)
    let src = Array.init 3 (fun _ -> Array.init n (fun _ -> rng.NextSingle()*2.f-1.f))
    let dst = Array.init 6 (fun _ -> Array.zeroCreate<single> n)
    let validate () =
        for k,(a,b) in Array.indexed [|(0,0);(0,1);(0,2);(1,1);(1,2);(2,2)|] do
            for i = 0 to n-1 do
                let v = src[a][i]*src[b][i]
                if BitConverter.SingleToInt32Bits(v) <> BitConverter.SingleToInt32Bits(dst[k][i]) then
                    failwithf "Product %d differs at %d" k i
    let calls = max 3 (4194304/n)
    let runs = [|simd; native|]
    let timings = Array.init 2 (fun _ -> Array.zeroCreate<float> 11)
    for trial = 0 to 10 do
        for position = 0 to 1 do
            let k = (position+trial+(if reverse then 1 else 0))%2
            let run = runs[k]
            let count = if trial=0 then 1 else calls
            for d in dst do Array.Fill(d, Single.NaN)
            let before = GC.GetAllocatedBytesForCurrentThread()
            let start = Stopwatch.GetTimestamp()
            for _ = 1 to count do run src dst
            let elapsed = Stopwatch.GetTimestamp() - start
            let allocated = GC.GetAllocatedBytesForCurrentThread()-before
            if trial>0 && allocated<>0L then failwithf "Allocated %d bytes in %d calls" allocated count
            timings[k][trial] <- 1e9 * float elapsed / float Stopwatch.Frequency / float count
            validate()
    for k,name in Array.indexed [|"fsharp"; "native"|] do
        let warm = Array.sort (timings[k][2..])
        let ns = warm[warm.Length/2]
        printfn "%d,%d,%s,%d,%.1f,%.1f,%.1f,%.1f,%.3f,0" width height name calls
            (timings[k][0]) (timings[k][1]) ns (float n*1000./ns) (float n*36./ns)

[<EntryPoint>]
let main args =
    CultureInfo.CurrentCulture <- CultureInfo.InvariantCulture
    eprintfn ".NET %O, SIMD %b, %d Float32 lanes" Environment.Version Vector.IsHardwareAccelerated Vector<single>.Count
    printfn "width,height,backend,calls_per_batch,first_ns,warmup_ns,median_ns,Msamples_s,logical_GB_s,managed_bytes_per_call"
    for w,h in [(16,16); (64,64); (256,256); (513,257); (1024,1024)] do
        measure w h (Array.contains "--reverse" args)
    0
