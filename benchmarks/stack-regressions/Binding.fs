// One thread, same two worker pieces as Local.fs, disjoint source and destination planes.
open System
open System.Diagnostics
open System.IO
open System.Runtime.InteropServices
open ChunkProcessing

let time side visit name f =
    let before = GC.GetAllocatedBytesForCurrentThread()
    let start = Stopwatch.GetTimestamp()
    let result = f()
    let ns = int64 (float (Stopwatch.GetTimestamp()-start)*1e9/float Stopwatch.Frequency)
    let bytes = GC.GetAllocatedBytesForCurrentThread()-before
    printfn "%d,ramp,%d,%s,%d,%d" side visit name ns bytes
    result

let labelPiece (shape:Shape2) (input:byte[][]) (planes:uint32[][]) (parents:uint32[]) first stop =
    let mutable used = 0
    for z = first to stop-1 do
        let prev = if z=first then ReadOnlySpan<uint32>.Empty else ReadOnlySpan<uint32>(planes[z-1])
        let mutable n = 0
        if not (Native.TryLabelPlaneInto(shape,ReadOnlySpan<byte>(input[z]),prev,used,
                                         parents.AsSpan(),planes[z].AsSpan(),&n)) then
            failwith $"Ramp needs {n+1} parents"
        used <- n
    let count = Native.CompactLabels(parents.AsSpan(0,used+1))
    for z = first to stop-1 do
        Native.RemapLabels(planes[z].AsSpan(),ReadOnlySpan<uint32>(parents,0,used+1),0)
    struct (count,used)

let run (w,first,second) =
    let area = w*w
    let depth = first+second
    let shape = Shape2(uint64 w,uint64 w)
    let input = Array.init depth (fun z -> Array.init area (fun i ->
        if (3*(i%w)+5*(i/w)+11*z)%256 >= 128 then 1uy else 0uy))
    let dst = Array.init depth (fun _ -> Array.zeroCreate<uint32> area)
    // Fixed benchmark budget. Real callers can retry on a fragmented mask.
    let parents = Array.zeroCreate<uint32> (area/2+131072+1)
    let joins = Array.zeroCreate<uint32> 128
    let expected = File.ReadAllBytes($"target/stack-regressions/{w}.bin")
    for visit in 0..8 do
        let struct (struct (a,p),struct (b,q)) = time w visit "local32" (fun () ->
            struct (labelPiece shape input dst parents 0 first,
                    labelPiece shape input dst parents first depth))
        let n = 1+a+b
        joins.AsSpan(0,n).Clear()
        time w visit "seam" (fun () ->
            Native.MergeLabelFaces(ReadOnlySpan<uint32>(dst[first-1]),0,
                                   ReadOnlySpan<uint32>(dst[first]),a,joins.AsSpan(0,n)))
        let count = time w visit "compact" (fun () -> Native.CompactLabels(joins.AsSpan(0,n)))
        time w visit "remap" (fun () ->
            for z=0 to depth-1 do
                let offset = if z<first then 0 else a
                Native.RemapLabels(dst[z].AsSpan(),ReadOnlySpan<uint32>(joins,0,n),offset))
        for i in 0..depth-1 do
            let bytes = MemoryMarshal.AsBytes<uint32>(dst[i].AsSpan())
            if not (bytes.SequenceEqual(expected.AsSpan(i*area*4,area*4))) then
                failwith $"oracle mismatch on plane {i}"
        if visit=8 then eprintfn "w=%d objects=%d provisional=%d,%d reserved=%d" w count p q parents.Length

[<EntryPoint>]
let main args =
    let native = Path.Join(AppContext.BaseDirectory, "libchunkprocessing_ffi.dylib")
    let handle = NativeLibrary.Load(native)
    NativeLibrary.SetDllImportResolver(typeof<Native>.Assembly,
        DllImportResolver(fun name _ _ -> if name="chunkprocessing_ffi" then handle else IntPtr.Zero))
    let shapes = [(512,22,21);(1024,6,5)]
    (if int args[0]%2=0 then shapes else List.rev shapes) |> List.iter run
    0
