open System
open System.IO
open ChunkProcessing
let root = fsi.CommandLineArgs[1]
let fails f =
    try f(); failwith "expected error"
    with :? IOException | :? ObjectDisposedException -> ()
let shape = [|5UL;13UL;17UL|]
let start = [|1UL;3UL;4UL|]
let count = [|4UL;10UL;13UL|]
let dst = Array.create 522 65535us
let expected = Array.init 520 (fun i -> uint16 ((i / 130 + 1)*221 + (i / 13 % 10 + 3)*17 + i % 13 + 4))
let run () =
    use r = new Hdf5Reader(Path.Combine(root,"net.h5"),"/entry/image")
    if r.Shape.ToArray() <> shape || r.Chunks.ToArray() <> [|2UL;6UL;7UL|] || r.DataType <> typeof<uint16> then failwith "metadata"
    let read() = r.ReadInto<uint16>(start,count,dst.AsSpan(1,520))
    fails(fun () -> r.ReadInto<uint16>(start,count,dst.AsSpan()))
    fails(fun () -> r.ReadInto<int16>(start,count,Array.zeroCreate<int16>(520).AsSpan()))
    for _ in 1..5 do read()
    let before = GC.GetAllocatedBytesForCurrentThread()
    for _ in 1..32 do read()
    if GC.GetAllocatedBytesForCurrentThread() <> before then failwith "managed allocations"
    if dst[1..520] <> expected || dst[0]<>65535us || dst[521]<>65535us then failwith "pixels or guard"
    let out = Path.Combine(root,"managed.h5")
    let chunks = [|2UL;6UL;7UL|]
    use w = Hdf5Writer.Create<uint16>(out,"entry/image",shape,chunks,Hdf5Options(3,true))
    w.Write<uint16>(start,count,ReadOnlySpan<uint16>(dst,1,520))
    if File.Exists(out) then failwith "early publication"
    w.Finish()
    fails(fun () -> w.Finish())
    r.Dispose()
    fails read
run()
printfn "Managed HDF5 checks passed"
