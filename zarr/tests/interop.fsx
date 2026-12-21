open System
open System.IO
open ChunkProcessing

let fails f =
    try f(); failwith "expected failure"
    with :? IOException | :? ObjectDisposedException -> ()

let check name =
    let path = Path.Combine(fsi.CommandLineArgs[1],name)
    use a = new ZarrArray(path)
    let index = [|1UL;1UL|]
    if a.Shape.ToArray() <> [|3UL;5UL|] || a.Chunks.ToArray() <> [|2UL;4UL|] ||
       a.DataType <> "uint16" || a.ChunkBytes <> 16 || BitConverter.ToUInt16(a.Fill) <> 7us ||
       not (a.Metadata.Contains("marker")) then failwith "metadata"
    let bytes = Array.create 20 123uy
    let read() = a.ReadChunkInto(index,bytes.AsSpan(2,16))
    read()
    if BitConverter.ToUInt16(bytes,2) <> 7us then failwith "fill"
    fails (fun () -> a.WriteChunk(index,bytes.AsSpan(2,16)))
    fails (fun () -> a.ReadChunkInto(index,bytes.AsSpan()))
    fails (fun () -> a.ReadChunkInto(ReadOnlySpan<uint64>([|1UL|]),bytes.AsSpan(2,16)))
    fails (fun () -> a.ReadChunkInto(ReadOnlySpan<uint64>([|2UL;1UL|]),bytes.AsSpan(2,16)))
    use w = new ZarrArray(path,ZarrAccess.SyncAll)
    BitConverter.TryWriteBytes(bytes.AsSpan(2),4711us) |> ignore
    w.WriteChunk(index,bytes.AsSpan(2,16))
    let expected = Array.copy bytes
    bytes.AsSpan(2,16).Clear()
    for _ in 1..16 do read()
    let start = GC.GetAllocatedBytesForCurrentThread()
    for _ in 1..128 do read()
    let used = GC.GetAllocatedBytesForCurrentThread() - start
    if used <> 0L then failwithf "managed allocations %d" used
    if expected <> bytes || bytes[1] <> 123uy || bytes[18] <> 123uy then failwith "guard or roundtrip"
    a.Dispose()
    fails read

for name in ["raw";"zstd";"blosc"] do check name
printfn ".NET Zarr checks passed"
