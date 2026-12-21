open System
open System.IO
open System.Threading.Tasks
open ChunkProcessing
let dir = Environment.GetEnvironmentVariable "CP_TIFF_TEST"
let file name = Path.Combine(dir, name+".tif")
let pixels = File.ReadAllText(Path.Combine(__SOURCE_DIRECTORY__, "../../tests/fixtures/tiff-u16.txt")).Split((null:char[]),StringSplitOptions.RemoveEmptyEntries) |> Array.map UInt16.Parse
let src = pixels |> Array.collect BitConverter.GetBytes
let layout = TiffLayout(5u,3u,16u,1u,1u)
let check b = if not b then failwith "TIFF mismatch"
let fails fn = try fn(); failwith "Expected TIFF failure" with :? IOException | :? ArgumentException | :? ObjectDisposedException -> ()
let read () =
    use r = new TiffReader(file "py-粒")
    check (r.PageCount=5UL && (r.PageInfo 0UL).Big=1u && (r.PageInfo 0UL).Rows=2u)
    check (r.Description 0UL = "spacing=2.5")
    let pool = Array.create 128 199uy
    let mutable z = 0
    for i in [4;1;3;0;2] do
        let offset = 5 + (z%3)*src.Length
        r.ReadPageInto(uint64 i,layout,pool.AsSpan(offset,src.Length))
        for j in 0..src.Length-1 do check(pool[offset+j]=(src[j] ^^^ byte i))
        z <- z+1
    check (pool[4]=199uy && (pool[95..] |> Array.forall ((=)199uy)))
    fails(fun()->r.ReadPageInto(0UL,layout,pool.AsSpan()))
    fails(fun()->r.ReadPageInto(9UL,layout,pool.AsSpan(5,30)))
    r.Dispose()
    r.Dispose()
    fails(fun()->r.PageInfo(0UL) |> ignore)
read()
Task.WaitAll([|Task.Run(Action read); Task.Run(Action read)|])
let write () =
    use w = new TiffWriter(file "net",TiffOptions(1u,2u,8u,2u,TiffResolution(),2u))
    for i in 0..4 do
        let plane=src |> Array.map (fun x-> x ^^^ byte i)
        w.WritePage(layout, ReadOnlySpan<byte>(plane), "managed")
    let f = w.Finish()
    check(f.Pages=5UL && f.Big=0UL)
write()
let cancel () =
    use w = new TiffWriter(file "cancel")
    w.WritePage(layout, ReadOnlySpan<byte>(src))
    raise (OperationCanceledException())
try cancel() with :? OperationCanceledException -> ()
check(not (File.Exists(file "cancel")))
let invalid () =
    use w = new TiffWriter(file "invalid")
    fails(fun ()-> w.WritePage(layout, ReadOnlySpan<byte>(src,0,29)))
    fails(fun ()-> w.Finish() |> ignore)
invalid()
check(not(File.Exists(file "invalid")))
printfn ".NET TIFF checks passed"
