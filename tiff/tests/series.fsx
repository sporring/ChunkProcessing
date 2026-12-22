#load "../../reference/stackprocessing/TiffSeries.fs"

open System
open System.IO
open System.Threading
open System.Threading.Tasks
open ChunkProcessing

let check b = if not b then failwith "Series mismatch"
let layout = TiffLayout(17u,11u,8u,1u,1u)
let size = 17 * 11
let file dir i = Path.Combine(dir, $"image_{i:D3}.tif")
let write dir i =
    let pool = Array.create (size+17) (byte (i+1))
    use w = TiffWriter.CreateDirect(file dir i)
    check (File.Exists(file dir i))
    w.WritePage(layout, ReadOnlySpan<byte>(pool, 5, size))
    check (w.Finish().Pages=1UL)
    check (pool |> Array.forall ((=) (byte (i+1))))
let root = Directory.CreateTempSubdirectory("cp-series-")
let target = Path.Combine(root.FullName,"画像")
let publish = TiffSeries.publish target CancellationToken.None
let expectFailure action =
    try action(); failwith "Expected failure"
    with :? IOException -> ()
let empty () = check (root.GetFileSystemInfos().Length = 0)
try
    expectFailure (fun () -> publish ignore)
    empty()
    expectFailure (fun () -> publish (fun dir ->
        write dir 0
        check (not (Directory.Exists target))
        write dir 0))
    empty()
    // A competing directory, even an empty one, must survive publication.
    expectFailure (fun () -> publish (fun dir ->
        write dir 1
        Directory.CreateDirectory(target) |> ignore))
    check (Directory.Exists target && Directory.GetFileSystemEntries(target).Length=0)
    Directory.Delete(target)
    empty()
    use cancel = new CancellationTokenSource()
    try
        TiffSeries.publish target cancel.Token (fun dir ->
            write dir 2
            cancel.Cancel())
        failwith "Published despite cancellation"
    with :? OperationCanceledException -> ()
    empty()
    try
        publish (fun dir ->
            use w = TiffWriter.CreateDirect(file dir 0)
            w.WritePage(layout, ReadOnlySpan<byte>(Array.create size 17uy))
            raise (OperationCanceledException()))
        failwith "Lost cancellation"
    with :? OperationCanceledException -> ()
    empty()
    publish (fun dir ->
        Parallel.For(0,8, fun i -> write dir i) |> ignore
        check (not (Directory.Exists target)))
    check (root.GetFileSystemInfos().Length=1 && Directory.GetFiles(target).Length=8)
    expectFailure (fun () -> publish (fun _ -> failwith "existing directory accepted"))
    for i in 0..7 do
        use reader = new TiffReader(file target i)
        let pool = Array.create (size+2) 200uy
        reader.ReadPageInto(0UL,layout,pool.AsSpan(1,size))
        check (pool[0]=200uy && pool[size+1]=200uy)
        check (pool[1..size] |> Array.forall ((=) (byte (i+1))))
    // Race two complete series. Both must finish writing before either publishes.
    use ready = new Barrier(2)
    let race = Path.Combine(root.FullName, "race")
    let compete n =
        Task.Run(fun () ->
            try
                TiffSeries.publish race CancellationToken.None (fun dir ->
                    write dir n
                    if not (ready.SignalAndWait(TimeSpan.FromSeconds(30.))) then failwith "Race timeout")
                Some n
            with :? IOException -> None)
    let contenders = [|compete 1; compete 2|]
    let winner = Task.WhenAll(contenders).Result |> Array.choose id |> Array.exactlyOne
    check (File.Exists(file race winner) && Directory.GetFiles(race).Length=1)
    check (root.GetFileSystemInfos().Length=2)
    printfn "TIFF series publication, collisions, cancellation and parallel writers passed"
finally
    root.Delete(true)
