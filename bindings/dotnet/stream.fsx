// Fixed memory source -> native UInt16 Z filter -> bounded queue -> checking sink.
#load "Chunk.fs"

open System
open System.Collections.Concurrent
open System.Collections.Generic
open System.Threading
open System.Threading.Tasks
open ChunkProcessing

let check ok message = if not ok then failwith message
let width, height = 257, 63
let size = uint64 width, uint64 height, 1UL
let weights = [|1.f;2.f;3.f|]

let run depth cancel =
    Chunk.ChunkStats.reset()
    let allocated = GC.GetTotalAllocatedBytes(true)
    let timer = Diagnostics.Stopwatch.StartNew()
    use stop = new CancellationTokenSource(TimeSpan.FromSeconds(if depth > 4097 then 300. else 60.))
    use full = new ManualResetEventSlim()
    use queue = new BlockingCollection<Chunk.Chunk<uint16>>(2)
    let gate = obj()
    let mutable capacity, peak = 0L, 0L
    let rent z =
        lock gate (fun () ->
            let p = Chunk.create<uint16> size |> Chunk.withIndex (0,0,z) |> Chunk.withSourceDepth (uint depth)
            capacity <- capacity + p.Bytes.LongLength
            peak <- max peak capacity
            p)
    let release (p: Chunk.Chunk<uint16>) =
        lock gate (fun () ->
            capacity <- capacity - p.Bytes.LongLength
            Chunk.decRef p)
    let value z = if z < 0 || z >= depth then 0 else 1 + z % 10000
    let mutable written = 0
    let mutable complete = false
    let writer () =
        try
            for p in queue.GetConsumingEnumerable(stop.Token) do
                try
                    if written = 0 then
                        // Hold the first loan until the producer proves it cannot enqueue.
                        full.Wait(stop.Token)
                        check (queue.Count = 2) "Missing backpressure"
                        if cancel then stop.Cancel()
                    stop.Token.ThrowIfCancellationRequested()
                    let z = written
                    check (p.Index = Some (0,0,z) && p.SourceDepth = Some (uint depth)) "Order or metadata"
                    let expected = uint16 (value (z-1) + 2 * value z + 3 * value (z+1))
                    check ((Chunk.span p).IndexOfAnyExcept(expected) = -1) "Corrupt or reused output"
                    written <- written + 1
                finally
                    release p
            complete <- written = depth
        with
        | :? OperationCanceledException when stop.IsCancellationRequested -> ()
        | _ -> stop.Cancel(); reraise()
    let consumer = Task.Run(Action writer)
    let window = Queue<Chunk.Chunk<uint16>>(3)
    let table = Array.zeroCreate<Plane> 3
    let mutable next = 0
    try
        try
            for z in 0..depth-1 do
                stop.Token.ThrowIfCancellationRequested()
                if z >= 2 then release (window.Dequeue())
                while next < min depth (z+2) do
                    let p = rent next
                    window.Enqueue p
                    (Chunk.span p).Fill(uint16 (value next))
                    next <- next + 1
                let mutable i = 0
                for p in window do
                    let _,_,k = p.Index.Value
                    table[i] <- Plane(uint64 k,p.Bytes,p.ByteLength)
                    i <- i+1
                let dst = rent z
                let mutable sent = false
                try
                    Native.ConvolvePlaneInto(uint64 depth,uint64 height,uint64 width,uint64 z,
                        ReadOnlySpan<Plane>(table,0,i),3UL,1UL,1UL,
                        ReadOnlySpan<single>(weights),Chunk.span dst)
                    if z = 3 then
                        check (not (queue.TryAdd dst)) "Writer did not stall"
                        full.Set()
                    queue.Add(dst,stop.Token)
                    sent <- true
                finally
                    if not sent then release dst
        with :? OperationCanceledException when stop.IsCancellationRequested -> ()
    finally
        queue.CompleteAdding()
        full.Set()
        for p in window do release p
        try consumer.GetAwaiter().GetResult()
        finally
            for p in queue.GetConsumingEnumerable() do release p
    let stats = Chunk.ChunkStats.snapshot()
    check (full.IsSet && complete = not cancel && stop.IsCancellationRequested = cancel) "Completion state"
    check (written = (if cancel then 0 else depth)) "Writer count"
    check (stats.LiveBytes = 0L && stats.Live = 0L && stats.Created = stats.Released && capacity = 0L) "Pool leak"
    check (stats.PeakLive = 7L && stats.PeakLiveBytes = 7L * int64 (width*height*2)) "Window grew"
    timer.Stop()
    let total = GC.GetTotalAllocatedBytes(true) - allocated
    printfn "elapsedMs=%d managedAllocated=%d" timer.ElapsedMilliseconds total
    printfn "depth=%d cancelled=%b written=%d peakCapacity=%d %s" depth cancel written peak (Chunk.ChunkStats.format stats)
    peak

check Native.IsAvailable "Native build required"
let baseline = run 17 false
for depth in [257;4097] do
    check (run depth false = baseline) "Capacity grew with depth"
check (run 4097 true = baseline) "Unexpected cancellation capacity"
if fsi.CommandLineArgs |> Array.contains "--long" then
    check (run 1100000 false = baseline) "Capacity grew in the long stream"
