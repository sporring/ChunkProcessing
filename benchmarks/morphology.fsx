// Check the public binary morphology stages from the pinned release build.
#r "FSharp.Control.AsyncSeq.dll"
#r "AsyncSeqExtensions.dll"
#r "SlimPipeline.dll"
#r "Chunk.Core.dll"
#r "StackProcessing.Cost.dll"
#r "StackProcessing.Core.dll"
#r "StackProcessing.dll"
open System
open System.Diagnostics
open StackCore
open FSharp.Control
open ChunkProcessing

// Single-threaded pull host for benchmarking. Each edge has a bounded ring.
// Consumers request monotonically increasing, overlapping ranges.
let d,h,w = 47,97,129
let area = h*w
let shape = uint64 w,uint64 h,1UL
let native (plan:BinaryPass[]) (source:Chunk<byte>[]) (output:Chunk<byte>[]) cancelAt =
    let owned = ResizeArray<Chunk<byte>>()
    let rent () =
        let p = Chunk.create<byte> shape
        owned.Add p
        p
    try
        let mutable calls = 0
        let rec stage i =
            if i<0 then fun z -> source[z]
            else
                let pass = plan[i]
                let prev = stage (i-1)
                let slots =
                    if i+1=plan.Length then output
                    else Array.init (min d (1+plan[i+1].Before+plan[i+1].After)) (fun _ -> rent())
                let table = Array.zeroCreate<Plane> (1+pass.Before+pass.After)
                let mutable next = 0
                fun z ->
                    while next<=z do
                        let struct(start,n) = pass.InputRange(uint64 d,uint64 next)
                        for j in 0..n-1 do
                            let k = int start+j
                            let p = prev k
                            table[j] <- Plane(uint64 k,p.Bytes,p.ByteLength)
                        if calls=cancelAt then raise (OperationCanceledException())
                        pass.ApplyInto(uint64 d,uint64 h,uint64 w,uint64 next,ReadOnlySpan(table,0,n),Chunk.span slots[next%slots.Length])
                        calls <- calls+1
                        next <- next+1
                    slots[z%slots.Length]
        let emit = stage (plan.Length-1)
        for z in 0..d-1 do emit z |> ignore
        owned.Count, owned |> Seq.sumBy (fun p -> p.Bytes.Length)
    finally
        for p in owned do Chunk.decRef p
        if owned |> Seq.exists (fun p -> p.RefCount.Value<>0) then failwith "Retained rental"

StackProcessing.setWorkers 1
let random = Random(42)
let source = Array.init d (fun z ->
    let p = Chunk.create<byte> shape
    for i in 0..area-1 do
        let block = (i%w/21 + i/w/19 + z/17)%2
        p.Bytes[i] <- byte (if random.Next(500)=0 then 1-block else block)
    p)
let trial f =
    let before = GC.GetTotalAllocatedBytes(true)
    let t = Stopwatch.StartNew()
    let result = f()
    t.Stop()
    result,t.Elapsed.TotalMilliseconds,GC.GetTotalAllocatedBytes(true)-before

printfn "filter,radius,trial,stack_ms,native_ms,stack_allocated,native_allocated,native_intermediate_planes,native_reserved_bytes"
for radius in [1u;3u;5u] do
    for filter,reference in [BinaryFilter.Dilate,StackProcessing.binaryDilate
                             BinaryFilter.Erode,StackProcessing.binaryErode
                             BinaryFilter.Open,StackProcessing.binaryOpening
                             BinaryFilter.Close,StackProcessing.binaryClosing] do
        let plan = Native.BinaryPlan(filter,radius)
        let pipeline = reference radius
        let baseline () =
            let input = source |> Seq.map (fun p -> Chunk.incRef p |> ignore; p)
            (pipeline.Build()).Apply false (AsyncSeq.ofSeq input)
            |> AsyncSeq.toArrayAsync |> Async.RunSynchronously
        let candidate () =
            let dst = Array.init d (fun _ -> Chunk.create<byte> shape)
            try dst,native plan source dst -1
            with _ ->
                Array.iter Chunk.decRef dst
                reraise()
        let scratch = Array.init d (fun _ -> Chunk.create<byte> shape)
        try
            try native plan source scratch d |> ignore; failwith "Cancellation missed"
            with :? OperationCanceledException -> ()
        finally Array.iter Chunk.decRef scratch
        for i in 0..5 do
            let (a,t,ma),((b,(live,capacity)),u,mb) =
                if i%2=0 then trial baseline,trial candidate
                else
                    let second = trial candidate
                    trial baseline,second
            try
                if a.Length<>d then failwith "Stage length"
                for z in 0..d-1 do
                    if not ((Chunk.span a[z]).SequenceEqual(Chunk.span b[z])) then
                        failwithf "Mismatch %A %d z=%d" filter radius z
                printfn "%A,%d,%d,%.5f,%.5f,%d,%d,%d,%d" filter radius i t u ma mb live capacity
            finally
                Array.iter Chunk.decRef a
                Array.iter Chunk.decRef b
        if source |> Array.exists (fun p -> p.RefCount.Value<>1) then failwith "Retained source"
Array.iter Chunk.decRef source
