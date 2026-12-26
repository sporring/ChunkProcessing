#r "FSharp.Control.AsyncSeq.dll"
#r "AsyncSeqExtensions.dll"
#r "SlimPipeline.dll"
#r "Chunk.Core.dll"
#r "StackProcessing.Cost.dll"
#r "StackProcessing.Core.dll"
open FSharp.Control
open SlimPipeline
open StackCore
module C = StackCore.Chunk
let source () = AsyncSeq.init 19L (fun _ -> C.create<byte> (65UL,23UL,1UL))
let identity name : Stage<Chunk<byte>, Chunk<byte>> = Stage.map name (fun _ c -> c) id id
let take = fsi.CommandLineArgs[1] = "take"
let fork = fsi.CommandLineArgs[2] = "fork"
let mutable n = 0
let run (xs:AsyncSeq<'a>) consume =
    (if take then AsyncSeq.take 1 xs else xs)
    |> AsyncSeq.iter (fun c -> consume c; n <- n + 1)
    |> fun work -> Async.RunSynchronously(work,timeout=5000)
C.resetStats()
if fork then
    let stage = forkChunk (identity "left", identity "right")
    run ((stage.Build()).Apply false (source())) (fun (l,r) -> C.decRef l; C.decRef r)
else
    run (((identity "single").Build()).Apply false (source())) C.decRef
let report delay =
    let s = C.stats()
    printfn "fork=%b take1=%b count=%d wait=%dms created=%d retained=%d decRef=%d returned=%d live=%d" fork take n delay s.Created s.IncRef s.DecRef s.Released s.Live
report 0
System.Threading.Thread.Sleep(500)
report 500
