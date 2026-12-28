// Host benchmark. See SERIES.md at 2bb1331 for the matching temporary assembly set.
#r "Chunk.Core.dll"
#r "ChunkProcessing.dll"
#r "SlimPipeline.dll"
#r "StackProcessing.Cost.dll"
#r "StackProcessing.Core.dll"
#r "StackProcessing.dll"
#load "../../reference/stackprocessing/TiffSeries.fs"

open System
open System.IO
open System.Diagnostics
open System.Threading
open ChunkProcessing
open SlimPipeline
open StackProcessing
module Chunk = StackCore.Chunk

let input = Path.GetFullPath(fsi.CommandLineArgs[1])
let sources = Directory.GetFiles(input, "*.tiff") |> Array.sort
let layout =
    if sources.Length <> 64 then invalidArg "input" "Expected 64 single-page UInt16 images"
    use first = new TiffReader(sources[0])
    (first.PageInfo 0UL).Layout
if layout <> TiffLayout(layout.Width,layout.Height,16u,1u,1u) then
    invalidArg "input" "Expected 64 single-page UInt16 images"
let size = int layout.Width * int layout.Height * 2
let actual, expected = Array.zeroCreate<byte> size, Array.zeroCreate<byte> size
let verify target =
    let files = Directory.GetFiles(target,"*.tiff") |> Array.sort
    if files.Length <> sources.Length then failwith "Incorrect file count"
    for i in 0..files.Length-1 do
        use src = new TiffReader(sources[i])
        use dst = new TiffReader(files[i])
        if dst.PageCount <> 1UL then failwith "Incorrect page count"
        src.ReadPageInto(0UL,layout,expected.AsSpan())
        dst.ReadPageInto(0UL,layout,actual.AsSpan())
        if not (actual.AsSpan().SequenceEqual(expected.AsSpan())) then failwith $"Mismatch at {i}"

let copy directoryMode target =
    let writeAll dir =
        let mutable finished = 0
        let mapper (_:bool) (index:int64) (chunk:Chunk<uint16>) =
            try
                let w,h,d = chunk.Size
                if w <> uint64 layout.Width || h <> uint64 layout.Height || d <> 1UL then
                    failwith "Expected one complete plane"
                let path = Path.Combine(dir, $"image_{index:D3}.tiff")
                use writer =
                    if directoryMode then TiffWriter.CreateDirect(path)
                    else new TiffWriter(path)
                writer.WritePage(layout, ReadOnlySpan<byte>(chunk.Bytes,0,chunk.ByteLength))
                if writer.Finish().Pages <> 1UL then failwith "Incomplete TIFF"
                Interlocked.Increment(&finished) |> ignore
            finally
                Chunk.decRef chunk
        let src = sourceWithOptimizer false (1UL <<< 40) |> read<uint16> input ".tiff"
        src >=> Stage.mapi "TIFF publication probe" mapper id id |> StackCore.sinkOp
        if finished <> sources.Length then failwith "Incomplete series"
    if directoryMode then TiffSeries.publish target CancellationToken.None writeAll
    else
        Directory.CreateDirectory(target) |> ignore
        writeAll target

let root = Directory.CreateTempSubdirectory("cp-copy-")
try
    if Environment.GetEnvironmentVariable("STACKPROCESSING_TIFF") <> "chunkprocessing" then
        failwith "Set STACKPROCESSING_TIFF=chunkprocessing"
    printfn "width,height,files,trial,publication,ns,allocated,peak_chunks,peak_bytes"
    for trial in 0..10 do
        for directoryMode in (if trial%2=0 then [false;true] else [true;false]) do
            let target = Path.Combine(root.FullName, Guid.NewGuid().ToString("N"))
            Chunk.resetStats()
            let alloc = GC.GetTotalAllocatedBytes(true)
            let start = Stopwatch.GetTimestamp()
            copy directoryMode target
            let ns = int64 (Stopwatch.GetElapsedTime(start).TotalNanoseconds)
            let allocated = GC.GetTotalAllocatedBytes(true) - alloc
            let stats = Chunk.stats()
            if stats.Live <> 0L || stats.Created <> stats.Released then failwith "Unbalanced pool"
            verify target
            printfn "%d,%d,64,%d,%s,%d,%d,%d,%d" layout.Width layout.Height trial
                (if directoryMode then "directory" else "file") ns allocated stats.PeakLive stats.PeakLiveBytes
            Directory.Delete(target,true)
finally
    root.Delete(true)
