open System
open System.Diagnostics
open System.IO
open StackCore
open FSharp.Control

let measure run release write =
    for i in 1..10 do
        let start = Stopwatch.GetTimestamp()
        let result = run ()
        let elapsed = Stopwatch.GetElapsedTime(start).TotalMilliseconds
        printfn "ms %.7f" elapsed
        try
            if i = 10 then write result
        finally
            release result

let writeChunk (stream: Stream) (chunk: Chunk<'T>) =
    stream.Write(chunk.Bytes, 0, chunk.ByteLength)

let convolution op (n: int) input output (args: string[]) =
    let height, width, kernel =
        if args.Length = 8 then
            let k = int args[6]
            let data = File.ReadAllBytes(args[7])
            if data.Length <> 4*k*k*k then failwith "Incorrect kernel size"
            int args[4], int args[5], Array3D.init k k k (fun x y z ->
                BitConverter.ToSingle(data, 4*((z*k + y)*k + x)))
        else
            let kernel = Array3D.create 3 3 3 (1.0f / 32.0f)
            kernel[1, 1, 1] <- 6.0f / 32.0f
            n, n, kernel
    let stage = StackProcessing.convolve<float32> kernel
    let openInput () =
        let file = File.OpenRead(input)
        if file.Length <> 4L * int64 width * int64 height * int64 n then
            file.Dispose()
            failwith "Unexpected raw file length"
        file
    let read (file: Stream) =
        let p = Chunk.create<float32> (uint64 width, uint64 height, 1UL)
        try
            file.ReadExactly(p.Bytes, 0, p.ByteLength)
            p
        with _ ->
            Chunk.decRef p
            reraise()
    let applyStage inputs =
        (stage.Build()).Apply false (AsyncSeq.ofSeq inputs)
    if op = "convolve" then
        use source = openInput ()
        let planes = Array.init n (fun _ -> read source)
        let run () =
            planes |> Seq.map (fun p -> Chunk.incRef p |> ignore; p)
            |> applyStage |> AsyncSeq.toListAsync |> Async.RunSynchronously
        let save results =
            use dest = File.Create(output)
            results |> List.iter (writeChunk dest)
        try
            measure run (List.iter Chunk.decRef) save
            if planes |> Array.exists (fun p -> p.RefCount.Value <> 1) then
                failwith "Incorrect convolution input reference count"
        finally
            Array.iter Chunk.decRef planes
    else
        let run () =
            use source = openInput ()
            use dest = File.Create(output)
            let inputs = Seq.init n (fun _ -> read source)
            let write p =
                try writeChunk dest p
                finally Chunk.decRef p
            if op = "copy" then Seq.iter write inputs
            else applyStage inputs |> AsyncSeq.iter write |> Async.RunSynchronously
        measure run ignore ignore

let masks (args: string[]) op n =
    use source = File.OpenRead(args[2])
    use dest = File.Create(args[3])
    let size = uint64 n
    if op = "threshold" then
        let input = Chunk.create<uint16> (size, size, size)
        try
            source.ReadExactly(input.Bytes, 0, input.ByteLength)
            measure (fun () -> ChunkCore.ChunkFunctions.thresholdToUInt8Chunk<uint16> 128.0 input)
                Chunk.decRef (writeChunk dest)
        finally
            Chunk.decRef input
    else
        let stage =
            match op with
            | "dilate" -> StackProcessing.binaryDilate 1u
            | "erode" -> StackProcessing.binaryErode 1u
            | "dilate3" -> StackProcessing.binaryDilate 3u
            | _ -> invalidArg "op" op
        let planes = Array.init n (fun _ ->
            let p = Chunk.create<byte> (size, size, 1UL)
            source.ReadExactly(p.Bytes, 0, p.ByteLength)
            p)
        let run () =
            // Keep the original rental alive across trials. Each stage consumes a reference.
            let inputs = seq { for p in planes do
                                   Chunk.incRef p |> ignore
                                   yield p }
            (stage.Build()).Apply false (AsyncSeq.ofSeq inputs)
            |> AsyncSeq.toListAsync |> Async.RunSynchronously
        try
            measure run (List.iter Chunk.decRef) (List.iter (writeChunk dest))
            if planes |> Array.exists (fun p -> p.RefCount.Value <> 1) then
                failwith "Incorrect input reference count"
        finally
            Array.iter Chunk.decRef planes

[<EntryPoint>]
let main args =
    let op, n = args[0], int args[1]
    StackProcessing.setWorkers 1
    match op with
    | "convolve" | "convolve-io" | "copy" -> convolution op n args[2] args[3] args
    | _ -> masks args op n
    0
