// Supply a matched release assembly directory via dotnet fsi --lib.
#r "ChunkProcessing.dll"
#r "Chunk.Core.dll"

open System
open System.IO
open System.Text.Json

let file = Path.Combine(__SOURCE_DIRECTORY__, "../../tests/fixtures/threshold-u16.json")
let data = JsonSerializer.Deserialize<JsonElement>(File.ReadAllText(file))
let numbers (name: string) =
    data.GetProperty(name).EnumerateArray() |> Seq.map (fun x -> x.GetUInt16()) |> Seq.toArray

let check () =
    let shape = numbers "shape_zyx" |> Array.map uint64
    let size = shape[2], shape[1], shape[0]
    let level = data.GetProperty("threshold").GetDouble()
    let values = numbers "input"
    let expected = numbers "stackprocessing_u8" |> Array.map byte
    let input = Chunk.create<uint16> size
    try
        if input.ByteLength <> 2 * values.Length then failwith "Invalid shape"
        values.AsSpan().CopyTo(Chunk.span input)
        let result = ChunkCore.ChunkFunctions.thresholdToUInt8Chunk level input
        try
            let actual = (Chunk.span result).ToArray()
            if result.Size <> size || actual <> expected then failwithf "Unexpected result %A" actual
            if (Chunk.span input).ToArray() <> values then failwith "Input mutated"
        finally
            Chunk.decRef result
    finally
        Chunk.decRef input
    printfn "StackProcessing threshold integration passed against the frozen fixture"

check ()
