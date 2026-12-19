// Check the public binary morphology stages from the pinned release build.
#r "FSharp.Control.AsyncSeq.dll"
#r "AsyncSeqExtensions.dll"
#r "SlimPipeline.dll"
#r "Chunk.Core.dll"
#r "StackProcessing.Cost.dll"
#r "StackProcessing.Core.dll"
#r "StackProcessing.dll"

open System
open System.IO
open System.Text.Json
open FSharp.Control
open StackCore

let path = Path.Combine(__SOURCE_DIRECTORY__, "../../tests/fixtures/binary-morphology.json")
let cases = JsonSerializer.Deserialize<JsonElement>(File.ReadAllText path)

for c in cases.EnumerateArray() do
    let field (key:string) = c.GetProperty(key)
    let shape = (field "shape_zyx").EnumerateArray() |> Seq.map _.GetInt32() |> Seq.toArray
    let depth, height, width = shape[0], shape[1], shape[2]
    let radius = (field "radius").GetUInt32()
    let op = (field "op").GetString()
    let hole =
        match c.TryGetProperty("hole_zyx") with
        | true, coords -> Some (coords[0].GetInt32(), coords[1].GetInt32(), coords[2].GetInt32())
        | _ -> None
    let stage =
        match op with
        | "dilate" -> StackProcessing.binaryDilate radius
        | "erode" -> StackProcessing.binaryErode radius
        | _ -> failwith "Unknown operation"
    let inputs =
        seq {
            for z in 0 .. depth - 1 do
                let plane = Chunk.create<byte> (uint64 width, uint64 height, 1UL)
                (Chunk.span plane).Fill(if op = "erode" then 1uy else 0uy)
                if op = "dilate" && z = depth / 2 then
                    plane.Bytes[height / 2 * width + width / 2] <- 1uy
                match hole with
                | Some (hz, hy, hx) when hz = z -> plane.Bytes[hy * width + hx] <- 0uy
                | _ -> ()
                yield plane
        }
    let outputs =
        (stage.Build()).Apply false (AsyncSeq.ofSeq inputs)
        |> AsyncSeq.toListAsync |> Async.RunSynchronously
    try
        let actual =
            [| for plane in outputs do
                   if plane.Size <> (uint64 width, uint64 height, 1UL) then failwith "Shape changed"
                   for y in 0 .. height - 1 do
                       let mutable row = 0
                       for x in 0 .. width - 1 do
                           let value = plane.Bytes[y * width + x]
                           if value > 1uy then failwith "Noncanonical mask"
                           row <- row ||| (int value <<< x)
                       yield row |]
        let expected = (field "rows").EnumerateArray() |> Seq.map _.GetInt32() |> Seq.toArray
        if actual <> expected then failwithf "%s radius %d: %s" op radius (JsonSerializer.Serialize actual)
    finally
        outputs |> List.iter Chunk.decRef
printfn "StackProcessing binary morphology fixtures passed"
