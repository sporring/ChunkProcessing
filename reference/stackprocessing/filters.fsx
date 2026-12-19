// Exercise the public stages, including their native loops and plane windows.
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
open StackProcessing

let cases name =
    let path = Path.Combine(__SOURCE_DIRECTORY__, "../../tests/fixtures", name + ".json")
    JsonSerializer.Deserialize<JsonElement>(File.ReadAllText path).EnumerateArray()

let field (c: JsonElement) (key: string) = c.GetProperty key
let numbers convert (array: JsonElement) = array.EnumerateArray() |> Seq.map convert |> Seq.toArray
let shape c = field c "shape_zyx" |> numbers _.GetInt32()
let singles = numbers _.GetSingle()
let ushorts = numbers _.GetUInt16()

let run (dims: int[]) (data: 'T[]) (stage: SlimPipeline.Stage<Chunk<'T>, Chunk<'T>>) =
    let depth, height, width = dims[0], dims[1], dims[2]
    let size = uint64 width, uint64 height, 1UL
    let count = width * height
    if data.Length <> depth * count then failwith "Invalid fixture shape"
    let inputs =
        Array.init depth (fun z ->
            let plane = Chunk.create<'T> size
            data.AsSpan(z * count, count).CopyTo(Chunk.span plane)
            plane)
    // The pipeline consumes the input references and transfers the outputs to us.
    let outputs =
        (stage.Build()).Apply false (AsyncSeq.ofSeq inputs)
        |> AsyncSeq.toListAsync |> Async.RunSynchronously
    try
        if outputs.Length <> depth || outputs |> List.exists (fun p -> p.Size <> size) then
            failwith "Shape changed"
        outputs |> List.map (fun p -> (Chunk.span p).ToArray()) |> Array.concat
    finally
        outputs |> List.iter Chunk.decRef
        if inputs |> Array.exists (fun p -> p.RefCount.Value <> 0) then failwith "Unreleased input"

let exact name expected actual =
    if actual <> expected then failwithf "%s expected %A, got %A" name expected actual

let close name expected actual =
    Array.iteri2 (fun i e a ->
        if not (MathF.Abs(a - e) <= 1e-6f * (1.0f + MathF.Abs e)) then
            failwithf "%s at %d expected %g, got %g" name i e a) expected actual

let convolution () =
    for c in cases "convolution-3d" do
        let name = (field c "id").GetString()
        let k = field c "kernel_shape_zyx" |> numbers _.GetInt32()
        let taps = field c "weights" |> singles
        let kernel = Array3D.init k[2] k[1] k[0] (fun x y z -> taps[(z * k[1] + y) * k[2] + x])
        let source, expected = field c "input", field c "expected"
        match (field c "dtype").GetString() with
        | "uint16" ->
            run (shape c) (ushorts source) (convolve<uint16> kernel) |> exact name (ushorts expected)
            if name = "orientation" then
                for axis, stage in [2, convolveX<uint16> taps
                                    1, convolveY<uint16> taps
                                    0, convolveZ<uint16> taps] do
                    let dims = Array.create 3 1
                    dims[axis] <- taps.Length
                    run dims (ushorts source) stage |> exact $"axis {axis}" (ushorts expected)
        | "float32" ->
            run (shape c) (singles source) (convolve<float32> kernel) |> exact name (singles expected)
        | dtype -> failwithf "Unknown type %s" dtype

let gaussian () =
    // At sigma 2 the public default has five taps. Only the center survives
    // on a singleton volume with a zero exterior, once for each axis.
    let center = 1.0 / (1.0 + 2.0 * (Math.Exp(-0.125) + Math.Exp(-0.5)))
    run [|1; 1; 1|] [|1.0f|] (gaussianFilter<float32> 2.0 None)
    |> close "singleton" [|float32 (center * center * center)|]
    for c in cases "gaussian-3d" do
        let name = (field c "id").GetString()
        let sigma = field c "sigma_zyx" |> numbers _.GetDouble()
        let taps = field c "stack_weights_zyx" |> numbers singles
        let radii =
            match field c "radius_zyx" with
            | r when r.ValueKind = JsonValueKind.Null ->
                if Array.exists ((<>) sigma[0]) sigma then failwith "Expected isotropic defaults"
                None
            | r -> Some (r |> numbers _.GetInt32())
        let publicStage isotropic xyz =
            match radii with
            | None -> isotropic sigma[0] None
            | Some r ->
                let window axis = Some (uint (2 * r[axis] + 1))
                xyz sigma[2] (window 2) sigma[1] (window 1) sigma[0] (window 0)
        for axis in 0..2 do
            let expected = taps[axis]
            let radius =
                match radii with
                | None -> int (Math.Ceiling sigma[axis])
                | Some r -> r[axis]
            StackConvolve.gaussianKernel sigma[axis] radius
            |> close $"{name} taps {axis}" expected
        let z, y, x = taps[0], taps[1], taps[2]
        let source, expected = field c "input", field c "stackprocessing"
        match (field c "dtype").GetString() with
        | "uint16" ->
            let apply = run (shape c)
            let input = ushorts source
            let afterX = apply input (convolveX<uint16> x)
            exact "X" (field c "stack_after_x" |> ushorts) afterX
            let afterY = apply afterX (convolveY<uint16> y)
            exact "XY" (field c "stack_after_xy" |> ushorts) afterY
            let check = exact name (ushorts expected)
            apply afterY (convolveZ<uint16> z) |> check
            apply input (separableConvolve<uint16> x y z) |> check
            apply input (publicStage gaussianFilter<uint16> gaussianFilterXYZ<uint16>) |> check
        | "float32" ->
            let apply = run (shape c) (singles source)
            let check = close name (singles expected)
            apply (separableConvolve<float32> x y z) |> check
            apply (publicStage gaussianFilter<float32> gaussianFilterXYZ<float32>) |> check
        | dtype -> failwithf "Unknown type %s" dtype

let rejects name build =
    try
        build () |> ignore
        failwithf "%s accepted" name
    with :? ArgumentException -> ()

let compatibility () =
    let hist : Histogram<uint16> = { Counts = Map.ofList [0us, 3UL; 10us, 3UL]; Binning = None }
    otsuThresholdFromHistogram hist |> exact "Otsu midpoint" 5.0
    momentsThresholdFromHistogram hist |> exact "moments midpoint" 5.0
    let constant = { hist with Counts = Map.ofList [7us, 6UL] }
    otsuThresholdFromHistogram constant |> exact "constant Otsu" 7.0
    quantiles [0.; 0.5; 1.] hist |> exact "nearest ranks" [0.; 0.; 10.]
    run [|1;1;1|] [|7uy|] (medianUInt8 1) |> exact "median zero exterior" [|0uy|]
    let ramp = Array.init 125 (fun index -> float32 (index % 5))
    let center stage = (run [|5;5;5|] ramp stage)[62]
    center (finiteDiffX<float32> 1u) |> exact "signed first derivative" -1.0f
    center (sobelMagnitude ()) |> exact "Sobel scale" 2.0f
    let impulse = Array.init 27 (fun i -> if i = 13 then 1uy else 0uy)
    let contour flag = run [|3;3;3|] impulse (binaryContour flag)
    exact "contour switch" (contour true) (contour false)
    printfn "StackProcessing histogram, derivative, median and contour checks passed"

rejects "even kernel" (fun () -> convolve<uint16> (Array3D.create 1 2 1 1.0f))
rejects "empty axis" (fun () -> convolveZ<uint16> [||])
rejects "zero sigma" (fun () -> gaussianFilter<uint16> 0.0 None)
rejects "even window" (fun () -> gaussianFilter<uint16> 1.0 (Some 2u))

let original = getWorkers ()
try
    for workers in [1; 2] do
        setWorkers workers
        convolution ()
        gaussian ()
        compatibility ()
        printfn "StackProcessing 3D convolution and Gaussian fixtures passed (%d workers)" workers
finally
    setWorkers original
