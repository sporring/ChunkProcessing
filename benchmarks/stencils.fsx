// Run only against the existing release Chunk.Core and matching native libraries.
#r "Chunk.Core.dll"
open System
open System.Diagnostics
open System.Globalization
open System.Runtime.InteropServices
open ChunkProcessing
module K = ChunkCore.ChunkFunctions
CultureInfo.CurrentCulture <- CultureInfo.InvariantCulture

let measure name size batch (routes:(string*(unit->unit))[]) =
    let samples=Array.init routes.Length (fun _ -> ResizeArray<float>())
    let allocations=Array.zeroCreate<int64> routes.Length
    for i in Array.append [|0..routes.Length-1|] [|routes.Length-1 .. -1 .. 0|] do
        let _,run=routes[i]
        for j in 0..5 do
            let before=GC.GetAllocatedBytesForCurrentThread()
            let t=Stopwatch.GetTimestamp()
            for _ in 1..batch do run()
            let elapsed=Stopwatch.GetElapsedTime(t).TotalMilliseconds
            if j>0 then allocations[i] <- allocations[i]+GC.GetAllocatedBytesForCurrentThread()-before
            samples[i].Add(elapsed / float batch)
    for i in 0..routes.Length-1 do
        let a=samples[i].ToArray()
        let steady=Array.append a[1..5] a[7..11]
        let s=Array.sort steady
        printfn "%s,%d,%s,%d,%.7f,%.7f,%.7f,%d,%s" name size (fst routes[i]) batch a[0] a[6] ((s[4]+s[5])/2.) (allocations[i]/int64(10*batch)) (steady |> Array.map (sprintf "%.7f") |> String.concat ",")

let stencils h w timed first last =
    let rng=Random 32
    let shape=Shape3(uint64(last-first+1),uint64 h,uint64 w)
    let targetZ=uint64(1-first)
    let n=h*w
    let create ()=Chunk.create<float32> (uint64 w,uint64 h,1UL)
    let src=Array.init 3 (fun _ -> create())
    for p in src do
        let v=Chunk.span p
        for i in 0..n-1 do v[i] <- float32(rng.NextDouble()*200.-100.)
    if first=1 then (Chunk.span src[0]).Clear()
    if last=1 then (Chunk.span src[2]).Clear()
    let descriptor z (p:Chunk.Chunk<float32>)=Plane(uint64 z,p.Bytes,p.ByteLength)
    let planes=Array.mapi descriptor src
    let active=Array.mapi descriptor src[first..last]
    let results=Array.init 6 (fun _ -> create())
    let tmp=Array.init 4 (fun _ -> create())
    let scratch=Array.mapi (fun z p -> descriptor (min 2 z) p) tmp
    let axis a (inputs:Plane[]) start (taps:float32[]) (output:Chunk.Chunk<float32>) =
        let count=if a=Axis.Z then 3 else 1
        let z=if a=Axis.Z then 1UL else inputs[start].Z
        Native.ConvolveAxisPlaneInto(3UL,uint64 h,uint64 w,z,ReadOnlySpan<Plane>(inputs,start,count),a,ReadOnlySpan<float32>(taps),Chunk.span output)
    let first,second=[|0.5f;0.f;-0.5f|],[|1.f;-2.f;1.f|]
    let smooth,diff=[|0.25f;0.5f;0.25f|],[|-1.f;0.f;1.f|]
    let composed op () =
        let diagonals a b c =
            axis Axis.X planes 1 second results[a]
            axis Axis.Y planes 1 second results[b]
            axis Axis.Z planes 0 second results[c]
        let mixed a i =
            for j in 0..2 do axis a planes j first tmp[j]
            axis Axis.Z scratch 0 first results[i]
        match op with
        | "gradient" ->
            axis Axis.X planes 1 first results[0]
            axis Axis.Y planes 1 first results[1]
            axis Axis.Z planes 0 first results[2]
        | "hessian" ->
            diagonals 0 3 5
            axis Axis.X planes 1 first tmp[1]
            axis Axis.Y scratch 1 first results[1]
            mixed Axis.X 2
            mixed Axis.Y 4
        | "laplacian" ->
            diagonals 0 1 2
            let a,b,c = results[0],results[1],results[2]
            let x=Chunk.span a
            let y=Chunk.span b
            let z=Chunk.span c
            for j in 0..n-1 do x[j] <- x[j]+y[j]+z[j]
        | _ ->
            axis Axis.Z planes 0 smooth tmp[1]
            axis Axis.Y scratch 1 smooth tmp[0]
            axis Axis.X scratch 0 diff results[0]
            axis Axis.Z planes 0 smooth tmp[1]
            axis Axis.X scratch 1 smooth tmp[0]
            axis Axis.Y scratch 0 diff results[1]
            for j in 0..2 do
                axis Axis.X planes j smooth tmp[3]
                axis Axis.Y scratch 3 smooth tmp[j]
            axis Axis.Z scratch 0 diff results[2]
            let x=Chunk.span results[0]
            let y=Chunk.span results[1]
            let z=Chunk.span results[2]
            for j in 0..n-1 do x[j] <- sqrt(x[j]*x[j]+y[j]*y[j]+z[j]*z[j])
    let fused op () =
        let p=ReadOnlySpan<Plane>(active)
        match op with
        | "gradient" -> Native.GradientPlaneInto(shape,targetZ,p,Chunk.span results[0],Chunk.span results[1],Chunk.span results[2])
        | "hessian" -> Native.HessianPlaneInto(shape,targetZ,p,Chunk.span results[0],Chunk.span results[1],Chunk.span results[2],Chunk.span results[3],Chunk.span results[4],Chunk.span results[5])
        | "laplacian" -> Native.LaplacianPlaneInto(shape,targetZ,p,Chunk.span results[0])
        | _ -> Native.SobelMagnitudePlaneInto(shape,targetZ,p,Chunk.span results[0])
    let original op save =
        let output i p = if save then (Chunk.span p).CopyTo(Chunk.span results[i])
        match op with
        | "gradient" | "hessian" ->
            let v=if op="gradient" then K.gradientVectorFromSmoothedNative src else K.hessianUpperFromSmoothedNative src
            try if save then Array.iteri output v.Components
            finally Chunk.decRefVector v
        | _ ->
            let p=if op="laplacian" then K.laplacianFromSmoothedNative src else K.sobelMagnitudeFromNativeFloat32 src
            try if save then output 0 p
            finally Chunk.decRef p
    try
        for op,count in ["gradient",3;"hessian",6;"laplacian",1;"sobel",1] do
            original op true
            let expected=Array.init count (fun i -> (Chunk.span results[i]).ToArray())
            for fn in [composed op;fused op] do
                for i in 0..count-1 do (Chunk.span results[i]).Fill(Single.NaN)
                fn()
                for i in 0..count-1 do
                    let a=Chunk.span results[i]
                    for j in 0..n-1 do
                        let v=expected[i][j]
                        let tol=if op="sobel" then 1e-6f*(1.f+abs v) else 0.f
                        if not(abs(a[j]-v)<=tol) then failwithf "%s plane %d at %d: %g vs %g" op i j a[j] v
            if timed then
                measure op w (max 1 (100000/n)) [|"stack", (fun () -> original op false);"axis",composed op;"fused",fused op|]
    finally
        for group in [src;tmp;results] do Array.iter Chunk.decRef group

let histogram n name length wrap (input:Chunk.Chunk<'T>) (update:Chunk.Chunk<'T> -> uint64[] -> unit) =
    try
        Random(42).NextBytes(input.Bytes.AsSpan(0,input.ByteLength))
        let a,b=Array.zeroCreate length,Array.zeroCreate length
        let target=wrap a
        let original ()=K.addDenseChunkInto<'T> target input
        let native ()=update input b
        if n=8192 then
            // Exercise the long loop before timing tiny slices. Short loops
            // alone can remain in the initial JIT tier for the entire sweep.
            for _ in 1..512 do
                original()
                native()
            System.Threading.Thread.Sleep(100)
        else
            measure name n (max 32 (300000/n)) [|"stack",original;"rust",native|]
        if a<>b then failwith "histogram mismatch"
    finally Chunk.decRef input

printfn "operation,width,route,batch,warm1_ms,warm2_ms,median_ms,managed_bytes,run1,run2,run3,run4,run5,run6,run7,run8,run9,run10"
for n in [1;9;129] do
    for first,last in [0,2;0,1;1,2;1,1] do stencils 3 n false first last
for n in [64;256;512] do stencils n n true 0 2
for n in [8192;65536;4096;1024;256;64] do
    let size=uint64 n,1UL,1UL
    histogram n "histogram_u8" 256 K.UInt8Counts (Chunk.create<byte> size)
        (fun p b -> Native.AccumulateHistogramInto(Span<byte>.op_Implicit(Chunk.span p),b.AsSpan()))
    histogram n "histogram_i8" 256 K.Int8Counts (Chunk.create<sbyte> size)
        (fun p b -> Native.AccumulateHistogramInto(Span<sbyte>.op_Implicit(Chunk.span p),b.AsSpan()))
    histogram n "histogram_u16" 65536 K.UInt16Counts (Chunk.create<uint16> size)
        (fun p b -> Native.AccumulateHistogramInto(Span<uint16>.op_Implicit(Chunk.span p),b.AsSpan()))
    histogram n "histogram_i16" 65536 K.Int16Counts (Chunk.create<int16> size)
        (fun p b -> Native.AccumulateHistogramInto(Span<int16>.op_Implicit(Chunk.span p),b.AsSpan()))
