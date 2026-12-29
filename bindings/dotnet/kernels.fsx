open System
open System.IO
open System.Runtime.InteropServices
open System.Text.Json
open ChunkProcessing

let check ok = if not ok then failwith "Plane arithmetic mismatch"
let rejects f =
    try f(); failwith "Expected rejection"
    with :? ArgumentException -> ()
let fixtures = Path.Combine(__SOURCE_DIRECTORY__, "../../tests/fixtures/plane-arithmetic.json")
let cases = JsonDocument.Parse(File.ReadAllText fixtures)
let plane z (xs:Array) =
    let n = Buffer.ByteLength xs
    let bytes = Array.create (n+3) 77uy
    Buffer.BlockCopy(xs,0,bytes,0,n)
    Plane(uint64 z,bytes,n)
for c in cases.RootElement.GetProperty("single").EnumerateArray() do
    let x,y = c[1].GetInt32(),c[3].GetInt32()
    let k = [|c[2].GetSingle()|]
    match c[0].GetString() with
    | "u8" ->
        let p = [|plane 0 [|byte x|]|]
        let dst = Array.create 3 (byte 42)
        Native.ConvolvePlaneInto(1UL,1UL,1UL,0UL,ReadOnlySpan p,1UL,1UL,1UL,ReadOnlySpan k,dst.AsSpan(1,1))
        check (dst = [|byte 42;byte y;byte 42|])
        for a in [Axis.X; Axis.Y; Axis.Z] do
            dst[1] <- byte 42
            Native.ConvolveAxisPlaneInto(1UL,1UL,1UL,0UL,ReadOnlySpan p,a,ReadOnlySpan k,dst.AsSpan(1,1))
            check (dst = [|byte 42;byte y;byte 42|])
    | "i8" ->
        let p = [|plane 0 [|sbyte x|]|]
        let dst = Array.create 3 (sbyte 42)
        Native.ConvolvePlaneInto(1UL,1UL,1UL,0UL,ReadOnlySpan p,1UL,1UL,1UL,ReadOnlySpan k,dst.AsSpan(1,1))
        check (dst = [|sbyte 42;sbyte y;sbyte 42|])
        for a in [Axis.X; Axis.Y; Axis.Z] do
            dst[1] <- sbyte 42
            Native.ConvolveAxisPlaneInto(1UL,1UL,1UL,0UL,ReadOnlySpan p,a,ReadOnlySpan k,dst.AsSpan(1,1))
            check (dst = [|sbyte 42;sbyte y;sbyte 42|])
    | "i16" ->
        let p = [|plane 0 [|int16 x|]|]
        let dst = Array.create 3 (int16 42)
        Native.ConvolvePlaneInto(1UL,1UL,1UL,0UL,ReadOnlySpan p,1UL,1UL,1UL,ReadOnlySpan k,dst.AsSpan(1,1))
        check (dst = [|int16 42;int16 y;int16 42|])
        for a in [Axis.X; Axis.Y; Axis.Z] do
            dst[1] <- int16 42
            Native.ConvolveAxisPlaneInto(1UL,1UL,1UL,0UL,ReadOnlySpan p,a,ReadOnlySpan k,dst.AsSpan(1,1))
            check (dst = [|int16 42;int16 y;int16 42|])
    | "u16" ->
        let p = [|plane 0 [|uint16 x|]|]
        let dst = Array.create 3 (uint16 42)
        Native.ConvolvePlaneInto(1UL,1UL,1UL,0UL,ReadOnlySpan p,1UL,1UL,1UL,ReadOnlySpan k,dst.AsSpan(1,1))
        check (dst = [|uint16 42;uint16 y;uint16 42|])
        for a in [Axis.X; Axis.Y; Axis.Z] do
            dst[1] <- uint16 42
            Native.ConvolveAxisPlaneInto(1UL,1UL,1UL,0UL,ReadOnlySpan p,a,ReadOnlySpan k,dst.AsSpan(1,1))
            check (dst = [|uint16 42;uint16 y;uint16 42|])
    | "i32" ->
        let p = [|plane 0 [|int x|]|]
        let dst = Array.create 3 (int 42)
        Native.ConvolvePlaneInto(1UL,1UL,1UL,0UL,ReadOnlySpan p,1UL,1UL,1UL,ReadOnlySpan k,dst.AsSpan(1,1))
        check (dst = [|int 42;int y;int 42|])
        for a in [Axis.X; Axis.Y; Axis.Z] do
            dst[1] <- int 42
            Native.ConvolveAxisPlaneInto(1UL,1UL,1UL,0UL,ReadOnlySpan p,a,ReadOnlySpan k,dst.AsSpan(1,1))
            check (dst = [|int 42;int y;int 42|])
    | _ -> failwith "Unknown fixture type"

// Shared witness for the single-rounding rule across signed and unsigned planes.
let pair = cases.RootElement
let input = JsonSerializer.Deserialize<int[]>(pair.GetProperty("pair_input")) |> Array.map byte
let weights = JsonSerializer.Deserialize<float32[]>(pair.GetProperty("pair_weights")) |> Array.rev
let unsigned = Array.create 5 99uy
let signed = Array.create 5 99y
let pairPlanes = [|plane 0 input|]
Native.ConvolveAxisPlaneInto(1UL,1UL,5UL,0UL,ReadOnlySpan pairPlanes,Axis.X,ReadOnlySpan weights,unsigned.AsSpan())
check (unsigned = (JsonSerializer.Deserialize<int[]>(pair.GetProperty("axis_x_u8")) |> Array.map byte))
Native.ConvolveAxisPlaneInto(1UL,1UL,5UL,0UL,ReadOnlySpan pairPlanes,Axis.X,ReadOnlySpan weights,signed.AsSpan())
check (signed = JsonSerializer.Deserialize<sbyte[]>(pair.GetProperty("axis_x_i8")))
Array.fill unsigned 0 5 99uy
Native.ConvolvePlaneInto(1UL,1UL,5UL,0UL,ReadOnlySpan pairPlanes,1UL,1UL,5UL,ReadOnlySpan weights,unsigned.AsSpan())
check (unsigned = (JsonSerializer.Deserialize<int[]>(pair.GetProperty("fixed_u8")) |> Array.map byte))

let floats = [|plane 0 (input |> Array.map float32)|]
let result = Array.zeroCreate<float32> 5
let centerBits = pair.GetProperty("pair_f32_center_bits").GetInt32()
Native.ConvolveAxisPlaneInto(1UL,1UL,5UL,0UL,ReadOnlySpan floats,Axis.X,ReadOnlySpan weights,result.AsSpan())
check (BitConverter.SingleToInt32Bits(result[2]) = centerBits)
result[2] <- 0.f
Native.ConvolvePlaneInto(1UL,1UL,5UL,0UL,ReadOnlySpan floats,1UL,1UL,5UL,ReadOnlySpan weights,result.AsSpan())
check (BitConverter.SingleToInt32Bits(result[2]) = centerBits)

let exercise () =
    let n = 65
    let shape = Shape3(65UL,1UL,1UL)
    let planes = Array.init n (fun z -> plane z [|byte z|])
    let taps = Array.zeroCreate<float32> n
    taps[0] <- 1.f
    taps[64] <- 2.f
    let dst = [|77uy;77uy;77uy|]
    let scratch = Array.create 66 99uy
    let count = Native.PlaneWorkspaceBytes(n)
    check (count=2080 && Native.PlaneWorkspaceBytes(64)=0)
    let ws = Array.create (count+8) 44uy
    let run (p:Plane[]) (work:byte[]) =
        Native.ConvolvePlaneInto(65UL,1UL,1UL,32UL,ReadOnlySpan p,65UL,1UL,1UL,ReadOnlySpan taps,dst.AsSpan(1,1),work.AsSpan())
    let axis () =
        Native.ConvolveAxisPlaneInto(65UL,1UL,1UL,32UL,ReadOnlySpan planes,Axis.Z,ReadOnlySpan taps,dst.AsSpan(1,1),ws.AsSpan())
    let med () =
        Native.MedianPlaneInto(shape,32UL,ReadOnlySpan planes,32u,dst.AsSpan(1,1),scratch.AsSpan(),ws.AsSpan())
    rejects(fun () -> run planes (Array.zeroCreate (count-1)))
    rejects(fun () -> Native.ConvolveAxisPlaneInto(65UL,1UL,1UL,32UL,ReadOnlySpan planes,Axis.Z,ReadOnlySpan taps,dst.AsSpan(1,1),ws.AsSpan(1)))
    rejects(fun () ->
        let coeff = MemoryMarshal.Cast<byte,float32>(ReadOnlySpan<byte>(ws,0,4*n))
        Native.ConvolveAxisPlaneInto(65UL,1UL,1UL,32UL,ReadOnlySpan planes,Axis.Z,coeff,dst.AsSpan(1,1),ws.AsSpan()))
    rejects(fun () -> Native.ConvolveAxisPlaneInto(65UL,1UL,1UL,32UL,ReadOnlySpan planes,Axis.Z,ReadOnlySpan taps,dst.AsSpan(1,1)))
    let bad = Array.copy planes
    bad[64] <- Plane(64UL,ws,1)
    rejects(fun () -> run bad ws)
    bad[64] <- Plane(64UL,ws,count-1,1)
    rejects(fun () -> run bad ws)
    check (Array.forall ((=) 44uy) ws)
    bad[64] <- Plane(64UL,planes[64].Storage,88)
    rejects(fun () -> run bad ws)
    bad[64] <- planes[63]
    rejects(fun () -> run bad ws)
    rejects(fun () -> Native.MedianPlaneInto(shape,32UL,ReadOnlySpan planes,32u,ws.AsSpan(0,1),scratch.AsSpan(),ws.AsSpan()))
    rejects(fun () -> Native.MedianPlaneInto(shape,32UL,ReadOnlySpan planes,32u,dst.AsSpan(1,1),ws.AsSpan(0,n),ws.AsSpan()))
    check (dst=[|77uy;77uy;77uy|] && scratch=Array.create 66 99uy)
    // A disjoint active range in the same backing array is legal.
    bad[64] <- Plane(64UL,ws,count,1)
    run bad ws
    check (dst[1]=44uy && ws[count]=44uy)
    let all () =
        run planes ws
        check (dst[1]=64uy)
        dst[1] <- 0uy
        axis()
        check (dst[1]=64uy)
        med()
        check (dst[1]=32uy)
    all()
    let before = GC.GetAllocatedBytesForCurrentThread()
    for _ in 1..50 do all()
    check (GC.GetAllocatedBytesForCurrentThread()=before)
    check (ws[..count-1]=Array.zeroCreate count && ws[count..]=Array.create 8 44uy)
    check (scratch[65]=99uy && dst[0]=77uy && dst[2]=77uy)
    check (Array.forall (fun (p:Plane) -> p.Storage[0]=byte p.Z && p.Storage[1]=77uy) planes)
    // At the Z face only 33 planes are live. No descriptor workspace is needed.
    let struct(first,live,length) = Native.MedianRequirementsFor(shape,0UL,32u)
    check (first=0UL && live=33 && length=65)
    Native.MedianPlaneInto(shape,0UL,ReadOnlySpan(planes,0,live),32u,dst.AsSpan(1,1),scratch.AsSpan())
    check (dst[1]=0uy)
    [WeakReference planes[0].Storage;WeakReference planes[63].Storage]
let owners = exercise()
GC.Collect()
GC.WaitForPendingFinalizers()
GC.Collect()
check (owners |> List.forall (fun w -> not w.IsAlive))
printfn "Integer planes, arbitrary supports, workspace, allocation and cleanup passed"
