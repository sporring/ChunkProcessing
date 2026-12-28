open System
open System.IO
open System.Runtime.InteropServices
open System.Text.Json
open ChunkProcessing

let check ok = if not ok then failwith "FFT mismatch"
let close (a:single[]) (b:single[]) =
    check (Array.forall2 (fun x y -> abs(x-y) <= 1e-5f * (1.f + abs y)) a b)
let rejects action =
    try action(); failwith "Expected rejection"
    with :? ArgumentException -> ()
let floats (p:Plane) = MemoryMarshal.Cast<byte,single>(p.Storage.AsSpan(0,p.ByteLength))

// The same interleaved Float32 sequence as a dense NumPy complex64 volume.
let layout real =
    use doc = JsonDocument.Parse(File.ReadAllText(Path.Combine(__SOURCE_DIRECTORY__,"../../tests/fixtures/fft-layout.json")))
    let field name = doc.RootElement.GetProperty(string name).EnumerateArray() |> Seq.toArray
    let shape = field "shape_zyx" |> Array.map (fun v -> v.GetInt32())
    let d,h,w = shape[0],shape[1],shape[2]
    let cols = h * (if real then w/2+1 else w)
    let expected = field (if real then "packed_f32" else "full_f32") |> Array.map (fun v -> v.GetSingle())
    use xy = if real then FftPlan.RealXY(h,w) else FftPlan.ComplexXY(h,w)
    use z = FftPlan.ComplexZ(d)
    let work = Array.zeroCreate<single> (max xy.ForwardScratchLength z.ForwardScratchLength)
    let planes = Array.init d (fun i ->
        let input = Array.zeroCreate<single> (h*w*(if real then 1 else 2))
        if i = 0 then input[if real then w else 2*w] <- 1.f
        elif real then input[1] <- 2.f
        else
            input[2] <- 2.f
            input[3] <- 1.f
        let p = Plane(uint64 i,Array.create (8*cols+9) 193uy,8*cols)
        xy.ForwardInto(input,floats p,work)
        p)
    z.ForwardZInPlace(planes,cols,work,Span.Empty)
    for i in 0..d-1 do
        let p = planes[i]
        close ((floats p).ToArray()) expected[2*cols*i..2*cols*(i+1)-1]
        check (Array.forall ((=) 193uy) p.Storage[p.ByteLength..])

layout true
layout false

let run real =
    use xy = if real then FftPlan.RealXY(3,7) else FftPlan.ComplexXY(3,7)
    use z = FftPlan.ComplexZ(5)
    let shape = Shape3(5UL,3UL,7UL)
    use xyz = if real then FftPlan.RealXYZ(shape) else FftPlan.ComplexXYZ(shape)
    let n = if real then 21 else 42
    let cols = if real then 12 else 21
    let per = 2*cols
    let input = Array.init (5*n) (fun i -> single (i%13-6)/11.f)
    let dense = Array.zeroCreate<single> (5*per)
    xyz.ForwardInto(input,dense,Array.zeroCreate<single> xyz.ForwardScratchLength)
    let output = Array.zeroCreate<single> input.Length
    xyz.InverseInto(dense,output,Array.zeroCreate<single> xyz.InverseScratchLength)
    close output input
    let work = Array.zeroCreate<single> (max xy.ForwardScratchLength xy.InverseScratchLength)
    let zw = Array.zeroCreate<single> (max z.ForwardScratchLength z.InverseScratchLength)
    if real then
        rejects (fun () -> xyz.ForwardInPlace(dense,Array.zeroCreate<single> xyz.ForwardScratchLength))
    else
        let inplace = Array.copy input
        xyz.ForwardInPlace(inplace,Array.zeroCreate<single> xyz.ForwardScratchLength)
        close inplace dense
        xyz.InverseInPlace(inplace,Array.zeroCreate<single> xyz.InverseScratchLength)
        close inplace input
        let first = input[0..n-1]
        xy.ForwardInPlace(first,work)
        xy.InverseInPlace(first,work)
        close first input[0..n-1]
        rejects (fun () -> xy.ForwardInPlace(first,first))
    for depths in [[5];[2;1;2];[4;1];[1;1;1;1;1]] do
        let mutable offset = 0
        let planes =
          depths |> List.map (fun d ->
            let bytes = d*per*4
            let p = Plane(uint64 offset,Array.create (bytes+9) 193uy,bytes)
            for i in 0..d-1 do
                xy.ForwardInto(ReadOnlySpan(input,(i+offset)*n,n), (floats p).Slice(i*per,per),work)
            offset <- offset+d
            p) |> List.toArray
        let flat () = Array.collect (fun p -> (floats p).ToArray()) planes
        let before = flat()
        rejects (fun () -> z.ForwardZInPlace(planes,cols,zw.AsSpan(0,z.ForwardScratchLength-1),Span.Empty))
        rejects (fun () -> z.ForwardZInPlace(planes,cols+1,zw,Span.Empty))
        let p = planes[0]
        let bad = Array.copy planes
        bad[0] <- Plane(1UL,p.Storage,p.ByteLength)
        rejects (fun () -> z.ForwardZInPlace(bad,cols,zw,Span.Empty))
        if planes.Length = 5 then
            bad[0] <- Plane(0UL,planes[1].Storage,p.ByteLength)
            rejects (fun () -> z.ForwardZInPlace(bad,cols,zw,Span.Empty))
        check (before = flat())
        z.ForwardZInPlace(planes,cols,zw,Span.Empty)
        close (flat()) dense
        z.InverseZInPlace(planes,cols,zw,Span.Empty)
        close (flat()) before
        z.ForwardZInPlace(before,zw)
        close before dense
        z.InverseZInPlace(before,zw)
        for p in planes do
            for i in 0..p.ByteLength/(4*per)-1 do
                let s = (floats p).Slice(i*per,per)
                let dst = output.AsSpan((int p.Z+i)*n,n)
                if real then xy.InverseConsume(s,dst,work)
                else xy.InverseInto(s,dst,work)
            check (Array.forall ((=) 193uy) p.Storage[p.ByteLength..])
        close output input

run true
run false
let many () =
    use z = FftPlan.ComplexZ(67)
    let planes = Array.init 67 (fun i -> Plane(uint64 i,Array.zeroCreate<byte> 8,8))
    (floats planes[0])[0] <- 1.f
    let work = Array.zeroCreate<single> (max z.ForwardScratchLength z.InverseScratchLength)
    let table = Array.zeroCreate<byte> (Native.PlaneWorkspaceBytes(planes.Length))
    rejects (fun () -> z.ForwardZInPlace(planes,1,work,Span.Empty))
    let transform () =
        z.ForwardZInPlace(planes,1,work,table)
        z.InverseZInPlace(planes,1,work,table)
    transform()
    let start = GC.GetAllocatedBytesForCurrentThread()
    transform()
    check (GC.GetAllocatedBytesForCurrentThread() = start)
    check (abs ((floats planes[0])[0]-1.f) < 1e-5f)
    z.Dispose()
    try transform(); failwith "Closed plan"
    with :? ObjectDisposedException -> ()
many()

// Full groups and tails must produce identical results across plane owners.
let batched (depth:int) (cols:int) =
    use plan = FftPlan.ComplexZ(depth)
    let w = Array.zeroCreate<single> (max plan.ForwardScratchLength plan.InverseScratchLength)
    let src = Array.init (2*depth*cols) (fun i -> single (i%43-21)/43.f)
    let dense = Array.copy src
    let planes = Array.init depth (fun i ->
        let p = Plane(uint64 i,Array.create (8*cols+1) 193uy,8*cols)
        src.AsSpan(i*2*cols,2*cols).CopyTo(floats p)
        p)
    let table = Array.zeroCreate<byte> (Native.PlaneWorkspaceBytes(depth))
    plan.ForwardZInPlace(dense,w)
    plan.ForwardZInPlace(planes,cols,w,table)
    let flat () = Array.collect (fun p -> (floats p).ToArray()) planes
    check (dense = flat())
    plan.InverseZInPlace(planes,cols,w,table)
    close (flat()) src
    check (planes |> Array.forall (fun p -> p.Storage[p.ByteLength]=193uy))
batched 64 35
batched 256 2051
batched 512 35
batched 512 1023
batched 512 2047
printfn "FFT XY, Z and XYZ checks passed"
