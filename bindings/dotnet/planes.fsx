open System
open System.IO
open System.Runtime.InteropServices
open System.Text.Json
open System.Threading.Tasks
open ChunkProcessing

let check x = if not x then failwith "Plane contract mismatch"
let rejects f =
    try f(); failwith "Expected rejection"
    with :? ArgumentException -> ()
let plane (z:int) (bytes:byte[]) length = Plane(uint64 z,bytes,length)
let floats (p:Plane) = MemoryMarshal.Cast<byte,float32>(p.Storage.AsSpan(0,p.ByteLength))
let geometry () =
    use f = JsonDocument.Parse(File.ReadAllText(Path.Combine(__SOURCE_DIRECTORY__,"../../tests/fixtures/stack-planes.json")))
    let row (key:string) = f.RootElement.GetProperty(key).EnumerateArray() |> Seq.map(fun x -> x.GetInt16()) |> Seq.toArray
    let a,b = row "lower",row "upper"
    let s,t = Shape2(1UL,3UL),Shape2(1UL,6UL)
    let d = Array.create 8 77s
    for mode,key in [Interpolation.Linear,"half_xy_z";Interpolation.Nearest,"nearest_xy_z"] do
        Native.ResizePairInto(s,t,0.5,1.,0.5,mode,ReadOnlySpan<int16>(a),ReadOnlySpan<int16>(b),d.AsSpan(1,6))
        check (d[1..6] = row key)
    Native.ResizePairInto(s,s,1.,1.,0.7,Interpolation.Linear,ReadOnlySpan<int16>(a),ReadOnlySpan<int16>(a),d.AsSpan(1,3))
    check (d[1..3]=a)
    Native.Resample2DInto(s,t,0.5,1.,Interpolation.Linear,ReadOnlySpan<int16>(a),d.AsSpan(1,6))
    check (d = [|77s;0s;0s;1s;2s;2s;0s;77s|])
    for inverse,key in [true,"inverse_shift";false,"shift"] do
        Native.Euler2DInto(s,0.,0.,0.,1.,0.,inverse,Interpolation.Linear,ReadOnlySpan<int16>(a),d.AsSpan(1,3))
        check (d[1..3]=row key)
    rejects(fun () -> Native.Resample2DInto(s,s,1.,1.,Interpolation.Linear,ReadOnlySpan<int16>(a),a.AsSpan()))
    rejects(fun () -> Native.Resample2DInto(s,s,Double.NaN,1.,Interpolation.Linear,ReadOnlySpan<int16>(a),d.AsSpan(1,3)))
    check (a = row "lower")

let distance () =
    let shape = Shape3(5UL,1UL,3UL)
    let req = Native.DistanceScratchFor(shape,2u,2u)
    check (req.FieldLength=15 && req.LineBytes=120 && req.LineAlignment=8)
    let field = Array.create 16 77.
    let line = Array.create 128 99uy
    let masks = Array.init 5 (fun i -> plane i [|0uy;(if i=2 then 255uy else 0uy);0uy;77uy|] 3)
    let dst = Array.init 5 (fun i -> plane i (Array.create 16 99uy) 12)
    let apply z n start count =
        Native.SignedDistanceSlabInto(shape,2u,ReadOnlySpan<Plane>(masks,start,count),ReadOnlySpan<Plane>(dst,z,n),field.AsSpan(),line.AsSpan())
    rejects(fun () -> apply 1 2 0 4)
    rejects(fun () -> Native.SignedDistanceSlabInto(shape,2u,ReadOnlySpan<Plane>(masks),ReadOnlySpan<Plane>(dst,1,2),field.AsSpan(0,14),line.AsSpan()))
    rejects(fun () -> Native.SignedDistanceSlabInto(shape,2u,ReadOnlySpan<Plane>(masks),ReadOnlySpan<Plane>(dst,1,2),field.AsSpan(),line.AsSpan(1,120)))
    let alias = [|dst[1];plane 2 dst[1].Storage 12|]
    rejects(fun () -> Native.SignedDistanceSlabInto(shape,2u,ReadOnlySpan<Plane>(masks),ReadOnlySpan<Plane>(alias),field.AsSpan(),line.AsSpan()))
    check (dst |> Array.forall(fun p -> p.Storage |> Array.forall ((=)99uy)))
    apply 0 2 0 4
    apply 2 2 0 5
    apply 4 1 2 3
    check ((floats dst[2]).ToArray()=[|1.f;-1.f;1.f|])
    check (Single.IsNaN((floats dst[4])[1]) && (floats dst[1])[0]=sqrt 2.f)
    check (field[15]=77. && line[120]=99uy && dst |> Array.forall(fun p -> p.Storage[12]=99uy))

let deep () =
    let shape=Shape3(67UL,1UL,1UL)
    let req=Native.DistanceScratchFor(shape,67u,2u)
    check (req.FieldLength=67 && req.LineBytes=24*67+32*134)
    let line=Array.zeroCreate<byte> req.LineBytes
    let field=Array.zeroCreate<double> req.FieldLength
    let src=Array.init 67 (fun z -> plane z [|1uy|] 1)
    let dst=Array.init 67 (fun z -> plane z (Array.create 5 88uy) 4)
    let run ()=Native.SignedDistanceSlabInto(shape,2u,ReadOnlySpan<Plane>(src),ReadOnlySpan<Plane>(dst),field.AsSpan(),line.AsSpan())
    run()
    let measure () =
        let before=GC.GetAllocatedBytesForCurrentThread()
        run()
        GC.GetAllocatedBytesForCurrentThread()-before
    check (measure()=0L)
    check ((floats dst[0])[0] = -1.f && Single.IsNaN((floats dst[1])[0]) && dst[66].Storage[4]=88uy)
    check (line[24*67..] |> Array.forall ((=)0uy))
    let saved=dst[66]
    dst[66] <- plane 66 [|0uy|] 4
    rejects run
    check (line[24*67..] |> Array.forall ((=)0uy))
    dst[66] <- saved
    run()
    let badLine=Array.create req.LineBytes 77uy
    dst[66] <- plane 66 badLine 4
    rejects(fun () -> Native.SignedDistanceSlabInto(shape,2u,ReadOnlySpan<Plane>(src),ReadOnlySpan<Plane>(dst),field.AsSpan(),badLine.AsSpan()))
    check (badLine |> Array.forall ((=)77uy))

let stencils () =
    let shape=Shape3(3UL,3UL,3UL)
    let planes=Array.init 3 (fun z ->
        let p=plane z (Array.create 40 77uy) 36
        let v=floats p
        for i in 0..8 do v[i] <- float32 (i%3+2*(i/3)+3*z)
        p)
    let a=Array.init 6 (fun _ -> Array.create 10 77.f)
    let run () =
        Native.GradientPlaneInto(shape,1UL,ReadOnlySpan<Plane>(planes),a[0].AsSpan(0,9),a[1].AsSpan(0,9),a[2].AsSpan(0,9))
        check (a[0][4] = -1.f && a[1][4] = -2.f && a[2][4] = -3.f)
        Native.HessianPlaneInto(shape,1UL,ReadOnlySpan<Plane>(planes),a[0].AsSpan(0,9),a[1].AsSpan(0,9),a[2].AsSpan(0,9),a[3].AsSpan(0,9),a[4].AsSpan(0,9),a[5].AsSpan(0,9))
        for i in 0..5 do check (a[i][4]=0.f && a[i][9]=77.f)
        Native.LaplacianPlaneInto(shape,1UL,ReadOnlySpan<Plane>(planes),a[1].AsSpan(0,9))
        check (a[1][4]=0.f)
        Native.SobelMagnitudePlaneInto(shape,1UL,ReadOnlySpan<Plane>(planes),a[0].AsSpan(0,9))
        check (a[0][4]=sqrt 56.f)
    rejects(fun () -> Native.GradientPlaneInto(shape,1UL,ReadOnlySpan<Plane>(planes),a[0].AsSpan(0,9),a[1].AsSpan(0,9),a[0].AsSpan(0,9)))
    rejects(fun () -> Native.LaplacianPlaneInto(shape,1UL,ReadOnlySpan<Plane>(planes,0,2),a[0].AsSpan(0,9)))
    rejects(fun () -> Native.SobelMagnitudePlaneInto(shape,1UL,ReadOnlySpan<Plane>(planes),floats planes[0]))
    check (a[0][0]=77.f)
    run()
    let before=GC.GetAllocatedBytesForCurrentThread()
    for _ in 1..100 do run()
    check (before=GC.GetAllocatedBytesForCurrentThread())

let counts () =
    let x = [|Int16.MinValue; -1s; 0s; Int16.MaxValue;1s|]
    let bins = Array.zeroCreate<uint64> 65536
    let expected = Array.zeroCreate<uint64> 65536
    Native.HistogramInto(ReadOnlySpan<int16>(Array.append x x),expected.AsSpan())
    for _ in 1..2 do Native.AccumulateHistogramInto(ReadOnlySpan<int16>(x),bins.AsSpan())
    Native.AccumulateHistogramInto(ReadOnlySpan<int16>.Empty,bins.AsSpan())
    check (bins=expected)
    let b=Array.create 256 8UL
    Native.AccumulateHistogramInto(ReadOnlySpan<sbyte>([|-128y;127y|]),b.AsSpan())
    check (b[0]=9UL && b[255]=9UL)
    rejects(fun () -> Native.AccumulateHistogramInto(ReadOnlySpan<byte>([|0uy|]),b.AsSpan(0,255)))
    b[0] <- UInt64.MaxValue
    try Native.AccumulateHistogramInto(ReadOnlySpan<byte>([|0uy|]),b.AsSpan());failwith "overflow"
    with :? OverflowException -> ()
    Native.AccumulateHistogramInto(ReadOnlySpan<uint16>([|65535us|]),bins.AsSpan())
    check (bins[65535]=3UL)
let cleanup () =
    let shape=Shape3(3UL,1UL,1UL)
    let planes=Array.init 3 (fun z -> plane z (Array.create 4 0uy) 4)
    let masks=Array.init 3 (fun z -> plane z (Array.create 1 1uy) 1)
    let dst=Array.zeroCreate<float32> 1
    let field=Array.zeroCreate<double> 3
    let line=Array.zeroCreate<byte> 72
    let bad=[|planes[0];plane 1 [|0uy|] 4|]
    rejects(fun () -> Native.SignedDistanceSlabInto(shape,1u,ReadOnlySpan<Plane>(masks),ReadOnlySpan<Plane>(bad),field.AsSpan(),line.AsSpan()))
    rejects(fun () -> Native.SobelMagnitudePlaneInto(shape,0UL,ReadOnlySpan<Plane>(bad),dst.AsSpan()))
    Native.SobelMagnitudePlaneInto(shape,1UL,ReadOnlySpan<Plane>(planes),dst.AsSpan())
    let a=Array.create 3 1us
    let b=Array.zeroCreate<uint16> 3
    let bins=Array.zeroCreate<uint64> 65536
    let row=Shape2(1UL,3UL)
    Native.ResizePairInto(row,row,1.,1.,0.5,Interpolation.Linear,ReadOnlySpan<uint16>(a),ReadOnlySpan<uint16>(a),b.AsSpan())
    Native.AccumulateHistogramInto(ReadOnlySpan<uint16>(b),bins.AsSpan())
    [WeakReference masks[0].Storage;WeakReference planes[0].Storage;WeakReference planes[2].Storage
     WeakReference field;WeakReference line;WeakReference dst;WeakReference a;WeakReference b;WeakReference bins]

let owners=cleanup()
GC.Collect()
GC.WaitForPendingFinalizers()
GC.Collect()
check (owners |> List.forall(fun w -> not w.IsAlive))

geometry()
distance()
deep()
Parallel.For(0,16,fun _ -> distance()) |> ignore
stencils()
counts()

let thickOwners () =
    // Two planes from one owner followed by a partial last chunk.
    let slab, tail = Array.create 80 231uy, Array.create 40 232uy
    let planes = [|Plane(0UL,slab,8,9); Plane(1UL,slab,24,9); Plane(2UL,tail,16,9)|]
    for i in 0..2 do
        let p = planes[i]
        p.Storage.AsSpan(p.ByteOffset,9).Fill(byte (i+1))
    let separate = planes |> Array.map(fun p -> Plane(p.Z,p.Storage.AsSpan(p.ByteOffset,9).ToArray(),9))
    let before = Array.copy slab, Array.copy tail
    let convolve (ps:Plane[]) (dst:byte[]) start =
        Native.ConvolvePlaneInto(3UL,3UL,3UL,1UL,ReadOnlySpan ps,3UL,1UL,1UL,
                                 ReadOnlySpan [|1.f;2.f;4.f|],dst.AsSpan(start,9))
    let median (ps:Plane[]) (dst:byte[]) =
        Native.MedianPlaneInto(Shape3(3UL,3UL,3UL),1UL,ReadOnlySpan ps,1u,dst.AsSpan(),Array.zeroCreate<byte>(27).AsSpan())
    let a,b = Array.zeroCreate<byte> 9,Array.zeroCreate<byte> 9
    convolve planes a 0
    convolve separate b 0
    check (a=b && a=Array.create 9 17uy)
    median planes a
    median separate b
    check (a=b && a[4]=2uy)
    rejects(fun () -> convolve planes slab 25)
    for offset,length in [(-1,9);(72,9);(Int32.MaxValue,9);(1,-1);(8,Int32.MaxValue)] do
        let bad = Array.copy planes
        bad[1] <- Plane(1UL,slab,offset,length)
        rejects(fun () -> convolve bad slab 48)
    check (before=(slab,tail))
    convolve planes slab 48
    check (slab[48..56]=Array.create 9 17uy && slab[47]=231uy && slab[57]=231uy)
    // Nonzero aligned offsets for packed Z pass. Misalignment must fail.
    let pass = Native.BinaryPlan(BinaryFilter.Dilate,1u)[2]
    let packed = Array.create 48 231uy
    BitConverter.GetBytes(1UL).CopyTo(packed,8)
    BitConverter.GetBytes(4UL).CopyTo(packed,24)
    let apply (ps:Plane[]) (result:uint64[]) =
        pass.ApplyPackedInto(2UL,1UL,3UL,0UL,ReadOnlySpan ps,result.AsSpan())
    let ps = [|Plane(0UL,packed,8,8);Plane(1UL,packed,24,8)|]
    let r = [|99UL|]
    rejects(fun () -> apply [|ps[0];Plane(1UL,packed,25,8)|] r)
    check (r[0]=99UL)
    apply ps r
    let independent = [|Plane(0UL,packed[8..15],8);Plane(1UL,packed[24..31],8)|]
    let other = [|99UL|]
    apply independent other
    check (r=other && r[0]=5UL)
    let start = GC.GetAllocatedBytesForCurrentThread()
    for _ in 1..100 do apply ps r
    check (GC.GetAllocatedBytesForCurrentThread()=start)
thickOwners()

let xyPlans () =
    rejects(fun () -> Native.BinaryPlanXY(BinaryFilter.Open,33u) |> ignore)
    check (Native.BinaryPlanXY(BinaryFilter.Open,0u).Length=0)
    check (Native.BinaryPlanXY(BinaryFilter.Open,3u).Length=12)
    check (Native.BinaryPlanXY(BinaryFilter.Close,5u).Length=24)
    for depth,z in [(1UL,0UL);(8UL,3UL)] do
        let mutable mask = Array.create 9 1uy
        let mutable words = Array.create 3 7UL
        for pass in Native.BinaryPlanXY(BinaryFilter.Erode,1u) do
            check (pass.InputRange(depth,z)=struct(z,1))
            let src = Array.create 56 231uy
            mask.CopyTo(src,3)
            Buffer.BlockCopy(words,0,src,24,24)
            pass.ApplyInto(depth,3UL,3UL,z,ReadOnlySpan [|Plane(z,src,3,9)|],mask.AsSpan())
            pass.ApplyPackedInto(depth,3UL,3UL,z,ReadOnlySpan [|Plane(z,src,24,24)|],words.AsSpan())
        check (mask=[|0uy;0uy;0uy;1uy;1uy;0uy;1uy;1uy;0uy|] && words=[|0UL;3UL;3UL|])
    let output = Array.create 9 1uy
    for pass in Native.BinaryPlan(BinaryFilter.Erode,1u) do
        pass.ApplyInto(1UL,3UL,3UL,0UL,ReadOnlySpan [|Plane(0UL,Array.copy output,9)|],output.AsSpan())
    check (output=Array.zeroCreate<byte> 9)
xyPlans()
printfn "Geometry, distance, stencils, counts, plane offsets and XY morphology passed"
