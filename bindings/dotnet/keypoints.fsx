open System
open System.IO
open System.Text.Json
open ChunkProcessing

let check ok = if not ok then failwith "Keypoint mismatch"
let rejects action =
    try
        action()
        failwith "Expected rejection"
    with :? ArgumentException -> ()

let plan = Native.PlanTensorKeypoints(3.,1.5)
check (plan.Initial.Radius = 9 && plan.Integration.Radius = 5 && plan.SourceRadius = 16)
for bad in [0.; -1.; nan; infinity; Double.MaxValue] do
    rejects (fun () -> Native.PlanTensorKeypoints(1.,bad) |> ignore)

let response () =
    use f = JsonDocument.Parse(File.ReadAllText(Path.Combine(__SOURCE_DIRECTORY__,"../../tests/fixtures/keypoints.json")))
    let cases = f.RootElement.EnumerateArray() |> Seq.toArray
    let a = Array.init 6 (fun j -> cases |> Array.map (fun v -> v.GetProperty("tensor").[j].GetSingle()))
    let n = cases.Length
    let dst = Array.create (n+2) -77.f
    let call kind k (output:single[]) start length =
        Native.TensorResponse3Into(a[0],a[1],a[2],a[3],a[4],a[5],kind,k,output.AsSpan(start,length))
    for channel in a do rejects (fun () -> call TensorResponse.Harris 0.f channel 0 n)
    rejects (fun () -> call (enum<TensorResponse> 99) 0.f dst 1 n)
    rejects (fun () -> call TensorResponse.Harris 0.f dst 1 (n-1))
    check (Array.forall ((=) -77.f) dst)
    for kind in [TensorResponse.Harris; TensorResponse.Forstner] do
        call kind (if kind=TensorResponse.Harris then 1.f/32.f else nanf) dst 1 n
        for i,v in Array.indexed cases do
            let d,t = v.GetProperty("det").GetSingle(),v.GetProperty("trace").GetSingle()
            let expected = if kind=TensorResponse.Harris then d-t*t*t/32.f elif t=0.f then 0.f else d/t
            check (dst[1+i]=expected)
        check (dst[0]= -77.f && dst[n+1]= -77.f)

let peaks () =
    let shape = Shape2(3UL,3UL)
    let side,mid = Array.zeroCreate<single> 9, Array.zeroCreate<single> 9
    let dst = Array.create 5 -1
    let run t = Native.StrictMaximaPlaneInto(shape,side,mid,side,t,dst.AsSpan(1,3))
    rejects (fun () -> Native.StrictMaximaPlaneInto(shape,side,mid,side,0.,Span<int>.Empty) |> ignore)
    rejects (fun () -> Native.StrictMaximaPlaneInto(shape,side,mid,ReadOnlySpan(side,1,8),0.,dst) |> ignore)
    check (Native.StrictMaximaPlaneInto(Shape2(1UL,9UL),side,mid,side,0.,Span<int>.Empty)=0)
    for v in [nanf;1.f;infinityf] do
        mid[4] <- v
        for other in [nanf;1.f;infinityf;0.f] do
            side[0] <- other
            for t in [nan;1.;Double.BitIncrement(1.);infinity] do
                let expected = float v >= t && not (v <= other)
                check (run t = (if expected then 1 else 0))
    check (dst = [|-1;4;-1;-1;-1|])

let edges () =
    let src = [|1.f;3.f;6.f;9.f|]
    let dst = Array.create 6 77.f
    let taps = [|1.f;2.f;3.f|]
    let call axis edge (output:single[]) offset =
        Native.ConvolveAxisPlaneInto(Shape2(2UL,2UL),src,axis,taps,edge,output.AsSpan(offset,4))
    rejects (fun () -> call Axis.Z PlaneBoundary.Zero dst 1)
    rejects (fun () -> call Axis.X (enum<PlaneBoundary> 6) dst 1)
    rejects (fun () -> call Axis.X PlaneBoundary.Zero src 0)
    check (Array.forall ((=) 77.f) dst)
    call Axis.X PlaneBoundary.Replicate dst 1
    check (dst = [|77.f;8.f;12.f;39.f;45.f;77.f|])
    for edge in [PlaneBoundary.Periodic; PlaneBoundary.Mirror] do
        call Axis.X edge dst 1
        check (dst = [|77.f;14.f;10.f;48.f;42.f;77.f|])
    Native.ConvolveAxisPlaneInto(Shape2(2UL,2UL),src,Axis.X,taps,PlaneBoundary.Constant,dst.AsSpan(1,4),10.f)
    check (dst = [|77.f;35.f;19.f;51.f;46.f;77.f|])
    let bytes = Array.zeroCreate<byte> 20
    Buffer.BlockCopy(src,0,bytes,0,16)
    let planes = [|Plane(0UL,bytes,16)|]
    let dx,dy,dz = Array.zeroCreate<single> 4, Array.zeroCreate<single> 4, Array.zeroCreate<single> 4
    Native.GradientPlaneInto(Shape3(1UL,2UL,2UL),0UL,planes,PlaneBoundary.Replicate,dx.AsSpan(),dy.AsSpan(),dz.AsSpan())
    check (dx=[|1.f;1.f;1.5f;1.5f|] && dy=[|2.5f;3.f;2.5f;3.f|] && dz=Array.zeroCreate 4)
    check (src=[|1.f;3.f;6.f;9.f|])
response()
peaks()
edges()
printfn "Tensor planning, responses, boundaries and strict maxima passed"

let detectorChecks () =
    let plane z (values:single[]) =
        let bytes = Array.zeroCreate<byte> (4*values.Length+8)
        Buffer.BlockCopy(values,0,bytes,0,4*values.Length)
        Plane(z,bytes,4*values.Length)
    let triple v =
        Array.init 3 (fun z -> plane (uint64 z+8UL) (Array.init 9 (fun i -> if z=1 && i=4 then v else 0.f)))
    let low,mid,high = triple 0.f,triple -2.f,triple 0.f
    let shape = Shape2(3UL,3UL)
    let indices = Array.create 3 -77
    let pick (lo:Plane[]) (current:Plane[]) (hi:Plane[]) t =
        Native.StrictScaleExtremaPlaneInto(shape,lo,current,hi,t,indices.AsSpan(1,2))
    let bad = Array.copy low
    bad[1] <- low[0]
    rejects (fun () -> pick bad mid high 1. |> ignore)
    rejects (fun () -> pick [||] mid [||] 1. |> ignore)
    rejects (fun () -> pick low mid high[0..1] 1. |> ignore)
    rejects (fun () -> pick low mid high nan |> ignore)
    check (indices=[|-77;-77;-77|])
    check (pick low mid high 2.=1 && indices=[|-77;4;-77|])
    check (pick low mid high (Double.BitIncrement 2.)=0)
    check (pick [||] mid high 2.=1 && pick low mid [||] 2.=1)
    check (pick mid mid high 2.=0)
    let s = Shape3(20UL,3UL,3UL)
    let fields = Array.init 6 (fun _ -> Array.zeroCreate<single> 9)
    let lap,score = Array.zeroCreate<single> 9,Array.zeroCreate<single> 9
    let stencil (p:Plane[]) =
        Native.HessianPlaneInto(s,9UL,p,PlaneBoundary.Replicate,
            fields[0].AsSpan(),fields[1].AsSpan(),fields[2].AsSpan(),
            fields[3].AsSpan(),fields[4].AsSpan(),fields[5].AsSpan())
        Native.LaplacianPlaneInto(s,9UL,p,PlaneBoundary.Replicate,lap.AsSpan())
    let scoreInto kind sigma (dst:single[]) =
        Native.HessianResponse3Into(fields[0],fields[1],fields[2],fields[3],fields[4],fields[5],
            kind,sigma,dst.AsSpan())
    check (Native.PlanKeypointGaussian(1.5).Radius=5)
    for value in [2.f;-2.f] do
        stencil (triple value)
        check (lap[4]= -6.f*value)
        Native.UnaryInto(Unary.Abs,lap,score.AsSpan())
        Native.ArithmeticInto(Arithmetic.Multiply,score,4.f,lap.AsSpan())
        check (lap[4]=48.f)
        scoreInto HessianResponse.Blob 2. score
        check (score[4]=4096.f)
        for k in [HessianResponse.Tube;HessianResponse.Sheet] do
            scoreInto k 1. score
            check (score[4]=4.f)
    rejects (fun () -> scoreInto HessianResponse.Blob 1. fields[0])
    rejects (fun () -> scoreInto HessianResponse.Tube infinity score)
    check (score[4]=4.f)
    let run () =
        stencil mid
        scoreInto HessianResponse.Blob 1. score
        pick low mid high 1.
    for _ in 1..100 do run() |> ignore
    let start = GC.GetAllocatedBytesForCurrentThread()
    for _ in 1..1000 do run() |> ignore
    check (GC.GetAllocatedBytesForCurrentThread()=start)
detectorChecks()
printfn "Hessian, LoG and DoG binding checks passed"

let pinLifetime () =
    let storage = Array.init 9 (fun _ -> Array.zeroCreate<byte> 36)
    let planes = Array.init 9 (fun i -> Plane(uint64 (i%3),storage[i],36))
    let dst = Array.zeroCreate<int> 1
    let run () =
        Native.StrictScaleExtremaPlaneInto(Shape2(3UL,3UL),ReadOnlySpan(planes,0,3),
            ReadOnlySpan(planes,3,3),ReadOnlySpan(planes,6,3),0.,dst.AsSpan())
    check (run()=0)
    planes[8] <- Plane(2UL,storage[8],37)
    rejects (fun () -> run() |> ignore)
    storage |> Array.map (fun v -> WeakReference(v))
let handles = pinLifetime()
GC.Collect()
GC.WaitForPendingFinalizers()
GC.Collect()
check (handles |> Array.forall (fun h -> not h.IsAlive))

// Two exterior pairs close a single foreground voxel, without zero-plane rentals.
let meshProbe () =
    let shape = Shape2(1UL,1UL)
    let src = [|1us|]
    let faces = Array.zeroCreate<Triangle> 13
    let extract () =
        let mutable total = 0
        let mutable area = 0.
        for z = -1 to 0 do
            let mutable pos = Nullable 0UL
            while pos.HasValue do
                let batch =
                    Native.MarchingTetrahedraPaddedPlaneInto<uint16>(shape,
                        (if z < 0 then ReadOnlySpan<uint16>.Empty else ReadOnlySpan src),
                        (if z < 0 then ReadOnlySpan src else ReadOnlySpan<uint16>.Empty),
                        Point3(0.,0.,float z),Point3(0.,0.,float(z+1)),0.5,pos.Value,faces.AsSpan(0,12))
                if total = 0 then check (faces[0].A = Point3(-0.5,-0.5,-0.5))
                total <- total + batch.Written
                area <- area + Native.SurfaceArea(ReadOnlySpan(faces,0,batch.Written),1.,1.,1.)
                pos <- batch.NextCell
        check (total = 24 && area > 0. && faces[12] = Unchecked.defaultof<Triangle>)
    extract ()
    let before = GC.GetAllocatedBytesForCurrentThread()
    for _ = 1 to 16 do extract ()
    check (GC.GetAllocatedBytesForCurrentThread() = before)
    let p = Point3(0.,0.,0.)
    rejects (fun () -> Native.MarchingTetrahedraPaddedPlaneInto<uint16>(shape,ReadOnlySpan src,ReadOnlySpan src,p,p,0.5,0UL,faces.AsSpan(0,11)) |> ignore)
    let triangles = [|Triangle(p,Point3(1.,0.,0.),Point3(0.,1.,0.)); Triangle(p,Point3(0.,1.,0.),Point3(0.,0.,1.))|]
    check (Native.SurfaceArea(ReadOnlySpan triangles,2.,3.,5.)=10.5)
    rejects (fun () -> Native.SurfaceArea(ReadOnlySpan triangles,0.,1.,1.) |> ignore)
meshProbe ()

let openAndCaps () =
    let shape = Shape2(2UL,2UL)
    let p=Point3(0.,0.,0.)
    let data=[|-1.;3.;-1.;3.|]
    let faces=Array.zeroCreate<Triangle> 13
    let extract() =
        let measured=Native.MarchingTetrahedraPlaneInto<double>(shape,ReadOnlySpan data,ReadOnlySpan data,p,0.,0UL,faces.AsSpan(0,12))
        check (not measured.NextCell.HasValue && Native.SurfaceArea(ReadOnlySpan(faces,0,measured.Written),1.,1.,1.)=1.)
        let mutable extra=0.
        for i=1 to 6 do
            let cap=Native.SurfaceCapsPlaneInto<double>(shape,ReadOnlySpan data,ReadOnlySpan data,p,0.,enum<SurfaceFace> i,0UL,faces.AsSpan(0,4))
            extra <- extra + Native.SurfaceArea(ReadOnlySpan(faces,0,cap.Written),1.,1.,1.)
        check (extra=4. && faces[12]=Unchecked.defaultof<Triangle>)
    extract()
    let before=GC.GetAllocatedBytesForCurrentThread()
    for _=1 to 16 do extract()
    check (before=GC.GetAllocatedBytesForCurrentThread())
    rejects (fun () -> Native.MarchingTetrahedraPlaneInto<double>(shape,ReadOnlySpan.Empty,ReadOnlySpan data,p,0.,0UL,faces.AsSpan()) |> ignore)
    rejects (fun () -> Native.SurfaceCapsPlaneInto<double>(shape,ReadOnlySpan data,ReadOnlySpan data,p,0.,enum<SurfaceFace> 0,0UL,faces.AsSpan()) |> ignore)
openAndCaps()

let stationary () =
    let shape = Shape3(4UL,4UL,4UL)
    let src = Array.init 64 (fun i ->
        let x,y,z = float (i%4)-1.25,float (i/4%4)-1.5,float (i/16)-1.75
        x*x+2.*y*y+3.*z*z)
    let planes=Array.init 4 (fun i ->
        let data=Array.zeroCreate<byte> 136
        Buffer.BlockCopy(src,128*i,data,8,128)
        Plane(uint64 i,data,8,128))
    let dst=Array.zeroCreate<CriticalPoint> 6
    let b=Native.ExtremaInto<double>(shape,ReadOnlySpan src,0UL,dst.AsSpan())
    check (b.Written=1 && not b.NextCell.HasValue && dst[0].Kind=CriticalKind.Minimum)
    let hit=dst[0]
    check (hit.Position=Point3(1.25,1.5,1.75) && hit.Largest=6. && hit.Smallest=2.)
    let streamed=Native.ExtremaPlaneInto<double>(shape,ReadOnlySpan planes,1UL,0UL,dst.AsSpan())
    check (streamed=b && hit=dst[0])
    let h=Array.zeroCreate<double> 6
    Native.HessianAtInto<double>(shape,ReadOnlySpan src,hit.Position,h.AsSpan())
    check (Native.Determinant(ReadOnlySpan h)=48. && Native.Trace(ReadOnlySpan h)=12.)
    Native.HessianPlaneAtInto<double>(shape,ReadOnlySpan planes,hit.Position,h.AsSpan())
    check (h=[|2.;0.;0.;4.;0.;6.|])
    rejects (fun () -> Native.ExtremaPlaneInto<double>(shape,ReadOnlySpan(planes,0,3),1UL,0UL,dst.AsSpan()) |> ignore)
    let a=[|Line2(Point2(0.,0.),Point2(2.,1.))|]
    let b=[|Line2(Point2(1.,-1.),Point2(1.,1.))|]
    let p=Array.zeroCreate<Point2> 1
    let r=Native.IntersectLinesInto(ReadOnlySpan a,ReadOnlySpan b,0UL,p.AsSpan())
    check (r.Written=1 && p[0]=Point2(1.,0.5))
    Native.TransformInPlace(a.AsSpan(),ReadOnlySpan [|1.;0.;2.;0.;1.;1.|])
    check (a[0].A=Point2(2.,1.))
    let t=[|Triangle(Point3(0.,0.,0.),Point3(2.,0.,0.),Point3(0.,2.,0.))|]
    let u=[|Triangle(Point3(0.5,0.,-1.),Point3(0.5,0.,1.),Point3(0.5,3.,0.))|]
    let l=Array.zeroCreate<Line3> 1
    check (Native.IntersectSurfacesInto(ReadOnlySpan t,ReadOnlySpan u,0UL,l.AsSpan()).Written=1)
    check (l[0].B=Point3(0.5,1.5,0.))
    let points=Array.zeroCreate<Point3> 1
    l[0]<-Line3(u[0].A,u[0].B)
    check (Native.IntersectLineSurfaceInto(ReadOnlySpan l,ReadOnlySpan t,0UL,points.AsSpan()).Written=1)
    check (points[0]=Point3(0.5,0.,0.))
stationary()

let drawing () =
    let line = [|Line2(Point2(0.,0.), Point2(2.,2.))|]
    let pixels = Array.create 11 99us
    Native.DrawInto<uint16>(ReadOnlySpan line,Shape2(3UL,3UL),7us,pixels.AsSpan(1,9))
    check (pixels=[|99us;7us;7us;99us;7us;7us;7us;99us;7us;7us;99us|])
    let a,b,c = Point3(4.,2.,7.5),Point3(6.,2.,7.5),Point3(4.,4.,7.5)
    let mesh = [|Triangle(a,b,c)|]
    let slab = Array.zeroCreate<byte> 9
    let shape=Shape3(1UL,3UL,3UL)
    let origin=Point3(4.,2.,8.)
    Native.DrawInto<byte>(ReadOnlySpan mesh,shape,origin,1uy,slab.AsSpan())
    check (slab=[|1uy;1uy;1uy;1uy;1uy;1uy;1uy;1uy;0uy|])
    let before=Array.copy slab
    rejects (fun () -> Native.DrawInto<byte>(ReadOnlySpan [|a; Point3(nan,0.,0.)|],shape,origin,2uy,slab.AsSpan()))
    rejects (fun () -> Native.DrawInto<byte>(ReadOnlySpan mesh,shape,origin,1uy,slab.AsSpan(1)))
    check (slab=before)
    let allocated=GC.GetAllocatedBytesForCurrentThread()
    for _ in 1..100 do Native.DrawInto<byte>(ReadOnlySpan mesh,shape,origin,1uy,slab.AsSpan())
    check (GC.GetAllocatedBytesForCurrentThread()=allocated)
drawing()
let drawOrder () =
    let points=[|Point3(0.,0.,3.);Point3(0.,0.,0.5)|]
    let span=Native.ZOrder(ReadOnlySpan points)
    check (not span.IsSorted && span.FirstPlane=0L && span.EndPlane=4L)
    check (Native.SortByZInPlace(points.AsSpan()).IsSorted && points[0].Z=0.5)
    let dst=Array.zeroCreate<byte> 4
    let record=CriticalPoint(Point3(0.,0.,0.5), 1.,1.,1.,CriticalKind.Minimum)
    Native.DrawInto<byte>(ReadOnlySpan [|record|],Shape3(4UL,1UL,1UL),7uy,dst.AsSpan())
    check (dst=[|7uy;7uy;0uy;0uy|])
drawOrder()

let measures () =
    let line=Line2(Point2(0.,0.), Point2(3.,2.))
    check (line.Length(Point2(1.,2.))=5.)
    let a,b,c=Point3(0.,0.,0.),Point3(1.,0.,0.),Point3(0.,1.,0.)
    let spacing=Point3(2.,3.,5.)
    let triangle=Triangle(a,b,c)
    check (triangle.SurfaceArea(spacing)=3.)
    check (Native.SurfaceArea(ReadOnlySpan [|triangle;triangle|],spacing)=6.)
    let lines= [|Line3(a,Point3(1.,2.,2.))|]
    check (Native.Length(ReadOnlySpan lines,Point3(2.,1.5,3.))=7.)
    let shape=Shape3(1UL,1UL,4UL)
    let mask=[|1uy;0uy;2uy;255uy|]
    check (Native.Volume(ReadOnlySpan mask,shape,spacing)=90.)
    check (Native.Volume(ReadOnlySpan [|13UL|],shape,spacing)=90.)
    rejects (fun () -> Native.Volume(ReadOnlySpan [|31UL|],shape,spacing) |> ignore)
    rejects (fun () -> line.Length(Point2(0.,1.)) |> ignore)
measures()
