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
