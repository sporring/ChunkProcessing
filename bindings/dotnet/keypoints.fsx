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
    rejects (fun () -> call Axis.X (enum<PlaneBoundary> 2) dst 1)
    rejects (fun () -> call Axis.X PlaneBoundary.Zero src 0)
    check (Array.forall ((=) 77.f) dst)
    call Axis.X PlaneBoundary.Replicate dst 1
    check (dst = [|77.f;12.f;16.f;45.f;51.f;77.f|])
    let bytes = Array.zeroCreate<byte> 20
    Buffer.BlockCopy(src,0,bytes,0,16)
    let planes = [|Plane(0UL,bytes,16)|]
    let dx,dy,dz = Array.zeroCreate<single> 4, Array.zeroCreate<single> 4, Array.zeroCreate<single> 4
    Native.GradientPlaneInto(Shape3(1UL,2UL,2UL),0UL,planes,PlaneBoundary.Replicate,dx.AsSpan(),dy.AsSpan(),dz.AsSpan())
    check (dx=[|-1.f;-1.f;-1.5f;-1.5f|] && dy=[|-2.5f;-3.f;-2.5f;-3.f|] && dz=Array.zeroCreate 4)
    check (src=[|1.f;3.f;6.f;9.f|])
response()
peaks()
edges()
printfn "Tensor planning, responses, boundaries and strict maxima passed"
