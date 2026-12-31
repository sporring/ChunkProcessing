open System
open ChunkProcessing
let check cond = if not cond then failwith "Planar result mismatch"
let shape = Shape2(7UL,9UL)
let a = Array.init 63 (fun i -> single(i%9 + 2*(i/9)))
let buffer () = Array.zeroCreate<single> 63
let dx,dy,tmp = buffer(), buffer(), buffer()
Native.GradientInto(shape,a,dx,dy)
check (dx[31]=1.f && dy[31]=2.f)
Native.SobelMagnitudeInto(shape,a,tmp)
check (abs(tmp[31]-sqrt 20.f)<1e-5f)
Native.DerivativeInto(shape,a,Axis.Y,1u,tmp)
check (tmp[31]=2.f)
Native.HessianInto(shape,a,dx,dy,tmp)
check (dx[31]=0.f && dy[31]=0.f && tmp[31]=0.f)
Native.LaplacianInto(shape,a,tmp)
check (tmp[31]=0.f)
let n = Native.StructureTensorWorkspaceLength(shape,0UL,7UL,0.,0u,0.,0u)
Native.StructureTensorInto(shape,a,0.,0u,0.,0u,(Array.zeroCreate<single> n).AsSpan(),dx,dy,tmp)
check (dx[31]=1.f && dy[31]=2.f && tmp[31]=4.f)
let dst = buffer()
Native.HarrisResponse2Into(dx,dy,tmp,0.f,dst)
check (dst[31]=0.f)
Native.MagnitudeInto(dx,dy,dst)
check (dst[31]=sqrt 5.f)
let mask = [|0uy;7uy;0uy;0uy;7uy;7uy;7uy;7uy|]
let s = Shape2(2UL,4UL)
let bytes, labels, parents, sizes = Array.zeroCreate<byte> 8, Array.zeroCreate<uint32> 8, Array.zeroCreate<uint32> 5, Array.zeroCreate<uint64> 5
Native.EditInto(s,mask,1u,labels,parents,sizes,bytes,9uy)
check (bytes = [|9uy;7uy;0uy;0uy;7uy;7uy;7uy;7uy|])
check (Native.ConnectedComponentsInto(s,mask,parents,labels)=1)
let d = Array.zeroCreate<single> 8
Native.SignedDistanceInto(s,mask,4u,(Array.zeroCreate<double> 8).AsSpan(),(Array.zeroCreate<double> 12).AsSpan(),d)
check (d[5] = -sqrt 2.f)
let q = Array.init 63 (fun i -> (double(i%9)-2.25)**2. + 2.*(double(i/9)-2.5)**2.)
let points = Array.zeroCreate<CriticalPoint2> 64
let batch = Native.ExtremaInto<double>(shape,q,0UL,points)
check (batch.Written=1 && points[0].Position=Point2(2.25,2.5))
let f = Array.zeroCreate<single> 63
let scratch = buffer()
Native.MedianInto<single>(shape,a,1u,f,scratch)
check (f[31]=a[31])
let sigma,orders,offsets = [|0.;0.|],[|0uy;1uy|],[|0;0;0;1|]
Native.GaussianYxInto<single>(shape,a,sigma,f,scratch)
check (f=a)
Native.BoxInto<single>(shape,a,1u,1u,scratch,f)
check (abs(f[31]-a[31])<1e-4f)
Native.MaximumInto<single>(shape,a,f)
check (f[31]=a[31]+3.f)
let raw = Runtime.InteropServices.MemoryMarshal.AsBytes(a.AsSpan()).ToArray()
let rows = [|Plane(0UL,raw,0,108);Plane(3UL,raw,108,144)|]
let strip = Array.zeroCreate<single> 18
Native.GradientWindowInto(shape,rows,2UL,strip,dy.AsSpan(0,18))
check (strip[13]=1.f && dy[13]=2.f)
let pyo = Array.zeroCreate<single> 63
let scale = [|0.;0.6|]
Native.GaussianPartialInto<single>(shape,a,scale,orders,scratch,pyo)
let g i = exp (-0.5 * (float i / 0.6)**2.)
let expected = ([-2..2] |> List.sumBy (fun i -> float (i*i)*g i)) / (0.36*([-2..2] |> List.sumBy g))
check (abs(float pyo[31]-expected)<1e-5)
Native.DiskInto<single>(shape,a,NeighborhoodOp.Minimum,1u,scratch,f)
check (f[31]=a[31]-2.f)
Native.RectangleInto<single>(shape,a,NeighborhoodOp.Maximum,Shape2(3UL,3UL),1u,1u,scratch,f)
check (f[31]=a[31]+3.f)
Native.NeighborhoodInto<single>(shape,a,NeighborhoodOp.Maximum,offsets,scratch,f)
check (f[31]=a[31]+1.f)
let coords = [|1.;2.|]
let sampled = Array.zeroCreate<single> 2
Native.SampleInto<single>(shape,a,coords,coords,1,Span<double>.Empty,sampled)
check (sampled=[|3.f;6.f|])
Native.SampleInto<single>(shape,a,coords,coords,3,(Array.zeroCreate<double> 63).AsSpan(),sampled)
check (sampled=[|3.f;6.f|])
let lo,hi,present = Array.zeroCreate<nativeint> 2,Array.zeroCreate<nativeint> 2,Array.zeroCreate<byte> 1
Native.BoundingBoxesInto(s,labels,lo,hi,present)
check (hi=[|2n;4n|] && present[0]=1uy)
let edt = Array.zeroCreate<double> 8
Native.EdtInto(s,mask,(Array.zeroCreate<double> 12).AsSpan(),edt)
check (edt[5]=sqrt 2.)
let packed = Array.create 7 511UL
let words = Array.zeroCreate<uint64> 7
Native.PackedZonohedralInto(shape,BinaryFilter.Erode,1u,packed,words,(Array.zeroCreate<uint64> 7).AsSpan())
check (words[3]=510UL && words[0]=510UL && words[6]=0UL)
let before = GC.GetAllocatedBytesForCurrentThread()
for _ in 1..100 do
    Native.GradientInto(shape,a,dx,dy)
    Native.EditInto(s,mask,1u,labels,parents,sizes,bytes,9uy)
check (before=GC.GetAllocatedBytesForCurrentThread())
let reject call =
    try
        call()
        failwith "Invalid planar operation succeeded"
    with :? ArgumentException -> ()
let weights = [|1.f;0.f;0.f|]
let guard = Array.create 65 -9.f
let original = Array.copy a
Native.ConvolveInto<single,single>(shape,a,Shape2(1UL,3UL),weights,guard.AsSpan(1,63))
check (guard[32]=a[32] && guard[0]= -9.f && guard[64]= -9.f)
Native.CorrelateInto<single,single>(shape,a,Shape2(1UL,3UL),weights,guard.AsSpan(1,63))
check (guard[32]=a[30])
let unchanged = Array.copy guard
reject (fun () -> Native.GradientInto(shape,a,guard.AsSpan(1,63),guard.AsSpan(2,63)))
reject (fun () -> Native.GradientInto(shape,a,guard.AsSpan(1,63),a))
reject (fun () -> Native.GradientInto(shape,a,guard.AsSpan(1,62),dy))
reject (fun () -> Native.DiskInto<single>(shape,a,NeighborhoodOp.Opening,1u,Span<single>.Empty,guard.AsSpan(1,63)))
check (guard=unchanged && a=original)
check (Native.DiskWorkspaceLength<single>(shape,NeighborhoodOp.Opening,1u)=63)
check (Native.NeighborhoodWorkspaceLength<single>(shape,NeighborhoodOp.Median,offsets)=2)
let diagonal = [|1uy;0uy;0uy;1uy|]
let four = Array.zeroCreate<uint32> 4
let union = Array.zeroCreate<uint32> 3
check (Native.LabelInto(Shape2(2UL,2UL),diagonal,1,union,four)=2)
check (Native.LabelInto(Shape2(2UL,2UL),diagonal,2,union,four)=1)
printfn "Planar checks passed."
