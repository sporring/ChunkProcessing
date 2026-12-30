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
Native.StructureTensorInto(shape,a,0.,0u,0.,0u,Array.zeroCreate n,dx,dy,tmp)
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
Native.SignedDistanceInto(s,mask,4u,Array.zeroCreate 8,Array.zeroCreate 12,d)
check (d[5] = -sqrt 2.f)
let q = Array.init 63 (fun i -> (double(i%9)-2.25)**2. + 2.*(double(i/9)-2.5)**2.)
let points = Array.zeroCreate<CriticalPoint2> 64
let batch = Native.ExtremaInto<double>(shape,q,0UL,points)
check (batch.Written=1 && points[0].Position=Point2(2.25,2.5))
