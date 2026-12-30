open System
open ChunkProcessing

let check ok = if not ok then failwith "Gaussian plan mismatch"
let plan sigma width = Native.PlanGaussianAxis(sigma, width)
let identity () =
    let pass = plan -0.0 (Nullable 7u)
    check (pass.IsIdentity && pass.Radius = 0 && pass.Taps.IsEmpty)
identity()
let before = GC.GetAllocatedBytesForCurrentThread()
for _ in 1..1000 do identity()
let allocated = GC.GetAllocatedBytesForCurrentThread() - before
check (allocated = 0L)
check ((plan 0.0 (Nullable())).IsIdentity)
let single = plan 1.0 (Nullable 1u)
check (not single.IsIdentity && single.Radius = 0 && single.Taps.ToArray() = [|1.f|])
for sigma,width in [0.,Nullable 0u; -0.,Nullable 2u; 0.,Nullable UInt32.MaxValue;
                    -1.,Nullable(); nan,Nullable(); infinity,Nullable()] do
    try plan sigma width |> ignore; failwith "Expected rejection"
    with :? ArgumentException -> ()
let pass = plan 1. (Nullable())
check (not pass.IsIdentity && pass.Radius = 1 && pass.Taps.ToArray() = [|0.27406862f;0.45186275f;0.27406862f|])
let data = [|0uy;0uy;100uy;0uy;0uy;0uy;99uy|]
let planes = [|Plane(2UL,data,6)|]
let dst = Array.create 5 99us
Native.ConvolveAxisPlaneInto(5UL,3UL,1UL,2UL,ReadOnlySpan planes,Axis.Y,pass.Taps,dst.AsSpan(1,3))
check (dst = [|99us;27us;45us;27us;99us|] && data[6] = 99uy)
printfn "Gaussian identity, validation, active Y and allocation checks passed"

let edgeRules () =
    let shape = Shape3(1UL,1UL,3UL)
    let src = [|1.f;3.f;6.f|]
    let taps = [|1.f;2.f;4.f|]
    let dst = Array.zeroCreate<float32> 3
    Native.ConvolveInto<float32,float32>(shape,src,shape,taps,dst,Boundary.Constant,10.)
    check (dst = [|45.f;16.f;34.f|])
    Native.CorrelateInto(shape,ReadOnlySpan<float32>(src),shape,ReadOnlySpan<float32>(taps),Span<float32>(dst),Boundary.Constant,10.)
    check (dst = [|24.f;31.f;55.f|])
    Native.ConvolveAxisInto<float32,float32>(shape,src,Axis.X,taps,dst,Boundary.Periodic,0.)
    check (dst = [|29.f;16.f;25.f|])
    let buf = Array.zeroCreate<byte> 12
    Buffer.BlockCopy(src,0,buf,0,12)
    let slabs = [|Plane(0UL,buf,12)|]
    Native.ConvolveWindowInto<float32,float32>(shape,slabs,0UL,shape,taps,dst,Span<byte>.Empty,Boundary.Constant,10.)
    check (dst = [|45.f;16.f;34.f|])
    Native.CorrelateWindowInto<float32,float32>(shape,slabs,0UL,shape,taps,dst,Span<byte>.Empty,Boundary.Constant,10.)
    check (dst = [|24.f;31.f;55.f|])
    let votes = Array.zeroCreate<float32> 3
    Native.MedianInto(shape,ReadOnlySpan<float32>(src),1u,Span<float32>(dst),Span<float32>(votes),Boundary.Constant,10.f)
    check (dst = [|3.f;3.f;6.f|])
    let one = Shape3(1UL,1UL,1UL)
    let image = [|1.f|]
    let sigma = [|1.;1.;1.|]
    let result = [|0.f|]
    let work = Array.zeroCreate<float32> 2
    Native.GaussianZyxInto(one,ReadOnlySpan<float32>(image),ReadOnlySpan<double>(sigma),Span<float32>(result),Span<float32>(work))
    check (abs(result[0] - 0.39894347f ** 3.f) < 1e-6f)
edgeRules()
