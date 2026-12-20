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
