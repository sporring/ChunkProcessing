open System
open System.Threading.Tasks
open ChunkProcessing

let check ok = if not ok then failwith "Axis probe mismatch"
let rejects f =
    try f(); failwith "Expected rejection"
    with :? ArgumentException -> ()
let plane (z:int) (xs:float32[]) =
    let bytes = Array.create (4*xs.Length+5) 77uy
    Buffer.BlockCopy(xs,0,bytes,0,4*xs.Length)
    Plane(uint64 z,bytes,4*xs.Length)
let range = Native.AxisInputRange
let execute () =
    let planes = Array.init 63 (fun i -> plane i [|float32 i;2.f|])
    let output = [|77.f;77.f;77.f;77.f|]
    let taps = Array.create 63 1.f
    let run (p:Plane[]) z axis (weights:float32[]) =
        let struct(first,count) = range(63UL,z,axis,weights.Length)
        Native.ConvolveAxisPlaneInto(63UL,1UL,2UL,z,ReadOnlySpan(p,int first,count),axis,ReadOnlySpan weights,output.AsSpan(1,2))
    check (range(63UL,62UL,Axis.Z,63)=struct(31UL,32))
    check (range(UInt64.MaxValue,UInt64.MaxValue-1UL,Axis.Z,63)=struct(UInt64.MaxValue-32UL,32))
    let bad = Array.copy planes
    bad[17] <- Plane(17UL,planes[17].Storage,1000)
    rejects(fun () -> run bad 31UL Axis.Z taps)
    bad[17] <- planes[16]
    rejects(fun () -> run bad 31UL Axis.Z taps)
    check (range(1UL,0UL,Axis.X,65)=struct(0UL,1))
    rejects(fun () -> range(1UL,0UL,Axis.X,66) |> ignore)
    rejects(fun () -> range(1UL,0UL,Axis.X,-1) |> ignore)
    rejects(fun () -> run planes 0UL Axis.Y [|1.f;2.f|])
    rejects(fun () -> run planes 0UL Axis.Y [|Single.NaN|])
    rejects(fun () -> run planes 0UL (enum<Axis> 8) taps)
    rejects(fun () -> Native.ConvolveAxisPlaneInto(63UL,1UL,2UL,31UL,ReadOnlySpan(planes,0,62),Axis.Z,ReadOnlySpan taps,output.AsSpan(1,2)))
    check (output=Array.create 4 77.f)
    run planes 31UL Axis.Z taps
    check (output=[|77.f;1953.f;126.f;77.f|])
    run planes 1UL Axis.X [|1.f;2.f;3.f|]
    check (output=[|77.f;8.f;5.f;77.f|])
    run planes 0UL Axis.Y [|1.f;2.f;3.f|]
    check (output=[|77.f;0.f;4.f;77.f|])
    let data = [|1uy;0uy;3uy;0uy;9uy|]
    let table = [|Plane(0UL,data,4)|]
    let target = [|77us;77us;77us|]
    Native.ConvolveAxisPlaneInto(1UL,1UL,2UL,0UL,ReadOnlySpan table,Axis.X,ReadOnlySpan [|0.5f|],target.AsSpan(0,2))
    check (target=[|0us;2us;77us|] && data[4]=9uy)
    [WeakReference planes[0].Storage;WeakReference planes[16].Storage;WeakReference data]
let owners = execute()
GC.Collect()
GC.WaitForPendingFinalizers()
GC.Collect()
check (owners |> List.forall (fun w -> not w.IsAlive))
Parallel.For(0,8, fun _ -> execute() |> ignore) |> ignore
printfn "Axis spans, range, failures and cleanup passed"

// Reproduce StackProcessing AxisProbe's 31 × 17 × 11 data without loading
// the client. Check all sixth differences against an independent scalar FMA.
let sixthDifferences () =
    let w,h,d = 31,17,11
    let rng = Random(42)
    let src = Array.init d (fun _ -> Array.init (w*h) (fun _ -> float32 (2. * rng.NextDouble() - 1.)))
    let planes = Array.mapi plane src
    let taps = [|1.f; -6.f; 15.f; -20.f; 15.f; -6.f; 1.f|]
    let fixedOut, axisOut = Array.zeroCreate<float32> (w*h), Array.zeroCreate<float32> (w*h)
    for axis, kx, ky, kz in [Axis.X,7UL,1UL,1UL; Axis.Y,1UL,7UL,1UL; Axis.Z,1UL,1UL,7UL] do
        for z = 0 to d-1 do
            let struct(first,count) = range(uint64 d,uint64 z,axis,taps.Length)
            let window = ReadOnlySpan(planes,int first,count)
            Native.ConvolvePlaneInto(uint64 d,uint64 h,uint64 w,uint64 z,window,kz,ky,kx,ReadOnlySpan taps,fixedOut.AsSpan())
            Native.ConvolveAxisPlaneInto(uint64 d,uint64 h,uint64 w,uint64 z,window,axis,ReadOnlySpan taps,axisOut.AsSpan())
            for i = 0 to w*h-1 do
                let mutable acc = 0.f
                for j = 0 to taps.Length-1 do
                    let x = i%w + (if axis = Axis.X then j-3 else 0)
                    let y = i/w + (if axis = Axis.Y then j-3 else 0)
                    let layer = z + (if axis = Axis.Z then j-3 else 0)
                    if x>=0 && x<w && y>=0 && y<h && layer>=0 && layer<d then
                        acc <- MathF.FusedMultiplyAdd(src[layer][y*w+x],taps[j],acc)
                let bits = BitConverter.SingleToInt32Bits
                if bits fixedOut[i] <> bits acc || bits axisOut[i] <> bits acc then
                    failwithf "Sixth derivative mismatch on %A at z=%d i=%d" axis z i
sixthDifferences()
printfn "Fixed and axis sixth derivatives matched scalar FMA on X, Y and Z"
