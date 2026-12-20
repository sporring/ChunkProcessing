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
    rejects(fun () -> range(1UL,0UL,Axis.X,65) |> ignore)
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
