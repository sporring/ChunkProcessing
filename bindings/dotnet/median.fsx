open System
open System.Threading.Tasks
open ChunkProcessing

let check ok = if not ok then failwith "Median probe mismatch"
let rejects f =
    try f(); failwith "Expected rejection"
    with :? ArgumentException -> ()
let requirements = Native.MedianRequirements
let exercise () =
    check (requirements(5UL,0UL,1u) = struct(0UL,2,27))
    check (requirements(5UL,3UL,0u) = struct(3UL,1,1))
    check (requirements(100UL,50UL,31u) = struct(19UL,63,250047))
    check (requirements(UInt64.MaxValue,UInt64.MaxValue-1UL,1u) = struct(UInt64.MaxValue-2UL,2,27))
    check (requirements(1UL,0UL,32u) = struct(0UL,1,274625))
    rejects(fun () -> requirements(1UL,0UL,UInt32.MaxValue) |> ignore)
    rejects(fun () -> requirements(1UL,1UL,0u) |> ignore)
    let shape = Shape3(3UL,3UL,3UL)
    let planes = Array.init 3 (fun z ->
        let bytes = Array.create 30 201uy
        for i in 0..8 do bytes[i] <- byte (1+z*9+i)
        Plane(uint64 z,bytes,9))
    let copy = planes |> Array.map (fun p -> Array.copy p.Storage)
    let dst = Array.create 11 77uy
    let scratch = Array.create 29 99uy
    let run (p:Plane[]) (d:byte[]) (s:byte[]) =
        Native.MedianPlaneInto(shape,1UL,ReadOnlySpan p,1u,d.AsSpan(1,9),s.AsSpan())
    let bad = Array.copy planes
    bad[2] <- Plane(2UL,planes[2].Storage,31)
    rejects(fun () -> run bad dst scratch)
    bad[2] <- planes[1]
    rejects(fun () -> run bad dst scratch)
    rejects(fun () -> run planes[..1] dst scratch)
    rejects(fun () -> run planes dst (Array.zeroCreate 26))
    rejects(fun () -> run planes scratch scratch)
    rejects(fun () -> run planes planes[1].Storage scratch)
    rejects(fun () -> run planes dst planes[2].Storage)
    rejects(fun () -> Native.MedianPlaneInto(shape,1UL,ReadOnlySpan planes,1u,dst.AsSpan(),scratch.AsSpan()))
    check (dst=Array.create 11 77uy && scratch=Array.create 29 99uy)
    run planes dst scratch
    check (dst[0]=77uy && dst[1]=0uy && dst[5]=14uy && dst[10]=77uy)
    check (scratch[27..]=[|99uy;99uy|])
    check (Array.forall2 (fun (p:Plane) bytes -> p.Storage=bytes) planes copy)
    let singleton = Shape3(1UL,1UL,1UL)
    check (Native.MedianRequirementsFor(singleton,0UL,2u) = struct(0UL,1,1))
    check (Native.MedianRequirementsFor(Shape3(1UL,3UL,3UL),0UL,2u) = struct(0UL,1,25))
    let a = [|Plane(0UL,BitConverter.GetBytes(65535us),2)|]
    let word = [|3us|]
    Native.MedianPlaneInto(singleton,0UL,ReadOnlySpan a,0u,word.AsSpan(),Array.zeroCreate<uint16>(1).AsSpan())
    check (word[0]=65535us)
    Native.MedianPlaneInto(singleton,0UL,ReadOnlySpan a,2u,word.AsSpan(),Array.zeroCreate<uint16>(125).AsSpan())
    check (word[0]=65535us)
    let line = [|Plane(0UL,[|7uy;1uy;6uy;9uy;2uy|],5)|]
    let lineOut = Array.zeroCreate<byte> 5
    Native.MedianPlaneInto(Shape3(1UL,1UL,5UL),0UL,ReadOnlySpan line,1u,lineOut.AsSpan(),Array.zeroCreate<byte>(3).AsSpan())
    check (lineOut=[|1uy;6uy;6uy;6uy;2uy|])
    let b = [|Plane(0UL,BitConverter.GetBytes(Int32.MinValue),4)|]
    let signed = [|3|]
    Native.MedianPlaneInto(singleton,0UL,ReadOnlySpan b,0u,signed.AsSpan(),Array.zeroCreate<int>(1).AsSpan())
    check (signed[0]=Int32.MinValue)
    let values = Array.init 27 (fun i -> if i=2 then BitConverter.UInt32BitsToSingle(0x7fc00007u) elif i<14 then 1.f else 2.f)
    let floats = Array.init 3 (fun z ->
        let bytes = Array.zeroCreate<byte> 36
        Buffer.BlockCopy(values,z*36,bytes,0,36)
        Plane(uint64 z,bytes,36))
    let f = Array.zeroCreate<float32> 9
    Native.MedianPlaneInto(shape,1UL,ReadOnlySpan floats,1u,f.AsSpan(),Array.zeroCreate<float32>(27).AsSpan())
    check (f[4]=2.f)
    [WeakReference planes[0].Storage;WeakReference planes[1].Storage;WeakReference scratch;WeakReference dst]
let owners = exercise()
// A read-only plane can appear at more than one global Z.
let repeated = [|1uy|]
let repeatedStorage = Array.init 63 (fun z -> Plane(uint64 z,repeated,1))
let largeScratch = Array.create 250048 77uy
let largeResult = [|99uy|]
Native.MedianPlaneInto(Shape3(63UL,1UL,1UL),31UL,ReadOnlySpan repeatedStorage,31u,largeResult.AsSpan(),largeScratch.AsSpan())
check (largeResult[0]=1uy && largeScratch[63]=77uy && largeScratch[250047]=77uy)
GC.Collect()
GC.WaitForPendingFinalizers()
GC.Collect()
check (owners |> List.forall (fun w -> not w.IsAlive))
Parallel.For(0,8, fun _ -> exercise() |> ignore) |> ignore

let allocationCheck () =
    let plane = [|Plane(0UL,[|7uy|],1)|]
    let out = [|9uy|]
    let scratch = Array.zeroCreate<byte> 27
    let call () =
        let struct(_,_,n) = requirements(1UL,0UL,1u)
        Native.MedianPlaneInto(Shape3(1UL,1UL,1UL),0UL,ReadOnlySpan plane,1u,out.AsSpan(),scratch.AsSpan(0,n))
    call()
    let before = GC.GetAllocatedBytesForCurrentThread()
    for _ in 1..1000 do call()
    check (GC.GetAllocatedBytesForCurrentThread()=before && out[0]=7uy)
allocationCheck()

let integerWorkspace () =
    let shape = Shape3(7UL,7UL,67UL)
    let size = 7*67
    check (Native.MedianPreferredScratchLength<byte>(shape,2u)=16384)
    check (Native.MedianPreferredScratchLength<uint16>(shape,3u)=65536)
    check (Native.MedianPreferredScratchLength<uint16>(Shape3(1UL,7UL,67UL),2u)=25)
    check (Native.MedianPreferredScratchLength<float32>(shape,2u)=125)
    rejects(fun () -> Native.MedianPreferredScratchLength<byte>(Shape3(7UL,0UL,1UL),2u) |> ignore)
    for r in [1u;2u;3u] do
        let struct(first,count,n) = Native.MedianRequirementsFor(shape,3UL,r)
        let bytes = Array.init (7*size) (fun i -> byte (i*191 + i/7))
        let bytePlanes = Array.init count (fun i ->
            let z = int first + i
            Plane(uint64 z,bytes.AsSpan(z*size,size).ToArray(),size))
        let scratch = Array.create (Native.MedianPreferredScratchLength<byte>(shape,r)) 127uy
        let actual = Array.zeroCreate<byte> size
        let expected = Array.zeroCreate<byte> (7*size)
        Native.MedianInto(shape,ReadOnlySpan bytes,r,expected.AsSpan(),scratch.AsSpan(0,n))
        Native.MedianPlaneInto(shape,3UL,ReadOnlySpan bytePlanes,r,actual.AsSpan(),scratch.AsSpan())
        check (actual.AsSpan().SequenceEqual(expected.AsSpan(3*size,size)))
        let planes = Array.init count (fun i ->
            let storage = Array.create (size*2+9) 255uy
            Plane(first+uint64 i,storage,size*2))
        let preferred = Native.MedianPreferredScratchLength<uint16>(shape,r)
        let buffer = Array.create (preferred+2) 23us
        let dst = Array.create (size+2) 17us
        let call () =
            Native.MedianPlaneInto(shape,3UL,ReadOnlySpan planes,r,dst.AsSpan(1,size),buffer.AsSpan(1))
        call()
        check (dst[1+3*67+33]=65535us && dst[0]=17us && dst[size+1]=17us)
        check (buffer[0]=23us && buffer[preferred+1]=23us)
        if r>1u then check (buffer[preferred]<>23us && preferred>n)
        let before = GC.GetAllocatedBytesForCurrentThread()
        for _ in 1..16 do call()
        check (GC.GetAllocatedBytesForCurrentThread()=before)
integerWorkspace()
let floatWorkspace () =
    let shape = Shape3(7UL,7UL,67UL)
    let size = 7*67
    for r in [1u;2u;3u] do
        let struct(first,count,n) = Native.MedianRequirementsFor(shape,3UL,r)
        let planes = Array.init count (fun i ->
            let z = first + uint64 i
            let values = Array.init size (fun j -> float32 (int z*1000 + j - 3000))
            let bytes = Array.create (4*size+8) 201uy
            Buffer.BlockCopy(values,0,bytes,0,4*size)
            Plane(z,bytes,4*size))
        let dst = Array.create (size+2) -17.f
        let scratch = Array.create (n+2) -23.f
        let call () =
            Native.MedianPlaneInto(shape,3UL,ReadOnlySpan planes,r,dst.AsSpan(1,size),scratch.AsSpan(1))
        call()
        let before = GC.GetAllocatedBytesForCurrentThread()
        for _ in 1..16 do call()
        check (GC.GetAllocatedBytesForCurrentThread()=before)
        // The middle Z plane of this strictly increasing ramp contains
        // the median at the center of every complete neighborhood.
        for x in int r..66-int r do
            check (dst[1+3*67+x]=float32 (3*67+x))
        check (dst[0]= -17.f && dst[size+1]= -17.f)
        check (scratch[0]= -23.f && scratch[n+1]= -23.f)
floatWorkspace()
printfn "Median planes, total order, cleanup and allocations passed"
