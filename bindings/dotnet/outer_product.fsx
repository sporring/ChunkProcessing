// Requires only the matching managed and native builds.
open System
open System.IO
open System.Text.Json
open System.Threading.Tasks
open ChunkProcessing

let check ok = if not ok then failwith "Outer product mismatch"
let rejects action =
    try
        action()
        failwith "Expected ArgumentException"
    with :? ArgumentException -> ()

let bits = BitConverter.SingleToInt32Bits
let same a b = (Single.IsNaN a && Single.IsNaN b) || bits a = bits b

let apply (src: single[][]) (dst: single[][]) offset n =
    Native.OuterProduct3Into(
        ReadOnlySpan(src[0],offset,n), ReadOnlySpan(src[1],offset,n), ReadOnlySpan(src[2],offset,n),
        dst[0].AsSpan(offset,n), dst[1].AsSpan(offset,n), dst[2].AsSpan(offset,n),
        dst[3].AsSpan(offset,n), dst[4].AsSpan(offset,n), dst[5].AsSpan(offset,n))

let fixture () =
    use f = JsonDocument.Parse(File.ReadAllText(Path.Combine(__SOURCE_DIRECTORY__,"../../tests/fixtures/outer-product3.json")))
    let values (name:string) = f.RootElement.GetProperty(name).Deserialize<single[]>()
    let inputs = values "gradient" |> Array.map Array.singleton
    let outputs = Array.init 6 (fun _ -> [| 0.f |])
    apply inputs outputs 0 1
    check (Array.map Array.head outputs = values "symmetric")

let verify n =
    let samples = [|0.f; -0.f; Single.PositiveInfinity; Single.NegativeInfinity
                    Single.NaN; Single.MaxValue; 2.25f; -3.1f; 0.125f|]
    let src = Array.init 3 (fun k ->
        Array.init (n+8) (fun i -> samples[(i+3*k)%samples.Length]))
    let snapshot = src |> Array.map (Array.map bits)
    let allocate () = Array.init 6 (fun _ -> Array.create (n+8) 77.f)
    let whole, split = allocate(), allocate()
    apply src whole 2 n
    for start in 0..13..n-1 do
        apply src split (2+start) (min 13 (n-start))
    for k,(a,b) in Array.indexed [|(0,0);(0,1);(0,2);(1,1);(1,2);(2,2)|] do
        for i in 0..n+7 do
            let expected = if i < 2 || i >= 2+n then 77.f else src[a][i]*src[b][i]
            check (same expected (whole[k][i]) && same expected (split[k][i]))
    check (snapshot = (src |> Array.map (Array.map bits)))
    Array.append src whole |> Array.map (fun owner -> WeakReference(owner))

let invalid () =
    let src, dst = Array.create 12 3.f, Array.create 60 17.f
    let call len (last:single[]) offset count =
        Native.OuterProduct3Into(ReadOnlySpan(src,0,9),ReadOnlySpan(src,1,9),ReadOnlySpan(src,0,len),
            dst.AsSpan(0,9),dst.AsSpan(9,9),dst.AsSpan(18,9),dst.AsSpan(27,9),
            dst.AsSpan(36,9),last.AsSpan(offset,count))
    rejects (fun () -> call 8 dst 45 9)
    rejects (fun () -> call 9 dst 45 8)
    rejects (fun () -> call 9 dst 44 9)
    rejects (fun () -> call 9 src 3 9)
    rejects (fun () -> apply (Array.create 3 src) (Array.create 6 dst) 0 0)
    check (Array.forall ((=) 17.f) dst && Array.forall ((=) 3.f) src)
    call 9 dst 45 9
    check (Array.forall ((=) 9.f) dst[..53] && Array.forall ((=) 17.f) dst[54..])

let allocations () =
    let src = Array.create 3 (Array.create 131 -3.f)
    let dst = Array.init 6 (fun _ -> Array.zeroCreate<single> 131)
    for _ in 1..100 do apply src dst 0 131
    let before = GC.GetAllocatedBytesForCurrentThread()
    for _ in 1..1000 do apply src dst 0 131
    let allocated = GC.GetAllocatedBytesForCurrentThread() - before
    check (allocated = 0L && Array.forall (Array.forall ((=) 9.f)) dst)

fixture()
invalid()
let owners = verify 131
GC.Collect()
GC.WaitForPendingFinalizers()
GC.Collect()
check (owners |> Array.forall (fun owner -> not owner.IsAlive))
Parallel.For(1,34, fun n -> verify n |> ignore) |> ignore
allocations()
printfn "OuterProduct3Into passed, zero warmed managed allocations"
