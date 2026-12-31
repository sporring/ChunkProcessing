// Requires only the matching managed and native builds.
open System
open System.Threading.Tasks
open ChunkProcessing

let check condition = if not condition then failwith "Byte or vector result mismatch"
let rejects action =
    try
        action()
        failwith "Expected invalid arguments"
    with :? ArgumentException -> ()

let bytes n =
    let x = Array.init n (fun i -> byte (i >>> 8))
    let y = Array.init n byte
    let output = Array.create (n+2) 77uy
    let apply op =
        Native.LogicInto(op, ReadOnlySpan x, ReadOnlySpan y, output.AsSpan(1,n))
    rejects (fun () -> apply (enum<Logic> 256))
    rejects (fun () -> Native.LogicInto(Logic.Or,ReadOnlySpan x,ReadOnlySpan y,output.AsSpan(1,n-1)))
    rejects (fun () -> Native.NotInto(ReadOnlySpan(output,0,n),output.AsSpan(0,n)))
    check (output |> Array.forall ((=) 77uy))
    for op in [Logic.And; Logic.Or; Logic.Xor; Logic.Difference] do
        apply op
        for i in 0..n-1 do
            let a,b = x[i],y[i]
            let expected =
                match op with
                | Logic.And -> a &&& b
                | Logic.Or -> a ||| b
                | Logic.Xor -> a ^^^ b
                | _ -> if a<>0uy && b=0uy then 1uy else 0uy
            check (expected=output[i+1])
    Native.NotInto(ReadOnlySpan y,output.AsSpan(1,n))
    for i in 0..n-1 do
        check (output[i+1]=(if y[i]=0uy then 1uy else 0uy))
        check (x[i]=byte (i >>> 8) && y[i]=byte i)
    check (output[0]=77uy && output[n+1]=77uy)
    [WeakReference x; WeakReference y; WeakReference output]

let vectors n =
    let x = Array.init n (fun i -> if i=0 then 3.f else float32 (i%17-8))
    let y = Array.init n (fun i -> if i=0 then 4.f else float32 (i%13-6))
    let z = Array.init n (fun i -> float32 (i%11))
    let rows = [|1.f;2.f;3.f;4.f;5.f;6.f;7.f;8.f;9.f|]
    let output = Array.create (3*n+2) 77.f
    let project offset nr =
        Native.Project3Into(ReadOnlySpan x,ReadOnlySpan y,ReadOnlySpan z,ReadOnlySpan(rows,0,nr),
                            output.AsSpan(1,n),output.AsSpan(n+1,n),output.AsSpan(offset,n))
    rejects (fun () -> project (2*n) 9)
    rejects (fun () -> project (2*n+1) 8)
    rejects (fun () -> Native.SquaredMagnitudeInto(ReadOnlySpan x,ReadOnlySpan y,ReadOnlySpan z,x.AsSpan()))
    check (output |> Array.forall ((=) 77.f))
    Native.SquaredMagnitudeInto(ReadOnlySpan x,ReadOnlySpan y,ReadOnlySpan z,output.AsSpan(1,n))
    check (output[1]=25.f)
    for i in 0..n-1 do check (output[1+i]=x[i]*x[i]+y[i]*y[i]+z[i]*z[i])
    Native.SquaredMagnitudeInto(ReadOnlySpan x,ReadOnlySpan x,ReadOnlySpan x,output.AsSpan(1,n))
    for i in 0..n-1 do check (output[1+i]=3.f*x[i]*x[i])
    project (2*n+1) 9
    for i in 0..n-1 do
        for j in 0..2 do
            check (output[1+j*n+i]=rows[3*j]*x[i]+rows[3*j+1]*y[i]+rows[3*j+2]*z[i])
    check (output[0]=77.f && output[3*n+1]=77.f)
    [WeakReference x; WeakReference y; WeakReference z; WeakReference rows; WeakReference output]

let checkCalls () =
    let a,b = Array.zeroCreate<byte> 33,Array.zeroCreate<byte> 33
    let x = Array.create 33 1.f
    let y = Array.create 99 0.f
    let call () =
        Native.LogicInto(Logic.And,ReadOnlySpan a,ReadOnlySpan a,b.AsSpan())
        Native.NotInto(ReadOnlySpan a,b.AsSpan())
        Native.SquaredMagnitudeInto(ReadOnlySpan x,ReadOnlySpan x,ReadOnlySpan x,y.AsSpan(0,33))
        Native.Project3Into(ReadOnlySpan x,ReadOnlySpan x,ReadOnlySpan x,ReadOnlySpan(x,0,9),
                            y.AsSpan(0,33),y.AsSpan(33,33),y.AsSpan(66,33))
    call()
    let before = GC.GetAllocatedBytesForCurrentThread()
    for _ in 1..1000 do call()
    let allocated = GC.GetAllocatedBytesForCurrentThread()-before
    check (allocated=0L && y |> Array.forall ((=) 3.f))

let owners = bytes 65536 @ vectors 1 @ vectors 131
GC.Collect()
GC.WaitForPendingFinalizers()
GC.Collect()
check (owners |> List.forall (fun owner -> not owner.IsAlive))
Parallel.For(0,16,fun i -> bytes (i+1) |> ignore; vectors (i+1) |> ignore) |> ignore
checkCalls()
printfn "Byte logic, squared magnitude and projection passed"

let crossFields () =
    let x,y,z = Array.create 37 2.,Array.create 37 3.,Array.create 37 5.
    let u,v,w = Array.create 37 7.,Array.create 37 11.,Array.create 37 13.
    let a,b,c = Array.create 39 99.,Array.create 39 99.,Array.create 39 99.
    let run () =
        Native.Cross3Into(ReadOnlySpan x,ReadOnlySpan y,ReadOnlySpan z,
            ReadOnlySpan u,ReadOnlySpan v,ReadOnlySpan w,a.AsSpan(1,37),b.AsSpan(1,37),c.AsSpan(1,37))
    run()
    let before=GC.GetAllocatedBytesForCurrentThread()
    for _ in 1..100 do run()
    check (GC.GetAllocatedBytesForCurrentThread()=before)
    for (arr,value) in [a,-16.;b,9.;c,1.] do
        check (arr[0]=99. && arr[38]=99. && Array.forall ((=) value) arr[1..37])
    let invalid (d:double[]) (n:int) =
        Native.Cross3Into(ReadOnlySpan x,ReadOnlySpan y,ReadOnlySpan z,
            ReadOnlySpan u,ReadOnlySpan v,ReadOnlySpan w,a.AsSpan(1,37),b.AsSpan(1,37),d.AsSpan(0,n))
    rejects(fun () -> invalid a 37)
    rejects(fun () -> invalid v 37)
    rejects(fun () -> invalid c 36)
    check (v=Array.create 37 11. && c[0]=99.)
    let e = ReadOnlySpan<single>.Empty
    Native.Cross3Into(e,e,e,e,e,e,Span<single>.Empty,Span<single>.Empty,Span<single>.Empty)
    let p = ReadOnlySpan [|1.f|]
    let q = ReadOnlySpan [|0.f|]
    let r,s,t = Array.zeroCreate<single> 1,Array.zeroCreate<single> 1,Array.zeroCreate<single> 1
    Native.Cross3Into(p,q,q,q,p,q,r.AsSpan(),s.AsSpan(),t.AsSpan())
    check (r[0]=0.f && s[0]=0.f && t[0]=1.f)
crossFields()
printfn "Two-field XYZ checks passed"
