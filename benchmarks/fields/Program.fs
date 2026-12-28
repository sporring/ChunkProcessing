// SPDX-License-Identifier: MPL-2.0
// One worker, active spans only. StackProcessing 52315878 Chunk.fs vectorCross3D
// loop adapted to take already borrowed components. No chunk construction.
open System
open System.Buffers
open System.Diagnostics
open System.Runtime.InteropServices
open System.Globalization
open ChunkProcessing

let bench launch side op (runs:(string*(unit -> unit)*int*int)[]) poison verify =
    let n=side*side
    let calls=max 1 (2097152/n)
    for round in 0..10 do
        for pos in 0..runs.Length-1 do
            let name,call,temp,traffic = runs[(round+pos+launch)%runs.Length]
            let reps=if round<2 then 1 else calls
            poison()
            let before = GC.GetAllocatedBytesForCurrentThread()
            let start=Stopwatch.GetTimestamp()
            for _ in 1..reps do call()
            let ticks=Stopwatch.GetTimestamp()-start
            let bytes=GC.GetAllocatedBytesForCurrentThread()-before
            verify()
            printfn "%d,%d,%s,%s,%d,%d,%d,%d,%d,%d,%d,%d,ok" launch side op name round pos reps ticks Stopwatch.Frequency bytes (n*temp) (n*traffic)

let inline equal (dst:'a[]) (expected:'a[]) =
    let a=MemoryMarshal.AsBytes(dst.AsSpan())
    let b=MemoryMarshal.AsBytes(ReadOnlySpan(expected))
    if not (a.SequenceEqual(b)) then
        let mutable i = 0
        while a[i] = b[i] do i <- i+1
        let j=i / sizeof<'a>
        failwithf "Mismatch at %d: %A vs %A, bytes %d vs %d" j dst[j] expected[j] a[i] b[i]

// Resolve exact overloads outside timing. Only delegates with span parameters are timed.
type Stretch<'S,'D> = delegate of ReadOnlySpan<'S> * double * double * double * double * Span<'D> -> unit
type Cast<'S,'D> = delegate of ReadOnlySpan<'S> * Span<'D> -> unit
let resolve<'D when 'D :> Delegate> methodName =
    let args = typeof<'D>.GetMethod("Invoke").GetParameters() |> Array.map _.ParameterType
    typeof<Native>.GetMethod(methodName,args).CreateDelegate<'D>()

let inline stretch
    launch side name (input:int->'S) (convert:int->'D) high sameOnly =
    let n=side*side
    let rng=Random 127
    let data=Array.init n (fun _ -> rng.Next(4097))
    let src=Array.map input data
    // Exact dyadic result followed by working precision and round-to-even for [0,4096] -> [0,high].
    let expected=Array.map (fun x ->
        let exact=float (x*high)/4096.
        let working=if typeof<'S> = typeof<double> then exact else float (single exact)
        convert (int (Math.Round working))) data
    let temp=Array.zeroCreate<'S> n
    let dst=Array.zeroCreate<'D> n
    let s,d=sizeof<'S>,sizeof<'D>
    let map=resolve<Stretch<'S,'S>> "StretchInto"
    let apply (a:'S[]) = map.Invoke(ReadOnlySpan src,0.,4096.,0.,float high,a.AsSpan(0,n))
    if sameOnly then
        let reference=Array.map (fun x ->
            let v=float (x*high)/4096.
            if typeof<'S> = typeof<uint16> then input (int (Math.Round v))
            else Convert.ChangeType(v,typeof<'S>) :?> 'S) data
        bench launch side (if typeof<'S> = typeof<uint16> then "u16_u16" else "f32_f32") [|"same", (fun () -> apply temp),0,2*s|]
            (fun () -> Array.Fill(temp,input 11)) (fun () -> equal temp reference)
    else
        let fused=resolve<Stretch<'S,'D>> "StretchInto"
        let cast=resolve<Cast<'S,'D>> "CastInto"
        let compose (a:'S[]) =
            apply a
            cast.Invoke(ReadOnlySpan(a,0,n),dst.AsSpan())
        let pooled () =
            let a=ArrayPool<'S>.Shared.Rent n
            try compose a
            finally ArrayPool<'S>.Shared.Return a
        let direct () = fused.Invoke(ReadOnlySpan src,0.,4096.,0.,float high,dst.AsSpan())
        bench launch side name [|"fused",direct,0,s+d; "reuse",(fun () -> compose temp),s,3*s+d; "pool",pooled,s,3*s+d|]
            (fun () -> Array.Fill(dst,convert 11)) (fun () -> equal dst expected)

let inline product a b c d = a*b-c*d
let inline cross (minor: 't -> 't -> 't -> 't -> 't) (a:'t[][]) (b:'t[][]) (dst:'t[][]) =
    let axSpan = a[0].AsSpan()
    let aySpan = a[1].AsSpan()
    let azSpan = a[2].AsSpan()
    let bxSpan = b[0].AsSpan()
    let bySpan = b[1].AsSpan()
    let bzSpan = b[2].AsSpan()
    let oxSpan = dst[0].AsSpan()
    let oySpan = dst[1].AsSpan()
    let ozSpan = dst[2].AsSpan()
    for i in 0 .. oxSpan.Length - 1 do
        let ax = axSpan[i]
        let ay = aySpan[i]
        let az = azSpan[i]
        let bx = bxSpan[i]
        let by = bySpan[i]
        let bz = bzSpan[i]
        oxSpan[i] <- minor ay bz az by
        oySpan[i] <- minor az bx ax bz
        ozSpan[i] <- minor ax by ay bx

let wide (a:single) (b:single) (c:single) (d:single) =
    single (double a*double b-double c*double d)
let compensated (a:double) b c d =
    let p=c*d
    let diff = Math.FusedMultiplyAdd(a,b,-p)
    let correction = Math.FusedMultiplyAdd(-c,d,p)
    // An unnecessary addition of +0 would erase an exact -0.
    if correction=0. then diff else diff+correction

let inline fields launch side name convert native extra alternative =
    let n=side*side
    let rng=Random 31
    // Multiples of 1/1024 with exact products, differences and oracle in both types.
    let make () = Array.init 3 (fun _ -> Array.init n (fun _ -> convert (float (rng.Next(-1024,1025))/1024.)))
    let a,b,dst=make(),make(),make()
    let expected=Array.init 3 (fun i ->
        let j,k=(i+1)%3,(i+2)%3
        Array.init n (fun t -> a[j].[t]*b[k].[t]-a[k].[t]*b[j].[t]))
    let bytes=9 * (if name="cross32" then 4 else 8)
    let verify () =
        for i in 0..2 do
            equal dst[i] expected[i]
    bench launch side name [|"scalar",(fun () -> cross product a b dst),0,bytes
                             "native",(fun () -> native a b dst),0,bytes
                             extra,(fun () -> cross alternative a b dst),0,bytes|]
        (fun () -> for plane in dst do Array.Fill(plane,convert 33.)) verify

let native32 (a:single[][]) (b:single[][]) (d:single[][]) =
    Native.Cross3Into(ReadOnlySpan a[0],ReadOnlySpan a[1],ReadOnlySpan a[2],
        ReadOnlySpan b[0],ReadOnlySpan b[1],ReadOnlySpan b[2],d[0].AsSpan(),d[1].AsSpan(),d[2].AsSpan())
let native64 (a:double[][]) (b:double[][]) (d:double[][]) =
    Native.Cross3Into(ReadOnlySpan a[0],ReadOnlySpan a[1],ReadOnlySpan a[2],
        ReadOnlySpan b[0],ReadOnlySpan b[1],ReadOnlySpan b[2],d[0].AsSpan(),d[1].AsSpan(),d[2].AsSpan())

// Separate-product rounding loses the low bits of (1+e)*(1-e) - 1.
// The wider/compensated controls should retain this exactly representable residual.
let inline cancellation convert native extra e =
    let a=[|[|convert (1.+e)|];[|convert 1.|];[|convert 0.|]|]
    let b=[|[|convert 1.|];[|convert (1.-e)|];[|convert 0.|]|]
    let r=Array.map Array.copy a
    let d=Array.map Array.copy a
    cross product a b r
    native a b d
    for i in 0..2 do equal d[i] r[i]
    if d[2].[0] <> convert 0. then failwith "Product contraction"
    cross extra a b d
    if d[2].[0] <> convert (-e*e) then failwith "Lost residual"

[<EntryPoint>]
let main args =
    CultureInfo.CurrentCulture <- CultureInfo.InvariantCulture
    let launch=int args[0]
    let same=Array.contains "--same" args
    printfn "launch,side,operation,method,round,position,calls,ticks,frequency,managed_bytes,temp_bytes,traffic_bytes,verification"
    if not same then
        cancellation single native32 wide (2. ** -13.)
        cancellation double native64 compensated (2. ** -27.)
    for side in [256;512;1024;2048] do
        stretch launch side "f32_u8" single byte 255 same
        stretch launch side "u16_u8" uint16 byte 255 same
        if not same then
            stretch launch side "f32_u16" single uint16 65535 false
            stretch launch side "f64_u16" double uint16 65535 false
            fields launch side "cross32" single native32 "widened" wide
            fields launch side "cross64" double native64 "compensated" compensated
    0
