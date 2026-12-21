// SPDX-License-Identifier: MPL-2.0
// The driver inserts the current StackProcessing numerical loops at build time.
open System
open System.Globalization
open System.Diagnostics
open System.IO
open System.Runtime.InteropServices
open ChunkProcessing

// HOST

let measure name n count (routes:(string*(unit -> unit))[]) =
    let times = routes |> Array.map (fun _ -> Array.zeroCreate<float> 10)
    let alloc = routes |> Array.map (fun _ -> Array.zeroCreate<int64> 10)
    for k in 0..9 do
        for j in 0..routes.Length-1 do
            let i = (j+k)%routes.Length
            let _,run = routes[i]
            let reps = if k=0 then 1 else count
            let bytes = GC.GetAllocatedBytesForCurrentThread()
            let t = Stopwatch.GetTimestamp()
            for _ in 1..reps do run()
            let elapsed = Stopwatch.GetTimestamp()-t
            alloc[i][k] <- GC.GetAllocatedBytesForCurrentThread()-bytes
            times[i][k] <- 1e6*float elapsed/float Stopwatch.Frequency/float reps
    for i in 0..routes.Length-1 do
        let route,_ = routes[i]
        let t,a = times[i],alloc[i]
        let median = (Array.sort t[3..])[3]
        let throughput = float n/median
        let bytes = Array.max a[3..]
        printfn "%s,%d,%s,%d,%.5f,%.5f,%.5f,%.5f,%.3f,%d,%d" name n route count t[0] t[1] t[2] median throughput a[0] bytes

let eigen n =
    let input = Array.init 6 (fun k ->
        let a = Array.zeroCreate<single> n
        use file = File.OpenRead("input"+string k)
        file.ReadExactly(MemoryMarshal.AsBytes(a.AsSpan()))
        a)
    let a,b,c,d,e,f = input[0],input[1],input[2],input[3],input[4],input[5]
    for name,l,host in [("values",3,values); ("vector",3,vector 1u); ("system",12,system)] do
        let create () = Array.init l (fun _ -> Array.zeroCreate<single> n)
        let x,y,t = create(),create(),create()
        let typed =
            match name with
            | "values" -> Typed.values
            | "vector" -> Typed.vector 1u
            | _ -> Typed.system
        let run =
            match name with
            | "values" -> fun () -> Native.SymmetricEigenvalues3Into(a,b,c,d,e,f,y[0],y[1],y[2])
            | "vector" -> fun () -> Native.SymmetricEigenvector3Into(a,b,c,d,e,f,1,y[0],y[1],y[2])
            | _ -> fun () -> Native.SymmetricEigensystem3Into(a,b,c,d,e,f,y[0],y[1],y[2],y[3],y[4],y[5],y[6],y[7],y[8],y[9],y[10],y[11])
        measure name n 1 [|("FSharp",fun () -> host input x);("native",run);("typed",fun () -> typed input t)|]
        if x<>t then failwith "Typed control changed the host result"
        for tag,data in ["FSharp",x;"native",y] do
            use output = File.Create(tag+name+string n)
            for part in data do output.Write(MemoryMarshal.AsBytes(ReadOnlySpan<single>(part)))

let counts = Array.init 65536 (fun i -> uint64 (i%13))
let prefix = Array.zeroCreate<uint64> 65537
let ranks () = Array.zeroCreate<uint64> 65536

let replay signed n =
    let src = Array.init n (fun i -> uint16 ((i*397) ^^^ (i >>> 4)))
    let make () = Array.zeroCreate<uint16> n
    let x,y,z = make(),make(),make()
    let h,r,p = ranks(),ranks(),ranks()
    let host () = shortcut (if signed then 32768 else 0) prefix h (src.AsSpan()) (x.AsSpan())
    let full () =
        if signed then
            Native.EqualizeDenseInto(MemoryMarshal.Cast<uint16,int16>(ReadOnlySpan src),counts,prefix,r,MemoryMarshal.Cast<uint16,int16>(y.AsSpan()))
        else Native.EqualizeDenseInto(src,counts,prefix,r,y)
    let prepared () =
        if signed then
            Native.EqualizePreparedDenseInto(MemoryMarshal.Cast<uint16,int16>(ReadOnlySpan src),prefix,p,MemoryMarshal.Cast<uint16,int16>(z.AsSpan()))
        else Native.EqualizePreparedDenseInto(src,prefix,p,z)
    let reps = min 256 (max 1 (65536/n))
    measure (if signed then "Int16" else "UInt16") n reps [|("FSharp",host);("checked",full);("prepared",prepared)|]
    let verify () =
        if x<>y || x<>z || h<>r || h<>p then failwith $"Replay mismatch at {n}"
    verify()
    // Check an additional ordered cycle outside timing.
    for _ in 1..4 do
        host()
        full()
        prepared()
        verify()

CultureInfo.CurrentCulture <- CultureInfo.InvariantCulture
printfn "operation,n,method,calls,first_us,warm1_us,warm2_us,median_us,million_per_s,first_bytes,warm_block_bytes"
let state = ranks()
measure "prepare" 65536 1 [|"native",fun () -> Native.PrepareEqualization(counts,prefix,state)|]
if prefix[0]<>0UL || state<>ranks() || Array.exists2 (<>) (Array.scan (+) 0UL counts) prefix then failwith "Invalid model"
for n in [1;16;64;257;1024;4096;8191;8192;8193;65536;262144;1048576] do
    replay false n
    replay true n
for n in [4096;65536;262144;1048576] do eigen n

let edgeCases () =
    use stream = File.OpenRead("edges")
    let n = int stream.Length/24
    let a = Array.init 6 (fun _ ->
        let x = Array.zeroCreate<single> n
        stream.ReadExactly(MemoryMarshal.AsBytes(x.AsSpan()))
        x)
    let o = Array.init 12 (fun _ -> Array.zeroCreate<single> n)
    let save name =
        use output = File.Create("edges"+name)
        for part in o do output.Write(MemoryMarshal.AsBytes(ReadOnlySpan<single>(part)))
    system a o
    save "FSharp"
    Native.SymmetricEigensystem3Into(a[0],a[1],a[2],a[3],a[4],a[5],o[0],o[1],o[2],o[3],o[4],o[5],o[6],o[7],o[8],o[9],o[10],o[11])
    save "native"
edgeCases()
