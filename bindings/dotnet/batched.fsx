open System
open System.Runtime.InteropServices
open ChunkProcessing

let check ok = if not ok then failwith "Batched mismatch"
let rejects action =
    try action(); failwith "Expected rejection"
    with :? ArgumentException -> ()
let n = 257
let a = Array.init 6 (fun k -> Array.init (n+3) (fun j -> single ((j*31+k*23)%137-61)))
let b = Array.init 12 (fun _ -> Array.create (n+3) 93.f)
let c = Array.init 3 (fun _ -> Array.create (n+3) 93.f)
let r k = ReadOnlySpan<single>(a[k],1,n)
let w k = b[k].AsSpan(1,n)
let dst k = c[k].AsSpan(1,n)
let eigen () =
    let run () =
        Native.SymmetricEigensystem3Into(r 0,r 1,r 2,r 3,r 4,r 5,w 0,w 1,w 2,w 3,w 4,w 5,w 6,w 7,w 8,w 9,w 10,w 11)
        Native.SymmetricEigenvalues3Into(r 0,r 1,r 2,r 3,r 4,r 5,dst 0,dst 1,dst 2)
        for k in 0..2 do check ((dst k).SequenceEqual(w k))
        for i in 0..2 do
            Native.SymmetricEigenvector3Into(r 0,r 1,r 2,r 3,r 4,r 5,i,dst 0,dst 1,dst 2)
            for k in 0..2 do check ((dst k).SequenceEqual(w (3+3*i+k)))
    rejects (fun () -> Native.SymmetricEigenvalues3Into(r 0,r 1,r 2,r 3,r 4,r 5,w 0,w 1,w 0))
    rejects (fun () -> Native.SymmetricEigenvalues3Into(r 0,r 1,r 2,r 3,r 4,r 5,w 0,w 1,a[4].AsSpan(2,n)))
    rejects (fun () -> Native.SymmetricEigenvalues3Into(r 0,r 1,r 2,r 3,r 4,r 5,w 0,w 1,(w 2).Slice(1)))
    rejects (fun () -> Native.SymmetricEigenvector3Into(r 0,r 1,r 2,r 3,r 4,r 5,-1,w 0,w 1,w 2))
    check (b |> Array.forall (Array.forall ((=) 93.f)))
    Native.SymmetricEigenvalues3Into(ReadOnlySpan.Empty,ReadOnlySpan.Empty,ReadOnlySpan.Empty,ReadOnlySpan.Empty,ReadOnlySpan.Empty,ReadOnlySpan.Empty,Span.Empty,Span.Empty,Span.Empty)
    run()
    let start = GC.GetAllocatedBytesForCurrentThread()
    run()
    check (GC.GetAllocatedBytesForCurrentThread() = start)
    for plane in Array.append b c do check (plane[0]=93.f && plane[n+1]=93.f)

let replay () =
    let counts = Array.init 65536 (fun i -> uint64 (i%7))
    let prefix,rank = Array.zeroCreate<uint64> 65537,Array.zeroCreate<uint64> 65536
    let expectedRank = Array.zeroCreate<uint64> 65536
    Native.PrepareEqualization(counts,prefix,rank)
    let sample = Array.init 262144 (fun i -> uint16 (i*31))
    let output,expected = Array.zeroCreate<uint16> sample.Length,Array.zeroCreate<uint16> sample.Length
    for n in [0;1;16;64;257;1024;4096;8191;8192;8193;65536;262144] do
        let src = ReadOnlySpan<uint16>(sample,0,n)
        let short = MemoryMarshal.Cast<uint16,int16>(src)
        Native.EqualizeDenseInto(src,counts,prefix,expectedRank,expected.AsSpan(0,n))
        Native.EqualizePreparedDenseInto(src,prefix,rank,output.AsSpan(0,n))
        check (output=expected && rank=expectedRank)
        Native.EqualizeDenseInto(short,counts,prefix,expectedRank,MemoryMarshal.Cast<uint16,int16>(expected.AsSpan(0,n)))
        Native.EqualizePreparedDenseInto(short,prefix,rank,MemoryMarshal.Cast<uint16,int16>(output.AsSpan(0,n)))
        check (output=expected && rank=expectedRank)
    let run () = Native.EqualizePreparedDenseInto(ReadOnlySpan<uint16>(sample,0,257),prefix,rank,output.AsSpan(0,257))
    run()
    let start = GC.GetAllocatedBytesForCurrentThread()
    run()
    check (GC.GetAllocatedBytesForCurrentThread() = start)
    rejects (fun () -> Native.EqualizePreparedDenseInto(sample,prefix,rank,sample))
    rejects (fun () -> Native.EqualizePreparedDenseInto(sample,prefix,prefix.AsSpan(1),output))
    rejects (fun () -> Native.EqualizePreparedDenseInto(sample,prefix,rank,MemoryMarshal.Cast<uint64,uint16>(rank.AsSpan())))
    rejects (fun () -> Native.EqualizePreparedDenseInto(sample,prefix,rank,output.AsSpan(1)))
    prefix[0] <- 1UL
    rejects run
    let p,r = Array.create 257 1UL,Array.zeroCreate<uint64> 256
    p[0] <- 0UL
    let u,s = Array.zeroCreate<byte> 1,Array.zeroCreate<sbyte> 1
    Native.EqualizePreparedDenseInto([|0uy|],p,r,u)
    Native.EqualizePreparedDenseInto([|-128y|],p,r,s)
    check (u[0]=128uy && s[0]=0y)
eigen()
replay()
printfn "Batched eigen and prepared replay checks passed"
