open System
open ChunkProcessing

let check ok = if not ok then failwith "64-bit image mismatch"
let reject f =
    try f(); failwith "Expected rejection"
    with :? ArgumentException -> ()
let b = 1UL <<< 53
let a = [|b+1UL;b;UInt64.MaxValue|]
let mask = Array.zeroCreate<byte> 3
Native.ThresholdInto(ReadOnlySpan a,b+1UL,mask.AsSpan())
check (mask = [|1uy;0uy;1uy|])
let other = [|b;b+1UL;UInt64.MaxValue|]
for op,expected in [Relation.Equal,[|0uy;0uy;1uy|]; Relation.NotEqual,[|1uy;1uy;0uy|]
                    Relation.Less,[|0uy;1uy;0uy|]; Relation.LessEqual,[|0uy;1uy;1uy|]
                    Relation.Greater,[|1uy;0uy;0uy|]; Relation.GreaterEqual,[|1uy;0uy;1uy|]] do
    Native.CompareInto(op,ReadOnlySpan a,ReadOnlySpan other,mask.AsSpan())
    check (mask=expected)
Native.CompareInto(Relation.Equal, ReadOnlySpan<int64>.Empty, ReadOnlySpan<int64>.Empty, Span<byte>.Empty)
let planes = a |> Array.mapi (fun i x -> Plane(uint64 i,Array.append (BitConverter.GetBytes x) (Array.create 16 97uy),8))
let dst = Array.create 5 17UL
let shape = Shape3(3UL,1UL,1UL)
Native.MaximumInto(shape,ReadOnlySpan a,dst.AsSpan(1,3))
for i in 0..2 do
    let subset = planes[max 0 (i-1)..min 2 (i+1)]
    let tmp = [|0UL|]
    Native.MaximumPlaneInto(3UL,1UL,1UL,uint64 i,ReadOnlySpan subset,tmp.AsSpan())
    check (tmp[0]=dst[i+1])
Native.MinimumPlaneInto(3UL,1UL,1UL,1UL,ReadOnlySpan planes,dst.AsSpan(2,1))
check (dst[2]=b)
let work = Array.zeroCreate<uint64> 3
Native.MedianPlaneInto(shape,1UL,ReadOnlySpan planes,1u,dst.AsSpan(2,1),work.AsSpan())
check (dst[2]=b+1UL && dst[0]=17UL && dst[4]=17UL)
reject (fun () -> Native.MedianPlaneInto(shape,1UL,ReadOnlySpan planes,1u,dst.AsSpan(2,1),work.AsSpan(1)))
reject (fun () -> Native.MaximumInto(shape,ReadOnlySpan a,a.AsSpan()))
let signed = [|Int64.MinValue;-1L;Int64.MaxValue|]
let result = Array.zeroCreate<int64> 3
Native.MedianInto(shape,ReadOnlySpan signed,1u,result.AsSpan(),(Array.zeroCreate<int64> 3).AsSpan(),Boundary.Reflect)
check (result=signed)
let counts = [|2UL;2UL|]
let prefix = [|0UL;2UL;4UL|]
let rank = [|0UL;0UL|]
let keys = [|b;b+1UL|]
let pixels = [|b+1UL;b;b+1UL|]
let apply () =
    Native.EqualizeKeysInto(ReadOnlySpan pixels,ReadOnlySpan keys,ReadOnlySpan counts,ReadOnlySpan prefix,rank.AsSpan(),dst.AsSpan(1,3))
apply()
check (dst[1..3]=pixels && rank=[|1UL;0UL|])
reject (fun () -> Native.EqualizeKeysInto(ReadOnlySpan pixels,ReadOnlySpan keys,ReadOnlySpan counts,ReadOnlySpan prefix,keys.AsSpan(),dst.AsSpan(1,3)))
let before = GC.GetAllocatedBytesForCurrentThread()
for _ in 1..1000 do apply()
let bytes = GC.GetAllocatedBytesForCurrentThread()-before
check (bytes=0L)
let v = (1L <<< 62) + (1L <<< 38) + 1L
let u = (1UL <<< 63) + (1UL <<< 39) + 1UL
check (single v <> single (double v) && single u <> single (double u))
Native.ThresholdInto(ReadOnlySpan [|v-1L;v|],v,mask.AsSpan(0,2))
check (mask[0]=0uy && mask[1]=1uy)
let extremal = [|Int64.MinValue;Int64.MaxValue|]
Native.EqualizeKeysInto(ReadOnlySpan [|Int64.MinValue;0L;Int64.MaxValue|],ReadOnlySpan extremal,
    ReadOnlySpan [|1UL;1UL|],ReadOnlySpan [|0UL;1UL;2UL|],(Array.zeroCreate<uint64> 2).AsSpan(),result.AsSpan())
check (result=[|-(1L <<< 62);0L;(1L <<< 62)-1L|])
printfn "64-bit binding checks passed"
