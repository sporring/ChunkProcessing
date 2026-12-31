open System
open System.IO
open System.Text.Json
open ChunkProcessing
let check cond = if not cond then failwith "Spatial adapter mismatch"
let rejects action =
    try
        action()
        failwith "Expected invalid arguments"
    with :? ArgumentException -> ()
let packed = [|1uy;2uy;3uy;4uy;5uy;6uy;77uy|]
let r,g,b = Array.zeroCreate<byte> 2,Array.zeroCreate<byte> 2,Array.zeroCreate<byte> 2
Native.SplitRgbInto(ReadOnlySpan(packed,0,6),r.AsSpan(),g.AsSpan(),b.AsSpan())
check (r=[|1uy;4uy|] && g=[|2uy;5uy|] && b=[|3uy;6uy|])
let joined = Array.create 7 77uy
Native.JoinRgbInto(ReadOnlySpan r, ReadOnlySpan g, ReadOnlySpan b, joined.AsSpan(0,6))
check (joined = packed)
rejects (fun () -> Native.SplitRgbInto(ReadOnlySpan(packed,0,6),r.AsSpan(),g.AsSpan(),r.AsSpan()))
let v = [|3.f; 4.f|]
let zero = [|0.f|]
let m = [|99.f; 99.f|]
Native.MagnitudeInto(ReadOnlySpan(v,0,1),ReadOnlySpan(v,1,1),ReadOnlySpan zero,m.AsSpan(0,1))
check (m=[|5.f;99.f|])
Native.MagnitudeInto(ReadOnlySpan zero,ReadOnlySpan zero,ReadOnlySpan zero,m.AsSpan(0,1))
check (m[0]=0.f)
rejects (fun () -> Native.BinaryPlan(BinaryFilter.Open,33u) |> ignore)
check (Native.BinaryPlan(BinaryFilter.Close,0u).Length=0)
// At radius 32 the positive Z pass samples [z-6,z+7]. A single
// set byte in its last, separately owned plane must reach the output.
let widest = Native.BinaryPlan(BinaryFilter.Dilate,32u)[2]
check (widest.InputRange(40UL,16UL)=struct(10UL,14))
check (widest.InputRange(40UL,39UL)=struct(33UL,7))
let planes = Array.init 14 (fun i ->
    let active = if i=13 then 1uy else 0uy
    Plane(uint64 (10+i),[|active;99uy|],1))
let pixel = [|0uy;99uy|]
widest.ApplyInto(40UL,1UL,1UL,16UL,ReadOnlySpan planes,pixel.AsSpan(0,1))
check (pixel=[|1uy;99uy|])
rejects (fun () ->
    widest.ApplyInto(40UL,1UL,1UL,16UL,ReadOnlySpan(planes,0,13),pixel.AsSpan(0,1)))
check (pixel=[|1uy;99uy|])
let cases = File.ReadAllText(Path.Combine(__SOURCE_DIRECTORY__,"../../tests/fixtures/binary-morphology.json")) |> JsonSerializer.Deserialize<JsonElement>
for c in cases.EnumerateArray() do
    let shape = c.GetProperty("shape_zyx").Deserialize<int[]>()
    let d,h,w = shape[0],shape[1],shape[2]
    let n = h*w
    let erode = c.GetProperty("op").GetString() = "erode"
    let filter = if erode then BinaryFilter.Erode else BinaryFilter.Dilate
    let plan = Native.BinaryPlan(filter,c.GetProperty("radius").GetUInt32())
    let mutable planes = Array.init d (fun z ->
        let a = Array.create (n+1) (if erode then 1uy else 0uy)
        a[n] <- 99uy
        if not erode && z=d/2 then a[h/2*w+w/2] <- 1uy
        match c.TryGetProperty("hole_zyx") with
        | true,p when p[0].GetInt32()=z -> a[p[1].GetInt32()*w+p[2].GetInt32()] <- 0uy
        | _ -> ()
        Plane(uint64 z,a,n))
    for pass in plan do
        planes <- Array.init d (fun z ->
            let struct(first,count) = pass.InputRange(uint64 d,uint64 z)
            let a = Array.create (n+1) 99uy
            pass.ApplyInto(uint64 d,uint64 h,uint64 w,uint64 z,ReadOnlySpan(planes,int first,count),a.AsSpan(0,n))
            check (a[n]=99uy)
            Plane(uint64 z,a,n))
    let rows = c.GetProperty("rows").Deserialize<int[]>()
    for i in 0..rows.Length-1 do
        for x in 0..w-1 do
            check (int planes[i/h].Storage[i%h*w+x] = (rows[i] >>> x &&& 1))
let p = Native.BinaryPlan(BinaryFilter.Dilate,1u)[2]
let a = [|1uy;99uy|]
let bad = [|Plane(0UL,a,1);Plane(1UL,a,3)|]
rejects (fun () -> p.ApplyInto(2UL,1UL,1UL,0UL,ReadOnlySpan bad,a.AsSpan(1,1)))
check (a[1]=99uy)
let table = Array.init 768 (fun i -> if i<256 then 255uy-byte i else byte i)
Native.MapRgbInto(ReadOnlySpan(packed,0,6),ReadOnlySpan table,joined.AsSpan(0,6))
check (joined=[|254uy;2uy;3uy;251uy;5uy;6uy;77uy|])
for n in [767;769] do
    let invalid = Array.zeroCreate<byte> n
    rejects (fun () -> Native.MapRgbInto(ReadOnlySpan(packed,0,6),ReadOnlySpan invalid,joined.AsSpan(0,6)))
    check (joined=[|254uy;2uy;3uy;251uy;5uy;6uy;77uy|])
rejects (fun () -> Native.MapRgbInto(ReadOnlySpan(packed,0,6),ReadOnlySpan table,packed.AsSpan(0,6)))
printfn "Binary line and component checks passed"

// Packed planes carry physical byte lengths and a separate logical width.
let owner i =
    let bytes = Array.create 17 77uy
    bytes.AsSpan(0,16).Clear()
    if i=13 then BitConverter.GetBytes(1UL).CopyTo(bytes,8)
    Plane(uint64 (10+i),bytes,16)
let packedPlanes = Array.init 14 owner
let wordOut = Array.create 3 77UL
let applyPacked () = widest.ApplyPackedInto(40UL,1UL,65UL,16UL,ReadOnlySpan packedPlanes,wordOut.AsSpan(0,2))
applyPacked()
check (wordOut=[|0UL;1UL;77UL|])
let savedPlane = packedPlanes[13]
packedPlanes[13] <- Plane(23UL,Array.zeroCreate 8,16)
rejects applyPacked
packedPlanes[13] <- Plane(23UL,Array.zeroCreate 18,15)
rejects applyPacked
packedPlanes[13] <- savedPlane
check (wordOut=[|0UL;1UL;77UL|])
let mask = Array.init 130 (fun i -> if i%3=0 then 1uy else 0uy)
let values = Array.map uint16 mask
let levels = Array.create 130 1us
let words = Array.create 5 77UL
let scratchWords = Array.create 5 99UL
let decoded = Array.create 131 77uy
let binaryCalls () =
    Native.PackMaskInto(ReadOnlySpan mask,65UL,words.AsSpan(0,4))
    Native.UnpackMaskInto(ReadOnlySpan(words,0,4),65UL,decoded.AsSpan(0,130))
    Native.ThresholdPackedInto(ReadOnlySpan values,1us,65UL,scratchWords.AsSpan(0,4))
    check (Native.CountPacked(ReadOnlySpan(scratchWords,0,4),65UL)=44UL)
    Native.ComparePackedInto(Relation.Equal,ReadOnlySpan values,ReadOnlySpan levels,65UL,scratchWords.AsSpan(0,4))
    check (ReadOnlySpan(scratchWords,0,4).SequenceEqual(ReadOnlySpan(words,0,4)))
    Native.NotPackedInto(ReadOnlySpan(words,0,4),65UL,scratchWords.AsSpan(0,4))
    check (Native.CountPacked(ReadOnlySpan(scratchWords,0,4),65UL)=86UL)
    Native.LogicPackedInto(Logic.Difference,ReadOnlySpan(words,0,4),ReadOnlySpan(words,0,4),65UL,scratchWords.AsSpan(0,4))
    check (Native.CountPacked(ReadOnlySpan(scratchWords,0,4),65UL)=0UL)
    applyPacked()
let measurePacked () =
    binaryCalls()
    let start = GC.GetAllocatedBytesForCurrentThread()
    for _ in 1..100 do binaryCalls()
    check (GC.GetAllocatedBytesForCurrentThread()=start)
measurePacked()
check (decoded[..129]=mask && decoded[130]=77uy && words[4]=77UL && scratchWords[4]=99UL)
rejects (fun () -> Native.PackMaskInto(ReadOnlySpan [|1uy;2uy|],2UL,words.AsSpan(4,1)))
rejects (fun () -> Native.NotPackedInto(ReadOnlySpan(words,0,4),65UL,words.AsSpan(0,4)))
check (words[4]=77UL)
printfn "Packed masks passed"
let impulse = Array.zeroCreate<uint64> 9
impulse[4] <- 2UL
let result = Array.create 9 77UL
let temp = Array.create 9 99UL
let volume work = Native.PackedZonohedralInto(Shape3(3UL,3UL,3UL), BinaryFilter.Dilate,1u,
                                                ReadOnlySpan impulse, result.AsSpan(), (work:uint64[]).AsSpan())
rejects (fun () -> volume result)
check (result=Array.create 9 77UL)
volume temp
check (result=[|0UL;3UL;3UL;0UL;3UL;3UL;0UL;0UL;0UL|])

// The host can reuse or modify an owner between synchronous calls.
impulse[8] <- 8UL
Array.fill result 0 result.Length 77UL
Array.fill temp 0 temp.Length 99UL
rejects (fun () -> volume temp)
check (result=Array.create 9 77UL && temp=Array.create 9 99UL)
BitConverter.GetBytes(2UL).CopyTo(savedPlane.Storage,8)
rejects applyPacked
check (wordOut=[|0UL;1UL;77UL|])

// A radius-one opening must restore the block at its original position.
let cube = Array.init 49 (fun i -> if i/7>=2 && i/7<=4 && i%7>=2 && i%7<=4 then 28UL else 0UL)
let opened = Array.zeroCreate<uint64> 49
let work = Array.zeroCreate<uint64> 49
Native.PackedZonohedralInto(Shape3(7UL,7UL,7UL),BinaryFilter.Open,1u,
                            ReadOnlySpan cube,opened.AsSpan(),work.AsSpan())
check (opened=cube)
let erosion = Native.BinaryPlan(BinaryFilter.Erode,1u)
check (erosion[0].InputRange(7UL,3UL)=struct(2UL,2))
check (erosion[0].InputRange(7UL,0UL)=struct(0UL,1))
