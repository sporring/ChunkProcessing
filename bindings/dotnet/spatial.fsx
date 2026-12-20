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
rejects (fun () -> Native.MapRgbInto(ReadOnlySpan(packed,0,6),ReadOnlySpan table,packed.AsSpan(0,6)))
printfn "Binary line and component checks passed"
