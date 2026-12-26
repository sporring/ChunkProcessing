// Standalone .NET contract for six-connected worker pieces and slab replay.
open System
open ChunkProcessing

let check condition = if not condition then failwith "Incorrect component result"
let rejects action =
    try action(); failwith "Expected invalid arguments"
    with :? ArgumentException -> ()
let shape = Shape2(1UL,3UL)
let a = [|1uy;0uy;255uy|]
let b = [|1uy;1uy;1uy|]
let run (left:uint32[]) (right:uint32[]) (table:uint32[]) =
    let mutable used = 0
    check (Native.TryLabelPlaneInto(shape,ReadOnlySpan<byte>(a),ReadOnlySpan<uint32>.Empty,
                                   0,table.AsSpan(),left.AsSpan(1,3),&used))
    check (used=2)
    check (Native.CompactLabels(table.AsSpan(0,3))=2)
    Native.RemapLabels(left.AsSpan(1,3),ReadOnlySpan<uint32>(table,0,3),0)
    check (Native.TryLabelPlaneInto(shape,ReadOnlySpan<byte>(b),ReadOnlySpan<uint32>.Empty,
                                   0,table.AsSpan(),right.AsSpan(1,3),&used))
    check (used=1)
    check (Native.CompactLabels(table.AsSpan(0,2))=1)
    Native.RemapLabels(right.AsSpan(1,3),ReadOnlySpan<uint32>(table,0,2),0)
    table.AsSpan(0,4).Clear()
    Native.MergeLabelFaces(ReadOnlySpan<uint32>(left,1,3),0,ReadOnlySpan<uint32>(right,1,3),2,table.AsSpan(0,4))
    check (Native.CompactLabels(table.AsSpan(0,4))=1)
    Native.RemapLabels(left.AsSpan(1,3),ReadOnlySpan<uint32>(table,0,4),0)
    Native.RemapLabels(right.AsSpan(1,3),ReadOnlySpan<uint32>(table,0,4),2)

let test () =
    check (Native.LabelParentLength(Shape3(3UL,1UL,3UL))=6)
    let left,right,table = Array.create 5 88u, Array.create 5 88u, Array.create 5 88u
    for i=1 to 100 do run left right table
    let before = GC.GetAllocatedBytesForCurrentThread()
    for i=1 to 1000 do run left right table
    let allocated = GC.GetAllocatedBytesForCurrentThread()-before
    check (allocated=0L)
    check (left=[|88u;1u;0u;1u;88u|] && right=[|88u;1u;1u;1u;88u|] && table[4]=88u)
    rejects (fun () -> Native.RemapLabels(left.AsSpan(0,2),ReadOnlySpan<uint32>(left,1,3),0))
    rejects (fun () -> Native.RemapLabels(left.AsSpan(),ReadOnlySpan<uint32>(table),-1))
    rejects (fun () -> Native.MergeLabelFaces(ReadOnlySpan<uint32>(left),0,ReadOnlySpan<uint32>(right),2,right.AsSpan()))
    let wide,prev,next = Array.create 4 99UL,Array.create 3 66UL,Array.zeroCreate<uint64> 3
    let mutable n = 0
    check (not (Native.TryLabelPlaneInto(shape,ReadOnlySpan<byte>(a),ReadOnlySpan<uint64>.Empty,
                                         0,wide.AsSpan(0,2),prev.AsSpan(),&n)))
    check (n=2 && prev=Array.create 3 66UL && wide=Array.create 4 99UL)
    check (Native.TryLabelPlaneInto(shape,ReadOnlySpan<byte>(a),ReadOnlySpan<uint64>.Empty,
                                    0,wide.AsSpan(0,3),prev.AsSpan(),&n))
    check (Native.TryLabelPlaneInto(shape,ReadOnlySpan<byte>(b),ReadOnlySpan<uint64>(prev),
                                    n,wide.AsSpan(0,3),next.AsSpan(),&n))
    check (n=2 && Native.CompactLabels(wide.AsSpan(0,n+1))=1)
    Native.RemapLabels(prev.AsSpan(),ReadOnlySpan<uint64>(wide,0,3),0)
    check (prev=[|1UL;0UL;1UL|] && wide[3]=99UL)
    wide.AsSpan().Clear()
    Native.MergeLabelFaces(ReadOnlySpan<uint64>(prev),0,ReadOnlySpan<uint64>(prev),1,wide.AsSpan(0,3))
    check (Native.CompactLabels(wide.AsSpan(0,3))=1)
    Native.RemapLabels(prev.AsSpan(),ReadOnlySpan<uint64>([|0UL;UInt64.MaxValue|]),0)
    check (prev=[|UInt64.MaxValue;0UL;UInt64.MaxValue|])
    check (a=[|1uy;0uy;255uy|])
test ()
printfn "Six-connected label checks passed"

// Simulate two levels of host joins. Every worker owns one plane. Two
// workers form a slab, with a final singleton slab bridging the earlier IDs.
let hierarchicalReplay () =
    let w = 603
    let row = Shape2(1UL,uint64 w)
    let pieces = Array.init 5 (fun z ->
        let mask = Array.init w (fun x ->
            if x=602 || (x<=600 && (z=4 || x%2=0)) then 255uy else 0uy)
        let labels = Array.zeroCreate<uint32> w
        let forest = Array.zeroCreate<uint32> (Native.LabelParentLength(Shape3(1UL,1UL,uint64 w)))
        let mutable n = 0
        check (Native.TryLabelPlaneInto(row,ReadOnlySpan<byte>(mask),ReadOnlySpan<uint32>.Empty,
                                        0,forest.AsSpan(),labels.AsSpan(),&n))
        let count = Native.CompactLabels(forest.AsSpan(0,n+1))
        Native.RemapLabels(labels.AsSpan(),ReadOnlySpan<uint32>(forest,0,n+1),0)
        check (count=(if z=4 then 2 else 302))
        count,[|labels|])
    let stitch (parts:(int*uint32[][])[]) =
        let total = Array.sumBy fst parts
        let forest = Array.zeroCreate<uint32> (total+1)
        let mutable offset = 0
        for i=1 to parts.Length-1 do
            let prevCount,prev = parts[i-1]
            let count,planes = parts[i]
            let current = offset+prevCount
            Native.MergeLabelFaces(ReadOnlySpan<uint32>(Array.last prev),offset,
                                   ReadOnlySpan<uint32>(planes[0]),current,
                                   forest.AsSpan(0,current+count+1))
            offset <- current
        let count = Native.CompactLabels(forest.AsSpan())
        offset <- 0
        for local,planes in parts do
            for plane in planes do
                Native.RemapLabels(plane.AsSpan(),ReadOnlySpan<uint32>(forest),offset)
            offset <- offset+local
        count,Array.collect snd parts
    let count,result = pieces |> Array.chunkBySize 2 |> Array.map stitch |> stitch
    check (count=2)
    for z=0 to 4 do
        check (Object.ReferenceEquals(result[z],(snd pieces[z])[0]))
        for x=0 to w-1 do
            let expected = if x=602 then 2u elif x<=600 && (z=4 || x%2=0) then 1u else 0u
            check (result[z][x]=expected)
hierarchicalReplay ()
printfn "Hierarchical label replay passed"
