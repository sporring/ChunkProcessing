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

// Final-plane bridge, guards and reuse of a nonzero parent table.
let resident () =
    let shape = Shape3(2UL,1UL,5UL)
    let src = [|255uy;0uy;1uy;0uy;0uy;1uy;1uy;1uy;0uy;7uy|]
    let dst = Array.create 12 82u
    let table = Array.create (1 + Native.LabelParentLength(shape)) 91u
    let run () = Native.ConnectedComponentsInto(shape,ReadOnlySpan<byte>(src),table.AsSpan(),dst.AsSpan(1,10))
    rejects (fun () -> Native.ConnectedComponentsInto(shape,ReadOnlySpan<byte>(src),table.AsSpan(0,5),dst.AsSpan(1,10)) |> ignore)
    rejects (fun () -> Native.ConnectedComponentsInto(shape,ReadOnlySpan<byte>(src),dst.AsSpan(0,6),dst.AsSpan(1,10)) |> ignore)
    rejects (fun () -> Native.ConnectedComponentsInto(shape,ReadOnlySpan<byte>(src),table.AsSpan(),dst.AsSpan()) |> ignore)
    check (dst=Array.create 12 82u && table=Array.create 7 91u)
    for i=1 to 100 do check (run()=2)
    let before = GC.GetAllocatedBytesForCurrentThread()
    for i=1 to 1000 do check (run()=2)
    check (GC.GetAllocatedBytesForCurrentThread()=before)
    check (dst=[|82u;1u;0u;1u;0u;0u;1u;1u;1u;0u;2u;82u|] && table[6]=91u)
resident ()
printfn "Resident volume labels passed"

// A two-voxel component straddles the boundary between two borrowed slabs.
let objectFilters () =
    let shape = Shape3(4UL,3UL,3UL)
    let labels = Array.zeroCreate<uint32> 36
    let parents = Array.zeroCreate<uint32> (Native.LabelParentLength(shape))
    let sizes = Array.zeroCreate<uint64> parents.Length
    let dst = Array.create 38 99uy
    for (background, sample, fill) in [(0uy,37uy,0uy); (37uy,0uy,7uy)] do
        let src = Array.create 36 background
        src[13] <- sample
        src[22] <- sample
        let expected = Array.create 36 background
        expected[13] <- fill
        expected[22] <- fill
        let slabs = [|Plane(0UL,src[..17],18); Plane(2UL,src[18..],18)|]
        Native.EditInto(shape,src,2u,labels,parents,sizes,dst.AsSpan(1,36),fill)
        check (dst[1..36] = expected)
        Array.fill dst 1 36 99uy
        Native.EditWindowInto(shape,slabs,2u,labels,parents,sizes,dst.AsSpan(1,36),fill)
        check (dst[1..36] = expected && dst[0] = 99uy && dst[37] = 99uy)
objectFilters ()
printfn "Resident and window object filters passed"

let regions () =
    let shape = Shape3(3UL,1UL,1UL)
    let owners = [|Plane(0UL,[|91uy;0uy;10uy;91uy|],1,2);Plane(2UL,[|20uy|],1)|]
    let output = Array.create 5 88uy
    Native.ResizeWindowInto<byte>(shape,owners,Shape3(5UL,1UL,1UL),1UL,output.AsSpan(1,3))
    check (output=[|88uy;5uy;10uy;15uy;88uy|])
    Native.MaximumWindowInto<byte>(shape,owners,1UL,output.AsSpan(2,1))
    check (output[2]=20uy)
    rejects(fun () -> Native.MaximumWindowInto<byte>(shape,owners.AsSpan(1).ToArray(),2UL,output.AsSpan(2,1)))
    rejects(fun () -> Native.MaximumWindowInto<byte>(shape,owners,1UL,owners[0].Storage.AsSpan(1,1)))
    let labels = Array.zeroCreate<uint32> 3
    let table = Array.zeroCreate<uint32> 3
    check (Native.ConnectedComponentsWindowInto(shape,owners,table,labels)=1)
    check (labels=[|0u;1u;1u|])
    let large = Array.init 70 (fun i -> Plane(uint64 i,[|byte i|],1))
    let work = Array.create (Native.WindowWorkspaceBytes(70)) 1uy
    let dst = Array.zeroCreate<byte> 70
    Native.MaximumWindowInto<byte>(Shape3(70UL,1UL,1UL),large,0UL,dst,work)
    check (dst[68]=69uy && dst[69]=69uy && Array.forall ((=)0uy) work)
regions ()
printfn "Resident and window calls passed"

let validateWindowCalls () =
    let shape = Shape3(3UL,3UL,3UL)
    let src = Array.init 27 float32
    let owners = Array.init 3 (fun i ->
        let bytes = Array.zeroCreate<byte> 44
        Buffer.BlockCopy(src,i*36,bytes,4,36)
        Plane(uint64 i,bytes,4,36))
    let dst = Array.zeroCreate<float32> 27
    let one = Array.zeroCreate<float32> 9
    let taps = [|1.f;2.f;3.f|]
    let kernel = Shape3(3UL,1UL,1UL)
    Native.ConvolveInto<float32,float32>(shape,src,kernel,taps,dst)
    Native.ConvolveWindowInto<float32,float32>(shape,owners,1UL,kernel,taps,one)
    check (dst[13]=60.f && dst[9..17]=one)
    Native.ConvolveAxisInto<float32,float32>(shape,src,Axis.Z,taps,dst)
    Native.ConvolveAxisWindowInto<float32,float32>(shape,owners,1UL,Axis.Z,taps,one)
    check (dst[13]=60.f && dst[9..17]=one)
    Native.CorrelateInto(shape,ReadOnlySpan<float32>(src),kernel,ReadOnlySpan<float32>(taps),dst.AsSpan())
    Native.CorrelateWindowInto<float32,float32>(shape,owners,1UL,kernel,taps,one)
    check (dst[13]=96.f && dst[9..17]=one)
    Native.DerivativeInto(shape,src,Axis.Z,1u,dst)
    Native.DerivativeWindowInto(shape,owners,1UL,Axis.Z,1u,one)
    check (dst[13]=9.f && dst[9..17]=one)
    let bytes = Array.zeroCreate<byte> 9
    Native.ThresholdWindowInto<float32>(shape,owners,1UL,13.f,bytes)
    check (bytes=[|0uy;0uy;0uy;0uy;1uy;1uy;1uy;1uy;1uy|])
    let three = Array.init 3 (fun _ -> Array.zeroCreate<float32> 9)
    Native.GradientWindowInto(shape,owners,1UL,three[0],three[1],three[2])
    check ([for d in three -> d[4]]=[1.f;3.f;9.f])
    let length = Native.StructureTensorWorkspaceLength(shape,1UL,1UL,0.,0u,0.,0u)
    let tmp = Array.zeroCreate<float32> length
    let fields = Array.init 6 (fun _ -> Array.zeroCreate<float32> 9)
    Native.StructureTensorWindowInto(shape,owners,1UL,0.,0u,0.,0u,tmp,fields[0],fields[1],fields[2],fields[3],fields[4],fields[5])
    check ([for d in fields -> d[4]]=[1.f;3.f;9.f;9.f;27.f;81.f])
    let mask = Array.zeroCreate<byte> 27
    mask[13] <- 1uy
    let scratch = Native.DistanceScratchFor(shape,3u,2u)
    let field = Array.zeroCreate<double> scratch.FieldLength
    let line = Array.zeroCreate<double> (scratch.LineBytes/8)
    Native.SignedDistanceInto(shape,mask,2u,field,line,dst)
    check (dst[13]= -1.f && dst[12]=1.f)
    let misplaced = [|owners[0];owners[2]|]
    rejects (fun () -> Native.MaximumWindowInto<float32>(shape,misplaced,1UL,one))
    let bad = Array.init 70 (fun i -> Plane(uint64 i,[|byte i|],1))
    let work = Array.create (Native.WindowWorkspaceBytes(70)) 1uy
    let output = Array.create 70 99uy
    let apply () = Native.MaximumWindowInto<byte>(Shape3(70UL,1UL,1UL),bad,0UL,output,work)
    bad[69] <- Plane(71UL,[|69uy|],1)
    rejects apply
    check (Array.forall ((=)0uy) work && Array.forall ((=)99uy) output)
    bad[69] <- Plane(69UL,[|69uy|],1)
    apply()
    let before = GC.GetAllocatedBytesForCurrentThread()
    for i=1 to 100 do apply()
    check (GC.GetAllocatedBytesForCurrentThread()=before)
validateWindowCalls ()
printfn "Region numerical, cleanup and allocation checks passed"
