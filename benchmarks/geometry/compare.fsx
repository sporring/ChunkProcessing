// Driver appended to the pinned F# reference by compare.py.
// F# materializes a list. Rust writes successive batches into the same buffer.
// Verify all ordered vertices before timing extraction without downstream consumers.
let verify w h (lo:byte[]) (hi:byte[]) iso cap =
    let newChunk (src:byte[]) =
        let c = Chunk.create<byte> (uint64 w,uint64 h,1UL)
        src.AsSpan().CopyTo(Chunk.span c)
        c
    let a,b=newChunk lo,newChunk hi
    let old () = meshBetweenChunks iso (3,7,-1) (4,8,1) a b
    let shape=Shape2(uint64 h,uint64 w)
    let faces=Array.zeroCreate<ChunkProcessing.Triangle> cap
    let checkPoint (p:Point3D) (q:Point3) =
        if p.X<>q.X || p.Y<>q.Y || p.Z<>q.Z then failwithf "vertex mismatch: %A %A" p q
    let actual (reference:Triangle array) verify =
        let mutable cursor=Nullable 0UL
        let mutable i=0
        while cursor.HasValue do
            let batch=Native.MarchingTetrahedraPaddedPlaneInto<byte>(shape,ReadOnlySpan lo,ReadOnlySpan hi,Point3(3.,7.,-1.),Point3(4.,8.,1.),iso,cursor.Value,faces.AsSpan())
            if verify then
                for j=0 to batch.Written-1 do
                    let r=reference[i+j]
                    let t=faces[j]
                    checkPoint r.A t.A
                    checkPoint r.B t.B
                    checkPoint r.C t.C
            i<-i+batch.Written
            cursor<-batch.NextCell
        if reference.Length<>i then failwith "triangle count"
    let reference = (old()).Triangles |> List.toArray
    actual reference true
    if w >= 64 then
        let newer() = actual reference false
        let older() = old() |> ignore
        let time fn =
            let before=GC.GetAllocatedBytesForCurrentThread()
            let start=System.Diagnostics.Stopwatch.GetTimestamp()
            fn()
            let t=System.Diagnostics.Stopwatch.GetElapsedTime(start).TotalMilliseconds
            let allocated = GC.GetAllocatedBytesForCurrentThread()-before
            (t,allocated)
        printfn "%d warmup F# %A native %A" w (time older) (time newer)
        let oldTimes=ResizeArray<_>()
        let newTimes=ResizeArray<_>()
        for i in 0..8 do
            if i%2=0 then
                oldTimes.Add(time older)
                newTimes.Add(time newer)
            else
                newTimes.Add(time newer)
                oldTimes.Add(time older)
        for i in 0..8 do
            printfn "%d trial %d F# %A native %A" w i oldTimes[i] newTimes[i]
        let med xs = xs |> Seq.sort |> Seq.item 4
        printfn "%d x %d pair, %d faces, cap %d, ms/managed bytes F# %A native %A" w h reference.Length cap (med oldTimes) (med newTimes)
    Chunk.decRef a
    Chunk.decRef b
    reference.Length
let mutable count=0
for mask in 0..255 do
    let layer offset = Array.init 4 (fun i-> if (1 <<< (offset+i)) &&& mask <> 0 then 1uy else 0uy)
    count <- count + verify 2 2 (layer 0) (layer 4) 0.5 12
printfn "256 patterns: %d ordered triangles matched" count
for w in [64;128] do
    let random=Random 127
    let data () = Array.init (w*w) (fun _ -> byte(random.Next(256)))
    verify w w (data()) (data()) 127.5 512 |> ignore
