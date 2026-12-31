// Supply a matched release assembly directory via dotnet fsi --lib.
#r "ChunkProcessing.dll"
#r "Chunk.Core.dll"

open System
open System.IO
open System.Text.Json
open System.Threading
open ChunkProcessing

let check ok message = if not ok then failwith message
let rejects f =
    try
        f ()
        failwith "Invalid call succeeded"
    with :? ArgumentException -> ()

let fixture name =
    File.ReadAllText(Path.Combine(__SOURCE_DIRECTORY__, "../../tests/fixtures", name))
    |> JsonSerializer.Deserialize<JsonElement>
let values<'T> (c: JsonElement) (key: string) = c.GetProperty(key).Deserialize<'T[]>()
let expectNative = not (fsi.CommandLineArgs |> Array.contains "--missing")
check (Native.IsAvailable = expectNative) "Unexpected native library availability"

let threshold () =
    let c = fixture "threshold-u16.json"
    let x = values<uint16> c "input"
    let level = c.GetProperty("threshold").GetUInt16()
    let expected = values<int> c "stackprocessing_u8" |> Array.map byte
    let shape = values<uint64> c "shape_zyx"
    let src = Chunk.create<uint16> (shape[2],shape[1],shape[0])
    try
        x.AsSpan().CopyTo(Chunk.span src)

        let oracle = x |> Array.map (fun v -> if v >= level then 1uy else 0uy)
        check (oracle = expected) "Inclusive threshold fixture"
        let dst = Chunk.create<byte> src.Size
        try
            Array.fill dst.Bytes 0 dst.Bytes.Length 77uy
            check (dst.ByteLength < dst.Bytes.Length) "Expected an oversized rental"
            let invoke () =
                Native.ThresholdInto(Span<uint16>.op_Implicit(Chunk.span src), level, Chunk.span dst)
            if expectNative then
                invoke ()
                check ((Chunk.span dst).ToArray() = expected) "Inclusive byte mask"
                check (dst.Bytes[dst.ByteLength..] |> Array.forall ((=) 77uy)) "Pool tail modified"
                let before = Array.copy dst.Bytes
                rejects (fun () -> Native.ThresholdInto(Span<uint16>.op_Implicit(Chunk.span src), level, dst.Bytes.AsSpan()))
                check (before = dst.Bytes) "Partial write on length error"
                rejects (fun () -> Native.ThresholdInto(Span<uint16>.op_Implicit(Chunk.span src), level, src.Bytes.AsSpan(0,x.Length)))
            else
                try
                    invoke ()
                    failwith "Missing native library accepted a threshold call"
                with :? PlatformNotSupportedException -> ()
                check (dst.Bytes |> Array.forall ((=) 77uy)) "Write without native runtime"
            check ((Chunk.span src).ToArray() = x) "Input changed"
        finally
            Chunk.decRef dst
    finally
        Chunk.decRef src

// Exercise the proposed host handoff using the real pool. The planner
// receives only stage parameters and cannot pin or retain a chunk.
let gaussianIdentity () =
    let source =
        Chunk.create<float32> (2UL,2UL,1UL)
        |> Chunk.withIndex (0,0,4)
        |> Chunk.withSourceDepth 9u
    try
        let bits = [|0x80000000u;0x7fa12345u;0xffc54321u;0u|]
        Buffer.BlockCopy(bits,0,source.Bytes,0,source.ByteLength)
        let before = Chunk.ChunkStats.snapshot()
        let passes = [| Native.PlanGaussianAxis(0., Nullable())
                        Native.PlanGaussianAxis(-0., Nullable 7u)
                        Native.PlanGaussianAxis(0., Nullable 1u) |]
        let output =
            passes |> Array.fold (fun owner pass ->
                if pass.IsIdentity then owner
                else failwith "Identity requested a convolution") source
        check (obj.ReferenceEquals(source.Bytes,output.Bytes) &&
               obj.ReferenceEquals(source.RefCount,output.RefCount)) "Gaussian changed owner"
        check (output.Index = Some(0,0,4) && output.SourceDepth = Some 9u) "Gaussian metadata"
        for i in 0..bits.Length-1 do
            check (BitConverter.ToUInt32(output.Bytes,4*i) = bits[i]) "Gaussian changed bits"
        check (Chunk.ChunkStats.snapshot() = before) "Unexpected Gaussian pool activity"
    finally
        Chunk.decRef source

let maximum () =
    let rent z =
        Chunk.create<uint16> (7UL,5UL,1UL)
        |> Chunk.withIndex (0,0,z)
        |> Chunk.withSourceDepth 3u
    let inputs = Array.init 3 rent
    let dst = rent 0
    try
        for p in inputs do (Chunk.span p).Clear()
        (Chunk.span inputs[1])[17] <- 65535us
        let table = inputs |> Array.mapi (fun z p -> Plane(uint64 z,p.Bytes,p.ByteLength))
        let run z first count (output: Chunk.Chunk<uint16>) =
            Native.MaximumPlaneInto(3UL,5UL,7UL,z,ReadOnlySpan<Plane>(table,first,count),Chunk.span output)
        Array.fill dst.Bytes 0 dst.Bytes.Length 77uy
        rejects (fun () -> run 1UL 0 2 dst)
        rejects (fun () -> run 1UL 0 3 inputs[1])
        check (dst.Bytes |> Array.forall ((=) 77uy)) "Maximum changed rejected destination"
        for z in 0..2 do
            let first = max 0 (z-1)
            run (uint64 z) first (min 3 (z+2) - first) dst
            for i in 0..34 do
                let expected = if abs (i%7 - 3) <= 1 && abs (i/7 - 2) <= 1 then 65535us else 0us
                check ((Chunk.span dst)[i] = expected) "Neighborhood maximum"
            check (dst.Bytes[dst.ByteLength] = 77uy) "Maximum changed pooled tail"
        check ((Chunk.span inputs[1])[17] = 65535us) "Maximum changed source"
    finally
        Array.iter Chunk.decRef inputs
        Chunk.decRef dst

let convolution () =
    let c = (fixture "convolution-3d.json").EnumerateArray()
            |> Seq.find (fun e -> e.GetProperty("id").GetString() = "asymmetric")
    let shape, kernel = values<int> c "shape_zyx", values<uint64> c "kernel_shape_zyx"
    let d,h,w = shape[0],shape[1],shape[2]
    let n = h*w
    let input, weights, expected = values<float32> c "input", values<float32> c "weights", values<float32> c "convolution"
    let rent z =
        Chunk.create<float32> (uint64 w, uint64 h, 1UL)
        |> Chunk.withIndex (0,0,z)
        |> Chunk.withSourceDepth (uint d)
    let planes = Array.init d rent
    let dst = rent 0
    try
        for i in 0..d-1 do input.AsSpan(i*n,n).CopyTo(Chunk.span planes[i])
        let apply z (table: Plane[]) (dest: Chunk.Chunk<float32>) =
            Native.ConvolvePlaneInto(uint64 d, uint64 h, uint64 w, uint64 z,
                ReadOnlySpan<Plane>(table), kernel[0], kernel[1], kernel[2], ReadOnlySpan<float32>(weights), Chunk.span dest)
        let run z (cancel: CancellationToken) =
            let borrowed = planes[max 0 (z-1)..min (d-1) (z+1)] |> Array.map Chunk.incRef
            try
                cancel.ThrowIfCancellationRequested()
                let table = borrowed |> Array.map (fun p ->
                    let _,_,index = p.Index.Value
                    Plane(uint64 index, p.Bytes, p.ByteLength))
                let target = Chunk.withSameIndex planes[z] dst
                (Chunk.span target).Fill(-77.f)
                if z = 1 then
                    rejects (fun () -> apply z table[..1] target)
                    rejects (fun () -> apply z [| table[0]; Plane(1UL,planes[1].Bytes,3); table[2] |] target)
                    rejects (fun () -> apply z table planes[0])
                    check ((Chunk.span target).ToArray() = Array.create n -77.f) "Modified on rejection"
                apply z table target
                check ((Chunk.span target).ToArray() = expected[z*n..(z+1)*n-1]) "Wrong Z window"
                check (target.Index = Some (0,0,z) && target.SourceDepth = Some (uint d)) "Metadata"
            finally
                Array.iter Chunk.decRef borrowed
        for z in 0..d-1 do run z CancellationToken.None
        try
            run 1 (CancellationToken(true))
            failwith "Expected cancellation"
        with :? OperationCanceledException -> ()
        for z in 0..d-1 do
            check (planes[z].RefCount.Value = 1) "Unbalanced window references"
            check ((Chunk.span planes[z]).ToArray() = input[z*n..(z+1)*n-1]) "Modified input"
    finally
        Array.iter Chunk.decRef planes
        Chunk.decRef dst

// Unpooled arrays let a GC detect leaked pins independently of pool ownership.
let pinLifetime () =
    let storage = Array.zeroCreate<byte> 4
    let dst = [|0.f|]
    let table = [|Plane(0UL, storage, 4)|]
    let call z = Native.ConvolvePlaneInto(1UL,1UL,1UL,z,ReadOnlySpan<Plane>(table),1UL,1UL,1UL,ReadOnlySpan<float32>([|1.f|]),dst.AsSpan())
    call 0UL
    rejects (fun () -> call 1UL)
    WeakReference(storage)

let typedConvolution () =
    for c in (fixture "convolution-3d.json").EnumerateArray() do
        let s, k = values<int> c "shape_zyx", values<uint64> c "kernel_shape_zyx"
        let d,h,w = s[0],s[1],s[2]
        let n = h*w
        let src, weights = values<uint16> c "input", values<single> c "weights"
        let expected = values<single> c "convolution" |> Array.map (fun v -> uint16 (Math.Clamp(MathF.Round v, 0.f, 65535.f)))
        let planes = Array.init d (fun _ -> Chunk.create<uint16> (uint64 w,uint64 h,1UL))
        let dst = Chunk.create<uint16> (uint64 w,uint64 h,1UL)
        try
            let table = planes |> Array.mapi (fun i p ->
                src.AsSpan(i*n,n).CopyTo(Chunk.span p)
                Plane(uint64 i,p.Bytes,p.ByteLength))
            for z in 0..d-1 do
                let r = int k[0]/2
                let first = max 0 (z-r)
                let count = min d (z+r+1) - first
                let apply (target: Chunk.Chunk<uint16>) =
                    Native.ConvolvePlaneInto(uint64 d,uint64 h,uint64 w,uint64 z,
                        ReadOnlySpan<Plane>(table,first,count),k[0],k[1],k[2],
                        ReadOnlySpan<single>(weights),Chunk.span target)
                Array.fill dst.Bytes 0 dst.Bytes.Length 77uy
                rejects (fun () -> apply planes[z])
                apply dst
                check ((Chunk.span dst).ToArray() = expected[z*n..(z+1)*n-1]) "UInt16 samples"
                check (dst.Bytes[dst.ByteLength..] |> Array.forall ((=) 77uy)) "UInt16 guard"
                check ((Chunk.span planes[z]).ToArray() = src[z*n..(z+1)*n-1]) "UInt16 input"
        finally
            Array.iter Chunk.decRef planes
            Chunk.decRef dst

let typedLifetime () =
    let storage = [|1us;7us;10us|] |> Array.collect BitConverter.GetBytes
    let plane = Plane(0UL,storage,6)
    let dst = Array.zeroCreate<uint16> 3
    let call (table: Plane[]) =
        Native.ConvolvePlaneInto(1UL,1UL,3UL,0UL,ReadOnlySpan<Plane>(table),
            1UL,1UL,3UL,ReadOnlySpan<single>([|0.f;1.f/7.f;-0.5f|]),dst.AsSpan())
    call [|plane|]
    rejects (fun () -> call [|plane;Plane(1UL,storage,3)|])
    rejects (fun () -> call [|Plane(0UL,storage,4)|])
    check (dst = [|0us;1us;0us|]) "UInt16 contraction or partial write"
    WeakReference(storage)

Chunk.ChunkStats.reset()
threshold ()
if expectNative then
    gaussianIdentity ()
    maximum ()
    convolution ()
    typedConvolution ()
    let typedOwner = typedLifetime ()
    let owner = pinLifetime ()
    GC.Collect()
    GC.WaitForPendingFinalizers()
    GC.Collect()
    check (not owner.IsAlive && not typedOwner.IsAlive) "Pinned input leaked"
let stats = Chunk.ChunkStats.snapshot()
check (stats.Live = 0L && stats.LiveBytes = 0L && stats.Created = stats.Released) "Pool leak"
printfn "F# checks passed, native=%b, %s" Native.IsAvailable (Chunk.ChunkStats.format stats)
