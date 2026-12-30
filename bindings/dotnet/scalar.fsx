open System
open System.IO
open System.Text.Json
open ChunkProcessing

let check ok = if not ok then failwith "Scalar volume mismatch"
let rejects f =
    try f(); failwith "Expected rejection"
    with :? ArgumentException -> ()
let fixture = JsonDocument.Parse(File.ReadAllText(Path.Combine(__SOURCE_DIRECTORY__, "../../tests/fixtures/scalar-types.json")))
let samples (name: string) = fixture.RootElement.GetProperty(name).EnumerateArray() |> Seq.map (fun v -> v.GetInt16()) |> Seq.toArray
let src = samples "input"
let dst = Array.create 7 77s
let scratch = Array.create 4 99s
let mask = Array.zeroCreate<byte> 5
let shape = Shape3(1UL,1UL,5UL)
let target () = dst.AsSpan(1,5)
let compareWith name = check (dst[1..5] = samples name && dst[0] = 77s && dst[6] = 77s)
Native.ThresholdInto(ReadOnlySpan<int16>(src),6s,mask.AsSpan())
check (mask = (samples "inclusive" |> Array.map byte))
Native.MaximumInto(shape,ReadOnlySpan<int16>(src),target())
compareWith "maximum"
Native.MinimumInto(shape,ReadOnlySpan<int16>(src),target())
compareWith "minimum"
Native.MedianInto(shape,ReadOnlySpan<int16>(src),1u,target(),scratch.AsSpan())
compareWith "median_zero"
Native.MedianInto(shape,ReadOnlySpan<int16>(src),1u,target(),scratch.AsSpan(),Boundary.Reflect)
compareWith "median"
check (scratch[3] = 99s)
Native.CorrelateInto(shape,ReadOnlySpan<int16>(src),Shape3(1UL,1UL,3UL),ReadOnlySpan<float32>(samples "weights" |> Array.map float32),target())
compareWith "correlation"
let singleVoxel = Shape3(1UL,1UL,1UL)
let tie = [|99uy|]
Native.CorrelateInto(singleVoxel,ReadOnlySpan<byte>([|5uy|]),singleVoxel,ReadOnlySpan<float32>([|0.1f|]),tie.AsSpan())
if tie[0] <> 0uy then failwith "Expected Float32 accumulation before nearest-even conversion"
let e = Math.ScaleB(1.,-27)
let fused = Array.zeroCreate<double> 3
let line = Shape3(1UL,1UL,3UL)
Native.CorrelateInto(line,ReadOnlySpan<double>([|1.;1.+e;0.|]),line,ReadOnlySpan<double>([|-1.;1.-e;0.|]),fused.AsSpan())
check (fused[1] = -e*e)
let reflected = [|0us|]
Native.GaussianZyxInto(Shape3(1UL,1UL,1UL),ReadOnlySpan<uint16>([|255us|]),ReadOnlySpan<double>([|3.;3.;3.|]),reflected.AsSpan(),(Array.zeroCreate<uint16> 2).AsSpan(),ReadOnlySpan<uint64>.Empty,Boundary.Reflect)
check (reflected[0]=255us)
let sigma = [|0.;0.;0.|]
Native.GaussianZyxInto(shape,ReadOnlySpan<int16>(src),ReadOnlySpan<double>(sigma),target(),Span<int16>.Empty,ReadOnlySpan<uint64>.Empty)
compareWith "input"
rejects(fun () -> Native.GaussianZyxInto(shape,ReadOnlySpan<int16>(src),ReadOnlySpan<double>(sigma,0,2),target(),scratch.AsSpan(),ReadOnlySpan<uint64>.Empty))
rejects(fun () -> Native.GaussianZyxInto(shape,ReadOnlySpan<int16>(src),ReadOnlySpan<double>(sigma),target(),scratch.AsSpan(),ReadOnlySpan<uint64>([|1UL|])))
rejects(fun () -> Native.MedianInto(shape,ReadOnlySpan<int16>(src),1u,target(),scratch.AsSpan(0,2),Boundary.Reflect))
rejects(fun () -> Native.MaximumInto(shape,ReadOnlySpan<int16>(src),src.AsSpan()))
compareWith "input"
check (src = samples "input")
let large = [|UInt32.MaxValue-2u;UInt32.MaxValue|]
let result = Array.zeroCreate<uint32> 3
Native.ResizeInto(Shape3(1UL,1UL,2UL),ReadOnlySpan<uint32>(large),Shape3(1UL,1UL,3UL),result.AsSpan(),true)
check (result = [|large[0];large[0]+1u;large[1]|])
let values = [|-1.0;Double.NaN;2.;2.1;3.|]
Native.ThresholdInto(ReadOnlySpan<double>(values),2.,mask.AsSpan())
check (mask = [|0uy;0uy;1uy;1uy;1uy|])
// Include each of the other storage types in the F# overload checks.
let signed = [|-128y; 5y; 6y; -9y; 127y|]
let least = Array.zeroCreate<sbyte> 5
Native.MinimumInto(shape,ReadOnlySpan<sbyte>(signed),least.AsSpan())
check (least = [|-128y;-128y;-9y;-9y;-9y|])
let bits = [|0uy;1uy;0uy;0uy;1uy|]
Native.MaximumInto(shape,ReadOnlySpan<byte>(bits),mask.AsSpan())
check (mask = Array.create 5 1uy)
let identity = [|1.f|]
let singles = Array.map float32 src
let singleResult = Array.zeroCreate<float32> 5
Native.CorrelateInto(shape,ReadOnlySpan<float32>(singles),Shape3(1UL,1UL,1UL),ReadOnlySpan<float32>(identity),singleResult.AsSpan())
check (singleResult = singles)
let ids = [|Int32.MinValue;1;2;3;Int32.MaxValue|]
let med = Array.zeroCreate<int> 5
Native.MedianInto(shape,ReadOnlySpan<int>(ids),1u,med.AsSpan(),(Array.zeroCreate<int> 3).AsSpan(),Boundary.Reflect)
check (med = ids)
let positive = Array.map uint16 src
let output = Array.zeroCreate<uint16> 5
let pool = Array.zeroCreate<uint16> 10
let smoothing = [|1.;1.;1.|]
let radii = [|1UL;1UL;1UL|]
let repeat () =
    for _ in 1..100 do
        Native.ThresholdInto(ReadOnlySpan<int16>(src),6s,mask.AsSpan())
        Native.MaximumInto(shape,ReadOnlySpan<uint16>(positive),output.AsSpan())
        Native.MedianInto(shape,ReadOnlySpan<int16>(src),1u,target(),scratch.AsSpan())
        Native.MedianInto(shape,ReadOnlySpan<int16>(src),1u,target(),scratch.AsSpan(),Boundary.Reflect)
        Native.GaussianZyxInto(shape,ReadOnlySpan<uint16>(positive),ReadOnlySpan<double>(smoothing),output.AsSpan(),pool.AsSpan(),ReadOnlySpan<uint64>(radii))
repeat()
let measure () =
    let before = GC.GetAllocatedBytesForCurrentThread()
    repeat()
    GC.GetAllocatedBytesForCurrentThread() - before
check (measure() = 0L)
printfn "Scalar volume and managed allocation checks passed"

let edge = [|9.f; 2.f; 7.f; 5.f; 4.f|]
let filtered = Array.zeroCreate<float32> 5
let votes = Array.zeroCreate<float32> 3
Native.MedianInto(shape,ReadOnlySpan edge,1u,filtered.AsSpan(),votes.AsSpan(),Boundary.Periodic)
check (filtered = [|4.f;7.f;5.f;5.f;5.f|])
let scales = [|0.;0.;1. / sqrt(2. * log 2.)|]
let support = [|0UL;0UL;1UL|]
Native.GaussianZyxInto(shape,ReadOnlySpan edge,ReadOnlySpan scales,filtered.AsSpan(),Span<float32>.Empty,ReadOnlySpan support,Boundary.Periodic)
check (filtered.[0] = 6.f && filtered.[4] = 5.5f)

let edgeVolume = Shape3(5UL,1UL,1UL)
let edgePlanes = edge |> Array.mapi (fun z v -> Plane(uint64 z,BitConverter.GetBytes v,4))
let descriptorWork = Array.zeroCreate<byte> (Native.WindowWorkspaceBytes edgePlanes.Length)
Native.MedianWindowInto<float32>(edgeVolume, ReadOnlySpan edgePlanes, 0UL, 1u,
    filtered.AsSpan(0,1), votes.AsSpan(), Boundary.Periodic, descriptorWork.AsSpan())
check (filtered.[0] = 4.f)
Native.GaussianZyxWindowInto<float32>(edgeVolume, ReadOnlySpan edgePlanes, 0UL,
    ReadOnlySpan(Array.rev scales), filtered.AsSpan(0,1), Span<float32>.Empty,
    ReadOnlySpan(Array.rev support), descriptorWork.AsSpan(), Boundary.Periodic)
check (filtered.[0] = 6.f)

// Two outputs with both Z halos supplied by the caller. Only the descriptor
// coordinates change. Keep storage, byte offsets and active lengths intact.
let localShape = Shape3(4UL,1UL,1UL)
let wrapped = Array.zeroCreate<Plane> 4
let wrappedWork = Array.zeroCreate<byte> (Native.WindowWorkspaceBytes wrapped.Length)
for start, expectedMedian, expectedGaussian in
    [ 0, [|4.f;7.f|], [|6.f;5.f|]
      3, [|5.f;5.f|], [|5.25f;5.5f|] ] do
    for j in 0..3 do
        let p = edgePlanes.[(start+j+edgePlanes.Length-1) % edgePlanes.Length]
        wrapped.[j] <- Plane(uint64 j,p.Storage,p.ByteOffset,p.ByteLength)
    Native.MedianWindowInto<float32>(localShape, ReadOnlySpan wrapped, 1UL, 1u,
        filtered.AsSpan(0,2), votes.AsSpan(), Boundary.Periodic, wrappedWork.AsSpan())
    check (filtered.[0..1] = expectedMedian)
    Native.GaussianZyxWindowInto<float32>(localShape, ReadOnlySpan wrapped, 1UL,
        ReadOnlySpan(Array.rev scales), filtered.AsSpan(0,2), Span<float32>.Empty,
        ReadOnlySpan(Array.rev support), wrappedWork.AsSpan(), Boundary.Periodic)
    check (filtered.[0..1] = expectedGaussian)
