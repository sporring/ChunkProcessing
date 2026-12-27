open System
open System.Runtime.InteropServices
open ChunkProcessing
let check ok = if not ok then failwith "Reduction mismatch"
let rejects f =
    try f(); failwith "Expected rejection"
    with :? ArgumentException -> ()
let test () =
    check (Marshal.SizeOf<Statistics>()=48 && Marshal.SizeOf<Moments3>()=80)
    let empty = Native.StatisticsOf(ReadOnlySpan<float32>.Empty)
    check (empty.Count=0UL && Double.IsPositiveInfinity empty.Min && Double.IsNegativeInfinity empty.Max)
    let a = Native.StatisticsOf(ReadOnlySpan [|1.f;2.f|])
    let b = Native.StatisticsOf(ReadOnlySpan [|3.f|])
    let s = Native.Merge(Native.Merge(empty,a),Native.Merge(b,empty))
    check (s.Count=3UL && s.Mean=2. && s.Min=1. && s.Max=3. && s.Sum=6. && s.Variance=1. && s.StdDev=1.)
    let mutable huge = s
    huge.Count <- UInt64.MaxValue
    rejects(fun () -> Native.Merge(huge,a) |> ignore)
    let bins = Array.create 65538 99UL
    Native.HistogramInto(ReadOnlySpan [|-128y;127y;-128y|],bins.AsSpan(1,256))
    check (bins[1]=2UL && bins[256]=1UL && bins[3]=0UL && bins[257]=99UL)
    Native.HistogramInto(ReadOnlySpan<byte>.Empty,bins.AsSpan(1,256))
    check (bins[1..256] |> Array.forall ((=) 0UL))
    Native.HistogramInto(ReadOnlySpan [|-32768s;0s;32767s|],bins.AsSpan(1,65536))
    check (bins[1]=1UL && bins[32769]=1UL && bins[65536]=1UL)
    Native.HistogramInto(ReadOnlySpan [|0us;65535us;65535us|],bins.AsSpan(1,65536))
    check (bins[0]=99UL && bins[1]=1UL && bins[65536]=2UL && bins[65537]=99UL)
    rejects(fun () -> Native.HistogramInto(ReadOnlySpan [|1uy|],bins.AsSpan()))
    let signed = HistogramView.Integer(-32768L,ReadOnlySpan(bins,1,65536))
    check (Native.OtsuThreshold(signed) = -0.5 && Native.MomentsThreshold(signed) = -0.5)
    check (Native.Quantile(signed,0.25) = -32768. && Native.Quantile(signed,0.5) = 32767.)
    let large = [|1UL <<< 52; (1UL <<< 52) + 1UL|]
    check (Native.Quantile(HistogramView.Integer(0L,ReadOnlySpan large),0.5) = 1.)
    let mass = [|3UL;0UL;3UL|]
    let h = HistogramView.Uniform(0.,5.,ReadOnlySpan mass)
    check (Native.OtsuThreshold(h) = 5. && Native.Quantile(h,0.5) = 0.)
    let edges = [|0.;5.;10.|]
    let e = HistogramView.Explicit(ReadOnlySpan edges,ReadOnlySpan mass)
    check (Native.MomentsThreshold(e) = 5.)
    mass[2] <- 0UL
    check (Native.OtsuThreshold(e) = 0. && Native.Quantile(e,1.) = 0.)
    rejects(fun () -> Native.OtsuThreshold(HistogramView.Explicit(ReadOnlySpan [|1.;1.;2.|],ReadOnlySpan mass)) |> ignore)
    rejects(fun () -> Native.Quantile(HistogramView.Integer(0L,ReadOnlySpan mass),Double.NaN) |> ignore)
    check (bins[0]=99UL && bins[65537]=99UL && edges=[|0.;5.;10.|])
    let counts = [|1UL;UInt64.MaxValue|]
    rejects(fun () -> Native.MergeCounts(counts.AsSpan(),ReadOnlySpan [|2UL;1UL|]))
    check (counts[0]=1UL)
    Native.MergeCounts(counts.AsSpan(),ReadOnlySpan [|2UL;0UL|])
    check (counts[0]=3UL)
    let sum = [|0.f;0.f|]
    for op in [Projection.Identity;Projection.Abs;Projection.Square;Projection.SqrtAbs;Projection.LogAbs] do
        Native.AccumulateProjection(ReadOnlySpan [|-4.f;0.f|],op,sum.AsSpan())
    check (sum=[|18.f+float32 (log 5.);0.f|])
    rejects(fun () -> Native.AccumulateProjection(ReadOnlySpan sum,Projection.Abs,sum.AsSpan()))
    let mutable state = Moments3()
    let rows = Array.create 11 77.
    let update (x:float32[]) (y:float32[]) (z:float32[]) =
        Native.UpdateCovariance3(&state,ReadOnlySpan x,ReadOnlySpan y,ReadOnlySpan z)
    let finish () = Native.Covariance3Into(&state,rows.AsSpan(1,9))
    update [||] [||] [||]
    rejects finish
    check (rows |> Array.forall ((=) 77.))
    update [|0.f|] [|0.f|] [|0.f|]
    update [|2.f|] [|4.f|] [|-2.f|]
    finish()
    check (rows=[|77.;1.;2.;-1.;2.;4.;-2.;-1.;-2.;1.;77.|])
    rejects(fun () -> update [|1.f|] [||] [|0.f|])
    check (state.Count=2UL)
    state.Count <- UInt64.MaxValue
    rejects(fun () -> update [|1.f|] [|1.f|] [|1.f|])
    check (state.X=2. && state.Count=UInt64.MaxValue)
    state <- Moments3()
    let consts = Array.create 131 17.f
    update consts consts consts
    finish()
    check (rows[1..9] |> Array.forall ((=) 0.))
test()
printfn "Ordered reductions and covariance passed"

// Warm each P/Invoke once. All numerical state and destinations are reused.
let allocationCheck () =
    let input = Array.create 131 1.f
    let output = Array.zeroCreate<float32> 131
    let taps = [|0.25f;0.5f;0.25f|]
    let planes = [|Plane(0UL,Array.zeroCreate<byte> (131*4),131*4)|]
    let packed = Array.create 131 1uy
    let bins = Array.zeroCreate<uint64> 256
    let other = Array.zeroCreate<uint64> 256
    let mutable state = Moments3()
    let rows = Array.zeroCreate<double> 9
    let call () =
        let struct(first,count) = Native.AxisInputRange(1UL,0UL,Axis.X,3)
        Native.ConvolveAxisPlaneInto(1UL,1UL,131UL,0UL,ReadOnlySpan(planes,int first,count),Axis.X,ReadOnlySpan taps,output.AsSpan())
        Native.ArithmeticInto(Arithmetic.Multiply,ReadOnlySpan input,3.f,output.AsSpan())
        Native.HistogramInto(ReadOnlySpan packed,bins.AsSpan())
        Native.MergeCounts(bins.AsSpan(),ReadOnlySpan other)
        let h = HistogramView.Integer(0L,ReadOnlySpan bins)
        Native.OtsuThreshold(h) |> ignore
        Native.MomentsThreshold(h) |> ignore
        Native.Quantile(h,0.5) |> ignore
        let s = Native.StatisticsOf(ReadOnlySpan input)
        Native.Merge(s,s) |> ignore
        Native.AccumulateProjection(ReadOnlySpan input,Projection.Identity,output.AsSpan())
        Native.UpdateCovariance3(&state,ReadOnlySpan input,ReadOnlySpan input,ReadOnlySpan output)
        Native.Covariance3Into(&state,rows.AsSpan())
    call()
    let before = GC.GetAllocatedBytesForCurrentThread()
    for _ in 1..1000 do call()
    let allocated = GC.GetAllocatedBytesForCurrentThread()-before
    check (allocated=0L && state.Count=131131UL)
    printfn "Axis, pointwise and reduction loop allocated %d managed bytes" allocated
allocationCheck()
