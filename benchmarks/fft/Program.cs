using System;
using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using ChunkProcessing;

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
if (args.Length != 0)
{
    if (args.Length != 2 || args[0] is not ("planes" or "batch"))
        throw new ArgumentException("Expected planes|batch and cube side");
    Stream(int.Parse(args[1]), args[0] == "batch");
    return;
}
Console.WriteLine("xyz,round,plan_ms,xy_ms,z_ms,inverse_z_ms,inverse_xy_ms,managed_bytes,scratch_bytes,table_bytes");
foreach (var (w,h,d) in new[] { (97,65,7), (128,96,32), (128,128,128), (512,512,32), (256,256,256) })
    Run(w, h, d);

static Span<float> Data(Plane p) => MemoryMarshal.Cast<byte,float>(p.Storage.AsSpan(0,p.ByteLength));

static void Check(ReadOnlySpan<float> result, ReadOnlySpan<float> expected)
{
    double diff = 0, norm = 0;
    for (int j = 0; j < result.Length; ++j)
    {
        double delta = (double)result[j] - expected[j];
        diff += delta * delta;
        norm += (double)expected[j] * expected[j];
    }
    if (!(diff < 4e-10 * norm)) throw new Exception("Relative L2 mismatch");
}

static void Run(int w, int h, int d)
{
    int cols = (w/2 + 1) * h;
    var planes = new Plane[d];
    var src = new float[d][];
    var dst = new float[d][];
    for (int i = 0; i < d; ++i)
    {
        planes[i] = new Plane((ulong)i, new byte[8*cols], 8*cols);
        src[i] = new float[w*h];
        dst[i] = new float[w*h];
        for (int j = 0; j < w*h; ++j)
            src[i][j] = (float)(((i*w*h+j)*137L) % 503) / 503f - 0.5f;
    }
    long t = Stopwatch.GetTimestamp();
    using var xy = FftPlan.RealXY(h,w);
    using var z = FftPlan.ComplexZ(d);
    double plan = Stopwatch.GetElapsedTime(t).TotalMilliseconds;
    var work = new float[Math.Max(Math.Max(xy.ForwardScratchLength,xy.ConsumeScratchLength),
        Math.Max(z.ForwardScratchLength,z.InverseScratchLength))];
    var table = new byte[Native.PlaneWorkspaceBytes(d)];

    // Dense result for validation only. Excluded from the timed calls.
    using var xyz = FftPlan.RealXYZ(new Shape3((ulong)d,(ulong)h,(ulong)w));
    var all = new float[d*w*h];
    for (int i = 0; i < d; ++i) src[i].CopyTo(all,i*w*h);
    var expected = new float[2*d*cols];
    xyz.ForwardInto(all,expected,new float[xyz.ForwardScratchLength]);

    for (int round = 0; round < 6; ++round)
    {
        long before = GC.GetAllocatedBytesForCurrentThread();
        long a = Stopwatch.GetTimestamp();
        for (int i = 0; i < d; ++i) xy.ForwardInto(src[i],Data(planes[i]),work);
        long b = Stopwatch.GetTimestamp();
        z.ForwardZInPlace(planes,cols,work,table);
        long c = Stopwatch.GetTimestamp();
        long allocated = GC.GetAllocatedBytesForCurrentThread() - before;
        for (int i = 0; i < d; ++i) Check(Data(planes[i]),expected.AsSpan(i*2*cols,2*cols));

        before = GC.GetAllocatedBytesForCurrentThread();
        long e = Stopwatch.GetTimestamp();
        z.InverseZInPlace(planes,cols,work,table);
        long f = Stopwatch.GetTimestamp();
        for (int i = 0; i < d; ++i) xy.InverseConsume(Data(planes[i]),dst[i],work);
        long g = Stopwatch.GetTimestamp();
        allocated += GC.GetAllocatedBytesForCurrentThread() - before;
        for (int i = 0; i < d; ++i) Check(dst[i],src[i]);

        static double Ms(long start, long stop) => Stopwatch.GetElapsedTime(start,stop).TotalMilliseconds;
        Console.WriteLine($"{w}x{h}x{d},{round},{plan:F5},{Ms(a,b):F5},{Ms(b,c):F5},{Ms(e,f):F5},{Ms(f,g):F5},{allocated},{4*work.Length},{table.Length}");
    }
}

// Fresh process per case. Only the spectral result stays resident between passes.
// Batch emulates a contiguous intermediate with the same numerical kernels.
static void Stream(int n, bool batch)
{
    int cols = checked(n*(n/2+1));
    var spectra = new Plane[n];
    for (int i = 0; i < n; ++i)
        spectra[i] = new Plane((ulong)i,new byte[checked(8*cols)],8*cols);
    var staging = batch ? new float[checked(2*n*cols)] : Array.Empty<float>();
    var plane = new float[checked(n*n)];
    using var xy = FftPlan.RealXY(n,n);
    using var z = FftPlan.ComplexZ(n);
    var work = new float[Math.Max(Math.Max(xy.ForwardScratchLength,xy.ConsumeScratchLength),
        Math.Max(z.ForwardScratchLength,z.InverseScratchLength))];
    var table = batch ? Array.Empty<byte>() : new byte[Native.PlaneWorkspaceBytes(n)];
    static float Sample(int i, int j) => ((i*71+j*137)%503)/503f - 0.5f;
    Console.WriteLine("side,batch,round,forward_ms,inverse_ms,managed_bytes,scratch_bytes,table_bytes");
    for (int round = 0; round < 4; ++round)
    {
        long forward = 0, inverse = 0;
        long before = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < n; ++i)
        {
            for (int j = 0; j < plane.Length; ++j) plane[j] = Sample(i,j);
            long start = Stopwatch.GetTimestamp();
            xy.ForwardInto(plane,batch ? staging.AsSpan(2*i*cols,2*cols) : Data(spectra[i]),work);
            forward += Stopwatch.GetTimestamp() - start;
        }
        long t = Stopwatch.GetTimestamp();
        if (batch)
        {
            z.ForwardZInPlace(staging,work);
            for (int i = 0; i < n; ++i) staging.AsSpan(2*i*cols,2*cols).CopyTo(Data(spectra[i]));
        }
        else z.ForwardZInPlace(spectra,cols,work,table);
        forward += Stopwatch.GetTimestamp() - t;
        t = Stopwatch.GetTimestamp();
        if (batch)
        {
            for (int i = 0; i < n; ++i) Data(spectra[i]).CopyTo(staging.AsSpan(2*i*cols,2*cols));
            z.InverseZInPlace(staging,work);
        }
        else z.InverseZInPlace(spectra,cols,work,table);
        inverse += Stopwatch.GetTimestamp() - t;
        double diff = 0, norm = 0;
        for (int i = 0; i < n; ++i)
        {
            t = Stopwatch.GetTimestamp();
            xy.InverseConsume(batch ? staging.AsSpan(2*i*cols,2*cols) : Data(spectra[i]),plane,work);
            inverse += Stopwatch.GetTimestamp() - t;
            for (int j = 0; j < plane.Length; ++j)
            {
                double x = Sample(i,j), error = plane[j]-x;
                diff += error*error;
                norm += x*x;
            }
        }
        long allocated = GC.GetAllocatedBytesForCurrentThread() - before;
        if (!(diff < 4e-10*norm)) throw new Exception("Round trip failed");
        double ms = 1000.0 / Stopwatch.Frequency;
        Console.WriteLine($"{n},{batch},{round},{ms*forward:F3},{ms*inverse:F3},{allocated},{4*work.Length},{table.Length}");
    }
}
