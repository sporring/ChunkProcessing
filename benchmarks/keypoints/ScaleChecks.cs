using System;
using System.Diagnostics;
using System.Linq;
using System.Runtime.InteropServices;
using ChunkProcessing;

// Deterministic plane probes only. The caller chooses all scales and Z positions.
static class ScaleChecks
{
    static Span<float> Pixels(byte[] a) => MemoryMarshal.Cast<byte, float>(a.AsSpan());

    // A unit impulse in an otherwise zero volume. Sample the center three
    // planes at fixed coordinates. No window scheduler in the library.
    static Plane[] Blur(double sigma, int sign)
    {
        const int w = 11;
        var shape = new Shape2(w, w);
        var pass = Native.PlanKeypointGaussian(sigma);
        var a = new float[w * w];
        var b = new float[w * w];
        var xy = new byte[4 * w * w];
        var zero = new byte[4 * w * w];
        a[w * w / 2] = sign;
        Native.ConvolveAxisPlaneInto(shape, a, Axis.X, pass.Taps, PlaneBoundary.Replicate, b);
        Native.ConvolveAxisPlaneInto(shape, b, Axis.Y, pass.Taps, PlaneBoundary.Replicate, Pixels(xy));
        var input = new Plane[pass.Taps.Length];
        var result = new Plane[3];
        double norm = Enumerable.Range(-pass.Radius, pass.Taps.Length).Sum(i => Math.Exp(-i * i / (2 * sigma * sigma)));
        for (int z = 0; z < 3; ++z)
        {
            for (int i = 0; i < input.Length; ++i)
                input[i] = new Plane((ulong)i, i == pass.Radius + 1 - z ? xy : zero, xy.Length);
            var dst = new byte[xy.Length];
            Native.ConvolveAxisPlaneInto((ulong)input.Length, w, w, (ulong)pass.Radius, input,
                Axis.Z, pass.Taps, Pixels(dst));
            result[z] = new Plane((ulong)z, dst, dst.Length);
            for (int i = 0; i < w * w; ++i)
            {
                int x = i % w - w / 2, y = i / w - w / 2;
                double ideal = Math.Max(Math.Abs(x), Math.Abs(y)) > pass.Radius ? 0 :
                    sign * Math.Exp(-(x * x + y * y + (z - 1) * (z - 1)) / (2 * sigma * sigma)) / Math.Pow(norm, 3);
                if (!(Math.Abs(Pixels(dst)[i] - ideal) < 2e-5)) throw new Exception("Impulse blur");
            }
        }
        return result;
    }

    static double Center(double sigma)
    {
        int r = (int)Math.Ceiling(3 * sigma);
        double total = Enumerable.Range(-r, 2 * r + 1).Sum(i => Math.Exp(-i * i / (2 * sigma * sigma)));
        return 1 / (total * total * total);
    }

    internal static void Verify()
    {
        const int w = 11;
        const double sigma = 0.9;
        var lap = new float[w * w];
        var abs = new float[w * w];
        foreach (int sign in new[] { -1, 1 })
        {
            var a = Blur(sigma, sign);
            Native.LaplacianPlaneInto(new Shape3(3, w, w), 1, a, PlaneBoundary.Replicate, lap);
            Native.UnaryInto(Unary.Abs, lap, abs);
            Native.ArithmeticInto(Arithmetic.Multiply, abs, (float)(sigma * sigma), lap);
            double ideal = 6 * sigma * sigma * Center(sigma) * (1 - Math.Exp(-0.5 / (sigma * sigma)));
            if (!(Math.Abs(lap[w * w / 2] - ideal) < 3e-4 * sigma * sigma)) throw new Exception("LoG scale");
            foreach (double scale in new[] { 0.90000001, 1.3 })
            {
                var b = Blur(scale, sign);
                var diff = new Plane[3];
                for (int z = 0; z < 3; ++z)
                {
                    var bytes = new byte[4 * w * w];
                    Native.ArithmeticInto(Arithmetic.Subtract, Pixels(b[z].Storage), Pixels(a[z].Storage), Pixels(bytes));
                    diff[z] = new Plane((ulong)z, bytes, bytes.Length);
                    for (int i = 0; i < lap.Length; ++i)
                        if (Pixels(bytes)[i] != Pixels(b[z].Storage)[i] - Pixels(a[z].Storage)[i])
                            throw new Exception("Stored difference");
                }
                var v = Pixels(diff[1].Storage)[w * w / 2];
                if (!(Math.Abs(v - sign * (Center(scale) - Center(sigma))) < 4e-5)) throw new Exception("DoG");
                if (scale == 1.3)
                {
                    var flat = new Plane[3];
                    for (int i = 0; i < 3; ++i) flat[i] = new Plane((ulong)i, new byte[4 * w * w], 4 * w * w);
                    var indices = new int[w * w];
                    int Select(double t) => Native.StrictScaleExtremaPlaneInto(new Shape2(w, w), flat, diff, flat, t, indices);
                    if (Select(Math.Abs(v)) != 1 || indices[0] != w * w / 2 || Select(double.BitIncrement(Math.Abs((double)v))) != 0)
                        throw new Exception("Contrast threshold");
                }
            }
        }
        Console.WriteLine("Signed DoG, contrast and LoG impulse checks passed");
    }

    internal static void Measure()
    {
        const int w = 128, h = 96, n = h * w;
        var rng = new Random(42);
        var planes = Enumerable.Range(0, 9).Select(i =>
        {
            var b = new byte[n * 4];
            for (int j = 0; j < n; ++j) Pixels(b)[j] = rng.NextSingle() - 0.5f;
            return new Plane((ulong)(i % 3), b, b.Length);
        }).ToArray();
        var fields = Enumerable.Range(0, 6).Select(_ => new float[n]).ToArray();
        var dst = new float[n];
        var indices = new int[n];
        var shape = new Shape3(3, h, w);
        void Time(string name, Action run)
        {
            var samples = new double[31];
            long start = Stopwatch.GetTimestamp();
            run();
            var warm = Stopwatch.GetElapsedTime(start).TotalMicroseconds;
            long bytes = GC.GetAllocatedBytesForCurrentThread();
            for (int j = 0; j < samples.Length; ++j)
            {
                start = Stopwatch.GetTimestamp();
                run();
                samples[j] = Stopwatch.GetElapsedTime(start).TotalMicroseconds;
            }
            bytes = GC.GetAllocatedBytesForCurrentThread() - bytes;
            Array.Sort(samples);
            Console.WriteLine($"{name} warm={warm:F2} median={samples[15]:F2} us allocated={bytes}");
            if (bytes != 0) throw new Exception("Managed allocation");
        }
        Time("Hessian", () => Native.HessianPlaneInto(shape, 1, planes.AsSpan(0, 3), PlaneBoundary.Replicate,
            fields[0], fields[1], fields[2], fields[3], fields[4], fields[5]));
        foreach (var k in Enum.GetValues<HessianResponse>())
            Time(k.ToString(), () => Native.HessianResponse3Into(fields[0], fields[1], fields[2],
                fields[3], fields[4], fields[5], k, 1.5, dst));
        Time("LoG", () =>
        {
            Native.LaplacianPlaneInto(shape, 1, planes.AsSpan(0, 3), PlaneBoundary.Replicate, dst);
            Native.UnaryInto(Unary.Abs, dst, fields[0]);
            Native.ArithmeticInto(Arithmetic.Multiply, fields[0], 2.25f, dst);
        });
        Time("DoG selector", () => Native.StrictScaleExtremaPlaneInto(new Shape2(h, w),
            planes.AsSpan(0, 3), planes.AsSpan(3, 3), planes.AsSpan(6, 3), 0.1, indices));
    }
}
