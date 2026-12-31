using System;
using System.Collections.Generic;
using System.Linq;
using ChunkProcessing;

// Verification only. Retain the two exterior response planes and every
// integrated field, including duplicate halo results at a split.
sealed class Capture(int depth)
{
    internal readonly float[][][] Fields = new float[depth + 2][][];
    internal readonly List<(int z, int i)> Points = new();

    static void Same(float[] a, float[] b)
    {
        for (int i = 0; i < a.Length; ++i)
            if (BitConverter.SingleToInt32Bits(a[i]) != BitConverter.SingleToInt32Bits(b[i]))
                throw new Exception($"Partition or pass mismatch at {i}: {a[i]} vs {b[i]}");
    }

    public void Record(int z, float[][] tensor, float[] score)
    {
        var next = tensor.Append(score).ToArray();
        if (Fields[z + 1] == null) Fields[z + 1] = next.Select(a => a.ToArray()).ToArray();
        else for (int k = 0; k < 7; ++k) Same(Fields[z + 1][k], next[k]);
    }

    public void Peaks(int z, int[] indices, int n)
    {
        for (int j = 0; j < n; ++j) Points.Add((z, indices[j]));
    }

    internal void Compare(Capture other)
    {
        for (int z = 0; z < Fields.Length; ++z)
            for (int k = 0; k < 7; ++k) Same(Fields[z][k], other.Fields[z][k]);
        if (!Points.SequenceEqual(other.Points)) throw new Exception("Different point sequences");
    }
}

static class Verify
{
    // Independent nonseparable Float64 summation. Extend the current field
    // in XY, and sample the unbounded, zero-extended source in Z.
    delegate double Field(int z, int y, int x);

    static Field Blur(Field input, double scale, int h, int w, PlaneBoundary edge)
    {
        int r = (int)Math.Ceiling(3 * scale);
        var weights = new List<(int z, int y, int x, double weight)>();
        double norm = 0;
        for (int z = -r; z <= r; ++z)
            for (int y = -r; y <= r; ++y)
                for (int x = -r; x <= r; ++x)
                {
                    double weight = Math.Exp(-(x * x + y * y + z * z) / (2 * scale * scale));
                    weights.Add((z, y, x, weight));
                    norm += weight;
                }
        return (z, y, x) =>
        {
            double sum = 0;
            foreach (var t in weights)
                sum += t.weight * Read(input, z + t.z, y + t.y, x + t.x, h, w, edge);
            return sum / norm;
        };
    }

    static double Read(Field f, int z, int y, int x, int h, int w, PlaneBoundary edge)
    {
        if ((uint)y < h && (uint)x < w) return f(z, y, x);
        if (edge is PlaneBoundary.Zero or PlaneBoundary.Constant) return 0;
        return f(z, Extend(y, h, edge), Extend(x, w, edge));
    }

    static int Extend(int index, int length, PlaneBoundary edge)
    {
        if (edge == PlaneBoundary.Replicate) return Math.Clamp(index, 0, length - 1);
        if (length == 1) return 0;
        int period = edge switch
        {
            PlaneBoundary.Reflect => 2 * length,
            PlaneBoundary.Mirror => 2 * (length - 1),
            PlaneBoundary.Periodic => length,
            _ => throw new ArgumentOutOfRangeException(nameof(edge)),
        };
        int i = ((index % period) + period) % period;
        return edge switch
        {
            PlaneBoundary.Reflect when i >= length => period - 1 - i,
            PlaneBoundary.Mirror when i >= length => period - i,
            _ => i,
        };
    }

    static void CheckBoundaries()
    {
        // Independent hand-computed extensions of the row [1, 2, 3].
        var expected = new Dictionary<PlaneBoundary, int[]>
        {
            [PlaneBoundary.Zero] =      [0, 0, 0, 0, 1, 2, 3, 0, 0, 0, 0],
            [PlaneBoundary.Replicate] = [1, 1, 1, 1, 1, 2, 3, 3, 3, 3, 3],
            [PlaneBoundary.Reflect] =   [3, 3, 2, 1, 1, 2, 3, 3, 2, 1, 1],
            [PlaneBoundary.Mirror] =    [1, 2, 3, 2, 1, 2, 3, 2, 1, 2, 3],
            [PlaneBoundary.Periodic] =  [3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1],
            [PlaneBoundary.Constant] =  [0, 0, 0, 0, 1, 2, 3, 0, 0, 0, 0],
        };
        foreach (var (edge, values) in expected)
            for (int x = -4; x <= 6; ++x)
            {
                double got = Read((_, _, ix) => ix + 1, 0, 0, x, 1, 3, edge);
                if (got != values[x + 4]) throw new Exception($"Boundary oracle {edge} at {x}: {got}");
                double singleton = Read((_, _, _) => 7, 0, 0, x, 1, 1, edge);
                double singleExpected = x == 0 || edge is not (PlaneBoundary.Zero or PlaneBoundary.Constant) ? 7 : 0;
                if (singleton != singleExpected) throw new Exception($"Singleton boundary oracle {edge} at {x}");
            }
    }

    static void Oracle(float[][] src, int h, int w, PlaneBoundary edge, TensorResponse kind,
        Capture result, double threshold)
    {
        int d = src.Length;
        var blur = Blur((z, y, x) => (uint)z < d ? src[z][y * w + x] : 0, 0.6, h, w, edge);
        // rho=0.4 has radius 2. Need one peak neighbor, two product
        // neighbors and one derivative neighbor beyond the emitted range.
        var cache = new double[d + 8, h, w];
        for (int z = -4; z < d + 4; ++z)
            for (int y = 0; y < h; ++y)
                for (int x = 0; x < w; ++x) cache[z + 4, y, x] = blur(z, y, x);
        Field smoothed = (z, y, x) => cache[z + 4, y, x];
        double S(int z, int y, int x) => Read(smoothed, z, y, x, h, w, edge);
        var axes = new (int z, int y, int x)[] { (0, 0, 1), (0, 1, 0), (1, 0, 0) };
        double G(int axis, int z, int y, int x)
        {
            var a = axes[axis];
            return (S(z + a.z, y + a.y, x + a.x) - S(z - a.z, y - a.y, x - a.x)) / 2;
        }
        var products = new[] { (0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2) }
            .Select(pair => Blur((z, y, x) => G(pair.Item1, z, y, x) * G(pair.Item2, z, y, x), 0.4, h, w, edge)).ToArray();
        var expected = new List<(int, int)>();
        for (int z = -1; z <= d; ++z)
            for (int i = 0; i < h * w; ++i)
            {
                int y = i / w, x = i % w;
                var m = products.Select(f => f(z, y, x)).ToArray();
                var actual = result.Fields[z + 1];
                for (int k = 0; k < 6; ++k)
                    if (!(Math.Abs(m[k] - actual[k][i]) <= 2e-5))
                        throw new Exception($"Tensor {edge} {kind} {z},{y},{x},{k}: expected {m[k]:R}, got {actual[k][i]:R}");
                double t = m[0] + m[3] + m[5];
                double det = m[0] * m[3] * m[5] + 2 * m[1] * m[2] * m[4] - m[0] * m[4] * m[4]
                    - m[3] * m[2] * m[2] - m[5] * m[1] * m[1];
                double score = kind == TensorResponse.Harris ? det - 0.005 * t * t * t : (t <= 1e-12 ? 0 : det / t);
                if (!(Math.Abs(score - actual[6][i]) <= 1e-4)) throw new Exception("Score mismatch");
                if (z < 0 || z >= d || x == 0 || x == w - 1 || y == 0 || y == h - 1) continue;
                float v = actual[6][i];
                bool peak = v >= threshold;
                for (int j = z; j <= z + 2; ++j)
                    for (int b = y - 1; b <= y + 1; ++b)
                        for (int a = x - 1; a <= x + 1; ++a)
                            if ((j, b, a) != (z + 1, y, x) && result.Fields[j][6][b * w + a] >= v) peak = false;
                if (peak) expected.Add((z, i));
            }
        if (!expected.SequenceEqual(result.Points)) throw new Exception("Selection mismatch");
    }

    public static void Check()
    {
        CheckBoundaries();
        const int d = 7, h = 5, w = 8;
        var plan = Native.PlanTensorKeypoints(0.6, 0.4);
        if (plan.SourceRadius != 6) throw new Exception("Support mismatch");
        int[] found = new int[2];
        foreach (var edge in Enum.GetValues<PlaneBoundary>())
            foreach (var kind in Enum.GetValues<TensorResponse>())
                foreach (int image in new[] { 0, 1, 2 })
                {
                    var source = Enumerable.Range(0, d).Select(z => Enumerable.Range(0, h * w).Select(i =>
                        image == 0 ? 1f : image == 1 ? (z >= 3 && i / w >= 2 && i % w >= 4 ? 1f : 0f)
                        : ((z * 71 + i * 29 + z * i * 5) % 109) / 108f).ToArray()).ToArray();
                    var copy = source.Select(p => p.ToArray()).ToArray();
                    var pipeline = new Streaming(h, w, plan, edge);
                    var all = new Capture(d);
                    found[(int)kind] += pipeline.Run(source, 0, d, kind, 0.005f, 0, true, all);
                    Oracle(source, h, w, edge, kind, all, 0);
                    foreach (int stride in new[] { 1, 3, 7 })
                    {
                        var split = new Capture(d);
                        for (int z = 0; z < d; z += stride)
                            pipeline.Run(source, z, Math.Min(d, z + stride), kind, 0.005f, 0, stride != 7, split);
                        all.Compare(split);
                    }
                    for (int z = 0; z < d; ++z)
                        if (!source[z].SequenceEqual(copy[z])) throw new Exception("Source changed");
                }
        if (found.Contains(0)) throw new Exception("No selection coverage");
        Console.WriteLine($"Passed full Float64, split, edge and selection checks ({found[0]} Harris and {found[1]} Forstner points)");
    }
}
