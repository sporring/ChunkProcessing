using System;
using System.Linq;
using System.Runtime.InteropServices;
using ChunkProcessing;

// Example caller, outside the binding. All rentals and descriptor arrays are
// reusable. Only the optional verification sink retains intermediate results.
sealed class Streaming
{
    readonly Shape2 shape;
    readonly TensorKeypointPlan plan;
    readonly PlaneBoundary edge;
    readonly byte[][] initial, smooth;
    readonly byte[][][] integration;
    readonly float[] scratch, zero;
    readonly float[][] gradients, tensor, scores;
    readonly int[] indices;
    readonly Plane[] table;
    readonly byte[] workspace;

    static Span<float> Pixels(byte[] data) => MemoryMarshal.Cast<byte, float>(data.AsSpan());

    public Streaming(int h, int w, TensorKeypointPlan plan, PlaneBoundary edge)
    {
        shape = new((ulong)h, (ulong)w);
        this.plan = plan;
        this.edge = edge;
        int n = h * w;
        byte[][] Ring(int count) => Enumerable.Range(0, count).Select(_ => new byte[4 * n]).ToArray();
        float[][] Fields(int count) => Enumerable.Range(0, count).Select(_ => new float[n]).ToArray();
        initial = Ring(plan.Initial.Taps.Length);
        smooth = Ring(3);
        integration = Enumerable.Range(0, 6).Select(_ => Ring(plan.Integration.Taps.Length)).ToArray();
        scratch = new float[n];
        zero = new float[n];
        gradients = Fields(3);
        tensor = Fields(6);
        scores = Fields(3);
        indices = new int[Math.Max(0, h - 2) * Math.Max(0, w - 2)];
        table = new Plane[Math.Max(initial.Length, integration[0].Length)];
        workspace = new byte[Native.PlaneWorkspaceBytes(table.Length)];
    }

    void XY(ReadOnlySpan<float> src, GaussianPass pass, byte[] dst)
    {
        Native.ConvolveAxisPlaneInto(shape, src, Axis.X, pass.Taps, edge, scratch);
        Native.ConvolveAxisPlaneInto(shape, scratch, Axis.Y, pass.Taps, edge, Pixels(dst));
    }

    // Rebase the complete support interval, including supplied padding, to Z=0.
    ReadOnlySpan<Plane> Window(byte[][] ring, int start)
    {
        for (int i = 0; i < ring.Length; ++i)
        {
            var data = ring[(start + i) % ring.Length];
            table[i] = new Plane((ulong)i, data, data.Length);
        }
        return table.AsSpan(0, ring.Length);
    }

    void Z(byte[][] ring, int start, ReadOnlySpan<float> taps, Span<float> dst) =>
        Native.ConvolveAxisPlaneInto((ulong)ring.Length, shape.Height, shape.Width,
            (ulong)(ring.Length / 2), Window(ring, start), Axis.Z, taps, dst, workspace);

    void Gradient(int start, bool fused)
    {
        if (fused)
        {
            Native.GradientPlaneInto(new Shape3(3, shape.Height, shape.Width), 1, Window(smooth, start),
                edge, gradients[0], gradients[1], gradients[2]);
            return;
        }
        ReadOnlySpan<float> diff = [0.5f, 0f, -0.5f];
        var mid = Pixels(smooth[(start + 1) % 3]);
        Native.ConvolveAxisPlaneInto(shape, mid, Axis.X, diff, edge, gradients[0]);
        Native.ConvolveAxisPlaneInto(shape, mid, Axis.Y, diff, edge, gradients[1]);
        Z(smooth, start, diff, gradients[2]);
    }

    public int Run(float[][] source, int first, int end, TensorResponse kind,
        float k, double threshold, bool fused, Capture capture = null)
    {
        int count = 0;
        for (int j = 0; j < end - first + 2 * plan.SourceRadius; ++j)
        {
            int z = first - plan.SourceRadius + j;
            XY((uint)z < (uint)source.Length ? source[z] : zero, plan.Initial, initial[j % initial.Length]);
            int s = j - 2 * plan.Initial.Radius;
            if (s < 0) continue;
            Z(initial, s, plan.Initial.Taps, Pixels(smooth[s % 3]));
            int p = s - 2;
            if (p < 0) continue;
            Gradient(p, fused);
            Native.OuterProduct3Into(gradients[0], gradients[1], gradients[2],
                tensor[0], tensor[1], tensor[2], tensor[3], tensor[4], tensor[5]);
            for (int i = 0; i < 6; ++i)
                XY(tensor[i], plan.Integration, integration[i][p % integration[i].Length]);
            int t = p - 2 * plan.Integration.Radius;
            if (t < 0) continue;
            for (int i = 0; i < 6; ++i)
                Z(integration[i], t, plan.Integration.Taps, tensor[i]);
            var score = scores[t % 3];
            Native.TensorResponse3Into(tensor[0], tensor[1], tensor[2], tensor[3], tensor[4], tensor[5],
                kind, k, score);
            capture?.Record(first + t - 1, tensor, score);
            if (t < 2) continue;
            int n = Native.StrictMaximaPlaneInto(shape, scores[(t - 2) % 3], scores[(t - 1) % 3],
                score, threshold, indices);
            capture?.Peaks(first + t - 2, indices, n);
            count += n;
        }
        return count;
    }
}
