using System;
using System.Runtime.InteropServices;

namespace ChunkProcessing;

/// <summary>Sequence of directional morphology passes.</summary>
public enum BinaryFilter
{
    /// <summary>Expand foreground.</summary>
    Dilate,
    /// <summary>Shrink foreground.</summary>
    Erode,
    /// <summary>Erode then dilate.</summary>
    Open,
    /// <summary>Dilate then erode.</summary>
    Close,
}

/// <summary>A single directional pass in a separable binary morphology plan.</summary>
public readonly struct BinaryPass
{
    internal readonly uint Radius, Index;
    internal readonly byte Erode;
    /// <summary>Number of preceding planes needed away from the boundary.</summary>
    public int Before { get; }
    /// <summary>Number of following planes needed away from the boundary.</summary>
    public int After { get; }

    internal BinaryPass(uint radius, uint index, bool erosion, int before, int after)
    {
        Radius = radius;
        Index = index;
        Erode = (byte)(erosion ? 1 : 0);
        Before = before;
        After = after;
    }

    /// <summary>Get the first global Z and number of input planes clipped to the physical stack.</summary>
    /// <param name="depth">Number of XY planes in the complete stack.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    public (ulong First, int Count) InputRange(ulong depth, ulong z)
    {
        if (Radius == 0 || z >= depth) throw new ArgumentOutOfRangeException();
        ulong left = Math.Min(z, (ulong)Before);
        ulong right = Math.Min(depth - z - 1, (ulong)After);
        return (z - left, (int)(1 + left + right));
    }

    /// <summary>Filter one XY mask plane from the ordered inputs given by InputRange.</summary>
    /// <param name="depth">Number of XY planes in the complete stack.</param>
    /// <param name="height">Number of rows per plane.</param>
    /// <param name="width">Logical pixels per row, excluding padding.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="planes">Ordered borrowed XY planes covering the clipped input range. Each Z is global.</param>
    /// <param name="output">Writable result for the active samples.</param>
    public void ApplyInto(ulong depth, ulong height, ulong width, ulong z,
        ReadOnlySpan<Plane> planes, Span<byte> output)
        => Native.ApplyLine(this, depth, height, width, z, planes, output, false);

    /// <summary>Filter one packed XY plane. Width counts pixels. Each Plane has
    /// height × ceil(width/64) active native UInt64 words with zero high padding.</summary>
    /// <param name="depth">Number of XY planes in the complete stack.</param>
    /// <param name="height">Number of rows per plane.</param>
    /// <param name="width">Logical pixels per row, excluding padding.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="planes">Ordered borrowed XY planes covering the clipped input range. Each Z is global.</param>
    /// <param name="output">Writable result for the active samples.</param>
    public void ApplyPackedInto(ulong depth, ulong height, ulong width, ulong z,
        ReadOnlySpan<Plane> planes, Span<ulong> output)
        => Native.ApplyLine(this, depth, height, width, z, planes, MemoryMarshal.AsBytes(output), true);
}

public static unsafe partial class Native
{
    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_binary_plan(uint radius, byte* plan, ulong len);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_binary_plan_xy(uint radius, byte* plan, ulong len);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_binary_line(uint radius, uint index, byte erode,
        ulong depth, ulong height, ulong width, ulong z, PlaneDescriptor* src,
        ulong count, byte* dst, ulong len);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_rgb_split(byte* src, ulong len, byte* r, ulong nr,
        byte* g, ulong ng, byte* b, ulong nb);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_rgb_join(byte* r, ulong nr, byte* g, ulong ng,
        byte* b, ulong nb, byte* dst, ulong len);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_magnitude_f32(float* x, ulong nx, float* y, ulong ny,
        float* z, ulong nz, float* dst, ulong len);

    /// <summary>Plan directional binary passes in execution order. Erosion reflects
    /// the dilation offsets and reverses their order. Use each pass’s InputRange.</summary>
    /// <param name="filter">Binary operation to perform in the specified pass order.</param>
    /// <param name="radius">Support in samples on either side of the center.</param>
    public static BinaryPass[] BinaryPlan(BinaryFilter filter, uint radius)
        => MakeBinaryPlan(filter, radius, false);

    /// <summary>Prepare binary morphology passes that act independently on each XY plane. Each byte or packed pass
    /// reads only the selected plane and uses zero exterior in X and Y.</summary>
    /// <param name="filter">Binary operation to perform in the specified pass order.</param>
    /// <param name="radius">Support in samples on either side of the center.</param>
    public static BinaryPass[] BinaryPlanXY(BinaryFilter filter, uint radius)
        => MakeBinaryPlan(filter, radius, true);

    private static BinaryPass[] MakeBinaryPlan(BinaryFilter filter, uint radius, bool xy)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        if (!Enum.IsDefined(filter)) throw new ArgumentOutOfRangeException(nameof(filter));
        byte* plan = stackalloc byte[27];
        Check(xy ? cp_v1_binary_plan_xy(radius, plan, 13) : cp_v1_binary_plan(radius, plan, 27));
        int n = plan[0];
        bool firstErodes = filter is BinaryFilter.Erode or BinaryFilter.Open;
        var passes = new BinaryPass[filter is BinaryFilter.Open or BinaryFilter.Close ? 2*n : n];
        for (int i = 0; i < passes.Length; i++)
        {
            int line = i % n;
            bool erode = (i < n) == firstErodes;
            // The native table describes dilation. Erosion reflects the
            // sampling offsets and visits the same lines in reverse order.
            if (erode) line = n - 1 - line;
            passes[i] = xy
                ? new BinaryPass(radius, plan[1 + line], erode, 0, 0)
                : new BinaryPass(radius, (uint)line, erode,
                    plan[(erode ? 2 : 1) + 2*line], plan[(erode ? 1 : 2) + 2*line]);
        }
        return passes;
    }

    internal static void ApplyLine(BinaryPass pass, ulong depth, ulong height, ulong width,
        ulong z, ReadOnlySpan<Plane> planes, Span<byte> output, bool packed)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        if (planes.Length != pass.InputRange(depth,z).Count)
            throw new ArgumentException("Incorrect plane count.");
        PlaneDescriptor* table = stackalloc PlaneDescriptor[planes.Length];
        Span<GCHandle> pins = stackalloc GCHandle[planes.Length];
        int pinned = 0;
        try
        {
            Pin(planes, packed ? sizeof(ulong) : 1, table, pins, ref pinned);
            fixed (byte* dst = output)
            {
                if (packed)
                    Check(cp_v1_binary_line_packed(pass.Radius, pass.Index, pass.Erode, depth, height,
                        width, z, table, (ulong)planes.Length, (ulong*)dst, (ulong)output.Length / sizeof(ulong)));
                else
                    Check(cp_v1_binary_line(pass.Radius, pass.Index, pass.Erode, depth, height,
                        width, z, table, (ulong)planes.Length, dst, (ulong)output.Length));
            }
        }
        finally
        {
            while (pinned > 0) pins[--pinned].Free();
        }
    }

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_rgb_map(byte* src, ulong len, byte* table, ulong entries,
        byte* dst, ulong dstLen);

    /// <summary>Transform packed RGB triples with three consecutive 256-entry channel tables.</summary>
    /// <param name="packed">Interleaved red, green and blue bytes, three per pixel.</param>
    /// <param name="table">Three consecutive 256-entry lookup tables, red first.</param>
    /// <param name="output">Writable result for the active samples.</param>
    public static void MapRgbInto(ReadOnlySpan<byte> packed, ReadOnlySpan<byte> table, Span<byte> output)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (byte* src = packed, lookup = table, dst = output)
            Check(cp_v1_rgb_map(src, (ulong)packed.Length, lookup, (ulong)table.Length, dst, (ulong)output.Length));
    }

    /// <summary>Separate interleaved RGB bytes into three independent channel spans.</summary>
    /// <param name="packed">Interleaved red, green and blue bytes, three per pixel.</param>
    /// <param name="r">Red channel, one byte per pixel.</param>
    /// <param name="g">Green channel, one byte per pixel.</param>
    /// <param name="b">Blue channel, one byte per pixel.</param>
    public static void SplitRgbInto(ReadOnlySpan<byte> packed, Span<byte> r, Span<byte> g, Span<byte> b)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (byte* src = packed, x = r, y = g, z = b)
            Check(cp_v1_rgb_split(src, (ulong)packed.Length, x, (ulong)r.Length, y, (ulong)g.Length, z, (ulong)b.Length));
    }

    /// <summary>Interleave three equal-length channel spans in RGB order.</summary>
    /// <param name="r">Red channel, one byte per pixel.</param>
    /// <param name="g">Green channel, one byte per pixel.</param>
    /// <param name="b">Blue channel, one byte per pixel.</param>
    /// <param name="packed">Interleaved red, green and blue bytes, three per pixel.</param>
    public static void JoinRgbInto(ReadOnlySpan<byte> r, ReadOnlySpan<byte> g, ReadOnlySpan<byte> b, Span<byte> packed)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (byte* x = r, y = g, z = b, dst = packed)
            Check(cp_v1_rgb_join(x, (ulong)r.Length, y, (ulong)g.Length, z, (ulong)b.Length, dst, (ulong)packed.Length));
    }

    /// <summary>Compute Euclidean lengths of XYZ vectors from three independent spans.</summary>
    /// <param name="x">X components, one per vector.</param>
    /// <param name="y">Y components, one per vector.</param>
    /// <param name="z">Z components, one per vector.</param>
    /// <param name="output">Writable result for the active samples.</param>
    public static void MagnitudeInto(ReadOnlySpan<float> x, ReadOnlySpan<float> y, ReadOnlySpan<float> z, Span<float> output)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (float* a = x, b = y, c = z, dst = output)
            Check(cp_v1_magnitude_f32(a, (ulong)x.Length, b, (ulong)y.Length, c, (ulong)z.Length, dst, (ulong)output.Length));
    }
}
