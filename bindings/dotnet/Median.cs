using System;
using System.Runtime.InteropServices;

namespace ChunkProcessing;

/// <summary>Specify the positive dimensions of a volume in depth, height, width order. X is contiguous.</summary>
/// <param name="Depth">Number of planes along Z.</param>
/// <param name="Height">Rows per plane along Y.</param>
/// <param name="Width">Contiguous samples per row along X.</param>
public readonly record struct Shape3(ulong Depth, ulong Height, ulong Width);

public static unsafe partial class Native
{
    /// <summary>Largest representable radius. Validate the required scratch before allocation.</summary>
    public const uint MaxMedianRadius = uint.MaxValue;

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_median_requirements(ulong depth, ulong z, uint radius, ulong* triple);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_median_requirements_for(ulong depth, ulong height, ulong width,
        ulong z, uint radius, ulong* triple);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_median_preferred_scratch_len(ulong depth, ulong height,
        ulong width, uint radius, byte kind, ulong* elements);

    /// <summary>Get the preferred scratch length for MedianPlaneInto or MedianInto.</summary>
    /// <typeparam name="T">Input sample type.</typeparam>
    /// <param name="shape">Global depth, height and width, even for one output plane.</param>
    /// <param name="radius">Half-width on each axis longer than one.</param>
    /// <returns>Elements of T per concurrent call.</returns>
    /// <remarks>
    /// For byte or ushort with three active axes, radius one uses the minimum
    /// 27 elements. Radii two and three use rolling histograms when this
    /// preferred length is supplied. The entire preferred prefix may change.
    /// Pass only the minimum from MedianRequirementsFor to preserve the rest
    /// of a rental. Results are identical. Scratch needs no clearing.
    /// </remarks>
    public static int MedianPreferredScratchLength<T>(Shape3 shape, uint radius) where T : unmanaged
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        byte kind;
        if (typeof(T) == typeof(byte)) kind = 1;
        else if (typeof(T) == typeof(ushort)) kind = 2;
        else if (typeof(T) == typeof(sbyte) || typeof(T) == typeof(short) ||
                 typeof(T) == typeof(int) || typeof(T) == typeof(uint) ||
                 typeof(T) == typeof(long) || typeof(T) == typeof(ulong) ||
                 typeof(T) == typeof(float) || typeof(T) == typeof(double)) kind = 0;
        else throw new NotSupportedException();
        ulong elements;
        Check(cp_v1_median_preferred_scratch_len(shape.Depth, shape.Height, shape.Width, radius, kind, &elements));
        return checked((int)elements);
    }

    /// <summary>Get the first global plane, plane count and minimum scratch elements for a median, skipping singleton axes.</summary>
    /// <param name="shape">Logical depth, height and width in pixels, including planes outside this call.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="radius">Support in samples on either side of the center.</param>
    public static (ulong First, int Count, int ScratchLength) MedianRequirementsFor(Shape3 shape,
        ulong z, uint radius)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        ulong* triple = stackalloc ulong[3];
        Check(cp_v1_median_requirements_for(shape.Depth, shape.Height, shape.Width, z, radius, triple));
        return (triple[0], checked((int)triple[1]), checked((int)triple[2]));
    }

    // Conservative cube size when the in-plane dimensions are unknown.
    /// <summary>Get a conservative median window and cube scratch count when XY dimensions are unknown.</summary>
    /// <param name="depth">Number of XY planes in the complete stack.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="radius">Support in samples on either side of the center.</param>
    public static (ulong First, int Count, int ScratchLength) MedianRequirements(ulong depth, ulong z, uint radius)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        ulong* triple = stackalloc ulong[3];
        Check(cp_v1_median_requirements(depth, z, radius, triple));
        return (triple[0], checked((int)triple[1]), checked((int)triple[2]));
    }

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_median_u8(ulong depth, ulong height, ulong width, ulong z,
        PlaneDescriptor* src, ulong count, uint radius, byte* dst, ulong len, byte* scratch, ulong scratchLen);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_median_u16(ulong depth, ulong height, ulong width, ulong z,
        PlaneDescriptor* src, ulong count, uint radius, ushort* dst, ulong len, ushort* scratch, ulong scratchLen);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_median_i32(ulong depth, ulong height, ulong width, ulong z,
        PlaneDescriptor* src, ulong count, uint radius, int* dst, ulong len, int* scratch, ulong scratchLen);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_median_f32(ulong depth, ulong height, ulong width, ulong z,
        PlaneDescriptor* src, ulong count, uint radius, float* dst, ulong len, float* scratch, ulong scratchLen);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_median_i64(ulong depth, ulong height, ulong width, ulong z,
        PlaneDescriptor* src, ulong count, uint radius, long* dst, ulong len, long* scratch, ulong scratchLen);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_median_u64(ulong depth, ulong height, ulong width, ulong z,
        PlaneDescriptor* src, ulong count, uint radius, ulong* dst, ulong len, ulong* scratch, ulong scratchLen);

    /// <summary>Compute the neighborhood median for one XY plane using zero beyond the volume. Use MedianRequirementsFor for the minimum or MedianPreferredScratchLength for faster integer paths.</summary>
    /// <param name="shape">Logical depth, height and width in pixels, including planes outside this call.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="src">Ordered borrowed XY planes covering the clipped input range. Each Z is global.</param>
    /// <param name="radius">Support in samples on either side of the center.</param>
    /// <param name="dst">Writable result, disjoint from the inputs and workspace.</param>
    /// <param name="scratch">Typed selection buffer. Use MedianRequirementsFor for the minimum or MedianPreferredScratchLength for the fast path.</param>
    public static void MedianPlaneInto(Shape3 shape, ulong z, ReadOnlySpan<Plane> src, uint radius,
        Span<byte> dst, Span<byte> scratch)
        => Median(shape, z, src, radius, dst, scratch, default);

    /// <summary>Compute the neighborhood median for one XY plane using zero beyond the volume. Use MedianRequirementsFor for the minimum or MedianPreferredScratchLength for faster integer paths.</summary>
    /// <param name="shape">Logical depth, height and width in pixels, including planes outside this call.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="src">Ordered borrowed XY planes covering the clipped input range. Each Z is global.</param>
    /// <param name="radius">Support in samples on either side of the center.</param>
    /// <param name="dst">Writable result, disjoint from the inputs and workspace.</param>
    /// <param name="scratch">Typed selection buffer. Use MedianRequirementsFor for the minimum or MedianPreferredScratchLength for the fast path.</param>
    /// <param name="planeWorkspace">Aligned bytes from PlaneWorkspaceBytes for the descriptor count. Omit only when the query returns zero.</param>
    public static void MedianPlaneInto(Shape3 shape, ulong z, ReadOnlySpan<Plane> src, uint radius,
        Span<byte> dst, Span<byte> scratch, Span<byte> planeWorkspace)
        => Median(shape, z, src, radius, dst, scratch, planeWorkspace);

    /// <summary>Compute the neighborhood median for one XY plane using zero beyond the volume. Use MedianRequirementsFor for the minimum or MedianPreferredScratchLength for faster integer paths.</summary>
    /// <param name="shape">Logical depth, height and width in pixels, including planes outside this call.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="src">Ordered borrowed XY planes covering the clipped input range. Each Z is global.</param>
    /// <param name="radius">Support in samples on either side of the center.</param>
    /// <param name="dst">Writable result, disjoint from the inputs and workspace.</param>
    /// <param name="scratch">Typed selection buffer. Use MedianRequirementsFor for the minimum or MedianPreferredScratchLength for the fast path.</param>
    public static void MedianPlaneInto(Shape3 shape, ulong z, ReadOnlySpan<Plane> src, uint radius,
        Span<ushort> dst, Span<ushort> scratch)
        => Median(shape, z, src, radius, dst, scratch, default);

    /// <summary>Compute the neighborhood median for one XY plane using zero beyond the volume. Use MedianRequirementsFor for the minimum or MedianPreferredScratchLength for faster integer paths.</summary>
    /// <param name="shape">Logical depth, height and width in pixels, including planes outside this call.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="src">Ordered borrowed XY planes covering the clipped input range. Each Z is global.</param>
    /// <param name="radius">Support in samples on either side of the center.</param>
    /// <param name="dst">Writable result, disjoint from the inputs and workspace.</param>
    /// <param name="scratch">Typed selection buffer. Use MedianRequirementsFor for the minimum or MedianPreferredScratchLength for the fast path.</param>
    /// <param name="planeWorkspace">Aligned bytes from PlaneWorkspaceBytes for the descriptor count. Omit only when the query returns zero.</param>
    public static void MedianPlaneInto(Shape3 shape, ulong z, ReadOnlySpan<Plane> src, uint radius,
        Span<ushort> dst, Span<ushort> scratch, Span<byte> planeWorkspace)
        => Median(shape, z, src, radius, dst, scratch, planeWorkspace);

    /// <summary>Compute the neighborhood median for one XY plane using zero beyond the volume. Size inputs and typed scratch with MedianRequirementsFor.</summary>
    /// <param name="shape">Logical depth, height and width in pixels, including planes outside this call.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="src">Ordered borrowed XY planes covering the clipped input range. Each Z is global.</param>
    /// <param name="radius">Support in samples on either side of the center.</param>
    /// <param name="dst">Writable result, disjoint from the inputs and workspace.</param>
    /// <param name="scratch">Typed selection buffer. Use MedianRequirementsFor for the minimum or MedianPreferredScratchLength for the fast path.</param>
    public static void MedianPlaneInto(Shape3 shape, ulong z, ReadOnlySpan<Plane> src, uint radius,
        Span<int> dst, Span<int> scratch)
        => Median(shape, z, src, radius, dst, scratch, default);

    /// <summary>Compute the neighborhood median for one XY plane using zero beyond the volume. Size inputs and typed scratch with MedianRequirementsFor.</summary>
    /// <param name="shape">Logical depth, height and width in pixels, including planes outside this call.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="src">Ordered borrowed XY planes covering the clipped input range. Each Z is global.</param>
    /// <param name="radius">Support in samples on either side of the center.</param>
    /// <param name="dst">Writable result, disjoint from the inputs and workspace.</param>
    /// <param name="scratch">Typed selection buffer. Use MedianRequirementsFor for the minimum or MedianPreferredScratchLength for the fast path.</param>
    /// <param name="planeWorkspace">Aligned bytes from PlaneWorkspaceBytes for the descriptor count. Omit only when the query returns zero.</param>
    public static void MedianPlaneInto(Shape3 shape, ulong z, ReadOnlySpan<Plane> src, uint radius,
        Span<int> dst, Span<int> scratch, Span<byte> planeWorkspace)
        => Median(shape, z, src, radius, dst, scratch, planeWorkspace);

    /// <summary>Compute the neighborhood median for one XY plane using zero beyond the volume. Size inputs and typed scratch with MedianRequirementsFor.</summary>
    /// <param name="shape">Logical depth, height and width in pixels, including planes outside this call.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="src">Ordered borrowed XY planes covering the clipped input range. Each Z is global.</param>
    /// <param name="radius">Support in samples on either side of the center.</param>
    /// <param name="dst">Writable result, disjoint from the inputs and workspace.</param>
    /// <param name="scratch">Typed selection buffer. Use MedianRequirementsFor for the minimum or MedianPreferredScratchLength for the fast path.</param>
    public static void MedianPlaneInto(Shape3 shape, ulong z, ReadOnlySpan<Plane> src, uint radius,
        Span<float> dst, Span<float> scratch)
        => Median(shape, z, src, radius, dst, scratch, default);

    /// <summary>Compute the neighborhood median for one XY plane using zero beyond the volume. Size inputs and typed scratch with MedianRequirementsFor.</summary>
    /// <param name="shape">Logical depth, height and width in pixels, including planes outside this call.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="src">Ordered borrowed XY planes covering the clipped input range. Each Z is global.</param>
    /// <param name="radius">Support in samples on either side of the center.</param>
    /// <param name="dst">Writable result, disjoint from the inputs and workspace.</param>
    /// <param name="scratch">Typed selection buffer. Use MedianRequirementsFor for the minimum or MedianPreferredScratchLength for the fast path.</param>
    /// <param name="planeWorkspace">Aligned bytes from PlaneWorkspaceBytes for the descriptor count. Omit only when the query returns zero.</param>
    public static void MedianPlaneInto(Shape3 shape, ulong z, ReadOnlySpan<Plane> src, uint radius,
        Span<float> dst, Span<float> scratch, Span<byte> planeWorkspace)
        => Median(shape, z, src, radius, dst, scratch, planeWorkspace);

    /// <summary>Compute the neighborhood median for one XY plane using zero beyond the volume. Size inputs and typed scratch with MedianRequirementsFor.</summary>
    /// <param name="shape">Logical depth, height and width in pixels, including planes outside this call.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="src">Ordered borrowed XY planes covering the clipped input range. Each Z is global.</param>
    /// <param name="radius">Support in samples on either side of the center.</param>
    /// <param name="dst">Writable result, disjoint from the inputs and workspace.</param>
    /// <param name="scratch">Typed selection buffer. Use MedianRequirementsFor for the minimum or MedianPreferredScratchLength for the fast path.</param>
    public static void MedianPlaneInto(Shape3 shape, ulong z, ReadOnlySpan<Plane> src, uint radius,
        Span<long> dst, Span<long> scratch)
        => Median(shape, z, src, radius, dst, scratch, default);

    /// <summary>Compute the neighborhood median for one XY plane using zero beyond the volume. Size inputs and typed scratch with MedianRequirementsFor.</summary>
    /// <param name="shape">Logical depth, height and width in pixels, including planes outside this call.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="src">Ordered borrowed XY planes covering the clipped input range. Each Z is global.</param>
    /// <param name="radius">Support in samples on either side of the center.</param>
    /// <param name="dst">Writable result, disjoint from the inputs and workspace.</param>
    /// <param name="scratch">Typed selection buffer. Use MedianRequirementsFor for the minimum or MedianPreferredScratchLength for the fast path.</param>
    /// <param name="planeWorkspace">Aligned bytes from PlaneWorkspaceBytes for the descriptor count. Omit only when the query returns zero.</param>
    public static void MedianPlaneInto(Shape3 shape, ulong z, ReadOnlySpan<Plane> src, uint radius,
        Span<long> dst, Span<long> scratch, Span<byte> planeWorkspace)
        => Median(shape, z, src, radius, dst, scratch, planeWorkspace);

    /// <summary>Compute the neighborhood median for one XY plane using zero beyond the volume. Size inputs and typed scratch with MedianRequirementsFor.</summary>
    /// <param name="shape">Logical depth, height and width in pixels, including planes outside this call.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="src">Ordered borrowed XY planes covering the clipped input range. Each Z is global.</param>
    /// <param name="radius">Support in samples on either side of the center.</param>
    /// <param name="dst">Writable result, disjoint from the inputs and workspace.</param>
    /// <param name="scratch">Typed selection buffer. Use MedianRequirementsFor for the minimum or MedianPreferredScratchLength for the fast path.</param>
    public static void MedianPlaneInto(Shape3 shape, ulong z, ReadOnlySpan<Plane> src, uint radius,
        Span<ulong> dst, Span<ulong> scratch)
        => Median(shape, z, src, radius, dst, scratch, default);

    /// <summary>Compute the neighborhood median for one XY plane using zero beyond the volume. Size inputs and typed scratch with MedianRequirementsFor.</summary>
    /// <param name="shape">Logical depth, height and width in pixels, including planes outside this call.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="src">Ordered borrowed XY planes covering the clipped input range. Each Z is global.</param>
    /// <param name="radius">Support in samples on either side of the center.</param>
    /// <param name="dst">Writable result, disjoint from the inputs and workspace.</param>
    /// <param name="scratch">Typed selection buffer. Use MedianRequirementsFor for the minimum or MedianPreferredScratchLength for the fast path.</param>
    /// <param name="planeWorkspace">Aligned bytes from PlaneWorkspaceBytes for the descriptor count. Omit only when the query returns zero.</param>
    public static void MedianPlaneInto(Shape3 shape, ulong z, ReadOnlySpan<Plane> src, uint radius,
        Span<ulong> dst, Span<ulong> scratch, Span<byte> planeWorkspace)
        => Median(shape, z, src, radius, dst, scratch, planeWorkspace);

    private static void Median<T>(Shape3 shape, ulong z, ReadOnlySpan<Plane> src, uint radius,
        Span<T> dst, Span<T> scratch, Span<byte> planeWorkspace) where T : unmanaged
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        Span<byte> extra = PlaneTable(src, planeWorkspace, dst, (ReadOnlySpan<T>)scratch);
        int n = src.Length;
        Span<PlaneDescriptor> table = extra.IsEmpty ? stackalloc PlaneDescriptor[n]
            : MemoryMarshal.Cast<byte, PlaneDescriptor>(extra[..(n * sizeof(PlaneDescriptor))]);
        Span<GCHandle> pins = extra.IsEmpty ? stackalloc GCHandle[n]
            : MemoryMarshal.Cast<byte, GCHandle>(extra[(n * sizeof(PlaneDescriptor))..]);
        int pinned = 0;
        fixed (PlaneDescriptor* descriptors = table)
        try
        {
            Pin(src, sizeof(T), descriptors, pins, ref pinned);
            var (d, h, w) = shape;
            ulong count = (ulong)src.Length, len = (ulong)dst.Length, work = (ulong)scratch.Length;
            fixed (T* output = dst, buf = scratch)
            {
                if (typeof(T) == typeof(byte))
                    Check(cp_v1_median_u8(d, h, w, z, descriptors, count, radius, (byte*)output, len, (byte*)buf, work));
                else if (typeof(T) == typeof(ushort))
                    Check(cp_v1_median_u16(d, h, w, z, descriptors, count, radius, (ushort*)output, len, (ushort*)buf, work));
                else if (typeof(T) == typeof(int))
                    Check(cp_v1_median_i32(d, h, w, z, descriptors, count, radius, (int*)output, len, (int*)buf, work));
                else if (typeof(T) == typeof(float))
                    Check(cp_v1_median_f32(d, h, w, z, descriptors, count, radius, (float*)output, len, (float*)buf, work));
                else if (typeof(T) == typeof(long))
                    Check(cp_v1_median_i64(d, h, w, z, descriptors, count, radius, (long*)output, len, (long*)buf, work));
                else if (typeof(T) == typeof(ulong))
                    Check(cp_v1_median_u64(d, h, w, z, descriptors, count, radius, (ulong*)output, len, (ulong*)buf, work));
                else
                    throw new NotSupportedException();
            }
        }
        finally
        {
            while (pinned > 0) pins[--pinned].Free();
            extra.Clear();
        }
    }
}
