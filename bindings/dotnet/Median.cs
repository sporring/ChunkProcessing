using System;
using System.Runtime.InteropServices;

namespace ChunkProcessing;

public readonly record struct Shape3(ulong Depth, ulong Height, ulong Width);

public static unsafe partial class Native
{
    public const uint MaxMedianRadius = 31;

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_median_requirements(ulong depth, ulong z, uint radius, ulong* triple);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_median_requirements_for(ulong depth, ulong height, ulong width,
        ulong z, uint radius, ulong* triple);

    public static (ulong First, int Count, int ScratchLength) MedianRequirementsFor(Shape3 shape,
        ulong z, uint radius)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        ulong* triple = stackalloc ulong[3];
        Check(cp_v1_median_requirements_for(shape.Depth, shape.Height, shape.Width, z, radius, triple));
        return (triple[0], checked((int)triple[1]), checked((int)triple[2]));
    }

    // Conservative cube size when the in-plane dimensions are unknown.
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

    public static void MedianPlaneInto(Shape3 shape, ulong z, ReadOnlySpan<Plane> src, uint radius,
        Span<byte> dst, Span<byte> scratch) => Median(shape, z, src, radius, dst, scratch);

    public static void MedianPlaneInto(Shape3 shape, ulong z, ReadOnlySpan<Plane> src, uint radius,
        Span<ushort> dst, Span<ushort> scratch) => Median(shape, z, src, radius, dst, scratch);

    public static void MedianPlaneInto(Shape3 shape, ulong z, ReadOnlySpan<Plane> src, uint radius,
        Span<int> dst, Span<int> scratch) => Median(shape, z, src, radius, dst, scratch);

    public static void MedianPlaneInto(Shape3 shape, ulong z, ReadOnlySpan<Plane> src, uint radius,
        Span<float> dst, Span<float> scratch) => Median(shape, z, src, radius, dst, scratch);

    private static void Median<T>(Shape3 shape, ulong z, ReadOnlySpan<Plane> src, uint radius,
        Span<T> dst, Span<T> scratch) where T : unmanaged
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        if (radius > MaxMedianRadius) throw new ArgumentOutOfRangeException(nameof(radius));
        if (src.IsEmpty || src.Length > 2 * radius + 1) throw new ArgumentOutOfRangeException(nameof(src));
        PlaneDescriptor* table = stackalloc PlaneDescriptor[src.Length];
        Span<GCHandle> pins = stackalloc GCHandle[src.Length];
        int pinned = 0;
        try
        {
            Pin(src, sizeof(T), table, pins, ref pinned);
            var (d, h, w) = shape;
            ulong count = (ulong)src.Length, len = (ulong)dst.Length, work = (ulong)scratch.Length;
            fixed (T* output = dst, buf = scratch)
            {
                if (typeof(T) == typeof(byte))
                    Check(cp_v1_median_u8(d, h, w, z, table, count, radius, (byte*)output, len, (byte*)buf, work));
                else if (typeof(T) == typeof(ushort))
                    Check(cp_v1_median_u16(d, h, w, z, table, count, radius, (ushort*)output, len, (ushort*)buf, work));
                else if (typeof(T) == typeof(int))
                    Check(cp_v1_median_i32(d, h, w, z, table, count, radius, (int*)output, len, (int*)buf, work));
                else if (typeof(T) == typeof(float))
                    Check(cp_v1_median_f32(d, h, w, z, table, count, radius, (float*)output, len, (float*)buf, work));
                else
                    throw new NotSupportedException();
            }
        }
        finally
        {
            while (pinned > 0) pins[--pinned].Free();
        }
    }
}
