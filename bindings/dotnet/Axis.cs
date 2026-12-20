using System;
using System.Runtime.InteropServices;

namespace ChunkProcessing;

public enum Axis { X = 0, Y = 1, Z = 2 }

public static unsafe partial class Native
{
    public const int MaxAxisTaps = int.MaxValue;

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_axis_range(ulong depth, ulong z, int axis, ulong count, ulong* pair);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_convolve_axis_f32(ulong depth, ulong height, ulong width, ulong z,
        PlaneDescriptor* planes, ulong count, int axis, float* taps, ulong n, float* dst, ulong len);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_convolve_axis_u16(ulong depth, ulong height, ulong width, ulong z,
        PlaneDescriptor* planes, ulong count, int axis, float* taps, ulong n, ushort* dst, ulong len);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_convolve_axis_u8(ulong depth, ulong height, ulong width, ulong z,
        PlaneDescriptor* planes, ulong count, int axis, float* taps, ulong n, byte* dst, ulong len);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_convolve_axis_i8(ulong depth, ulong height, ulong width, ulong z,
        PlaneDescriptor* planes, ulong count, int axis, float* taps, ulong n, sbyte* dst, ulong len);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_convolve_axis_i16(ulong depth, ulong height, ulong width, ulong z,
        PlaneDescriptor* planes, ulong count, int axis, float* taps, ulong n, short* dst, ulong len);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_convolve_axis_i32(ulong depth, ulong height, ulong width, ulong z,
        PlaneDescriptor* planes, ulong count, int axis, float* taps, ulong n, int* dst, ulong len);

    public static (ulong First, int Count) AxisInputRange(ulong depth, ulong z, Axis axis, int tapCount)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        if (tapCount < 1) throw new ArgumentOutOfRangeException(nameof(tapCount));
        ulong* pair = stackalloc ulong[2];
        Check(cp_v1_axis_range(depth, z, (int)axis, (ulong)tapCount, pair));
        return (pair[0], checked((int)pair[1]));
    }

    public static void ConvolveAxisPlaneInto(ulong depth, ulong height, ulong width, ulong z,
        ReadOnlySpan<Plane> planes, Axis axis, ReadOnlySpan<float> taps,
        Span<byte> output)
        => Convolve(depth, height, width, z, planes, 1, 1, 1, taps, output, default, axis);

    public static void ConvolveAxisPlaneInto(ulong depth, ulong height, ulong width, ulong z,
        ReadOnlySpan<Plane> planes, Axis axis, ReadOnlySpan<float> taps,
        Span<byte> output, Span<byte> planeWorkspace)
        => Convolve(depth, height, width, z, planes, 1, 1, 1, taps, output, planeWorkspace, axis);

    public static void ConvolveAxisPlaneInto(ulong depth, ulong height, ulong width, ulong z,
        ReadOnlySpan<Plane> planes, Axis axis, ReadOnlySpan<float> taps,
        Span<sbyte> output)
        => Convolve(depth, height, width, z, planes, 1, 1, 1, taps, output, default, axis);

    public static void ConvolveAxisPlaneInto(ulong depth, ulong height, ulong width, ulong z,
        ReadOnlySpan<Plane> planes, Axis axis, ReadOnlySpan<float> taps,
        Span<sbyte> output, Span<byte> planeWorkspace)
        => Convolve(depth, height, width, z, planes, 1, 1, 1, taps, output, planeWorkspace, axis);

    public static void ConvolveAxisPlaneInto(ulong depth, ulong height, ulong width, ulong z,
        ReadOnlySpan<Plane> planes, Axis axis, ReadOnlySpan<float> taps,
        Span<ushort> output)
        => Convolve(depth, height, width, z, planes, 1, 1, 1, taps, output, default, axis);

    public static void ConvolveAxisPlaneInto(ulong depth, ulong height, ulong width, ulong z,
        ReadOnlySpan<Plane> planes, Axis axis, ReadOnlySpan<float> taps,
        Span<ushort> output, Span<byte> planeWorkspace)
        => Convolve(depth, height, width, z, planes, 1, 1, 1, taps, output, planeWorkspace, axis);

    public static void ConvolveAxisPlaneInto(ulong depth, ulong height, ulong width, ulong z,
        ReadOnlySpan<Plane> planes, Axis axis, ReadOnlySpan<float> taps,
        Span<short> output)
        => Convolve(depth, height, width, z, planes, 1, 1, 1, taps, output, default, axis);

    public static void ConvolveAxisPlaneInto(ulong depth, ulong height, ulong width, ulong z,
        ReadOnlySpan<Plane> planes, Axis axis, ReadOnlySpan<float> taps,
        Span<short> output, Span<byte> planeWorkspace)
        => Convolve(depth, height, width, z, planes, 1, 1, 1, taps, output, planeWorkspace, axis);

    public static void ConvolveAxisPlaneInto(ulong depth, ulong height, ulong width, ulong z,
        ReadOnlySpan<Plane> planes, Axis axis, ReadOnlySpan<float> taps,
        Span<int> output)
        => Convolve(depth, height, width, z, planes, 1, 1, 1, taps, output, default, axis);

    public static void ConvolveAxisPlaneInto(ulong depth, ulong height, ulong width, ulong z,
        ReadOnlySpan<Plane> planes, Axis axis, ReadOnlySpan<float> taps,
        Span<int> output, Span<byte> planeWorkspace)
        => Convolve(depth, height, width, z, planes, 1, 1, 1, taps, output, planeWorkspace, axis);

    public static void ConvolveAxisPlaneInto(ulong depth, ulong height, ulong width, ulong z,
        ReadOnlySpan<Plane> planes, Axis axis, ReadOnlySpan<float> taps,
        Span<float> output)
        => Convolve(depth, height, width, z, planes, 1, 1, 1, taps, output, default, axis);

    public static void ConvolveAxisPlaneInto(ulong depth, ulong height, ulong width, ulong z,
        ReadOnlySpan<Plane> planes, Axis axis, ReadOnlySpan<float> taps,
        Span<float> output, Span<byte> planeWorkspace)
        => Convolve(depth, height, width, z, planes, 1, 1, 1, taps, output, planeWorkspace, axis);
}
