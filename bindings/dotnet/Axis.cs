using System;
using System.Runtime.InteropServices;

namespace ChunkProcessing;

public enum Axis { X = 0, Y = 1, Z = 2 }

public static unsafe partial class Native
{
    public const int MaxAxisTaps = 63;

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_axis_range(ulong depth, ulong z, int axis, ulong count, ulong* pair);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_convolve_axis_f32(ulong depth, ulong height, ulong width, ulong z,
        PlaneDescriptor* planes, ulong count, int axis, float* taps, ulong n, float* dst, ulong len);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_convolve_axis_u16(ulong depth, ulong height, ulong width, ulong z,
        PlaneDescriptor* planes, ulong count, int axis, float* taps, ulong n, ushort* dst, ulong len);

    public static (ulong First, int Count) AxisInputRange(ulong depth, ulong z, Axis axis, int tapCount)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        if (tapCount is < 1 or > MaxAxisTaps) throw new ArgumentOutOfRangeException(nameof(tapCount));
        ulong* pair = stackalloc ulong[2];
        Check(cp_v1_axis_range(depth, z, (int)axis, (ulong)tapCount, pair));
        return (pair[0], checked((int)pair[1]));
    }

    public static void ConvolveAxisPlaneInto(ulong depth, ulong height, ulong width, ulong z,
        ReadOnlySpan<Plane> planes, Axis axis, ReadOnlySpan<float> taps, Span<float> output)
        => Convolve(depth, height, width, z, planes, 1, 1, 1, taps, output, axis);

    public static void ConvolveAxisPlaneInto(ulong depth, ulong height, ulong width, ulong z,
        ReadOnlySpan<Plane> planes, Axis axis, ReadOnlySpan<float> taps, Span<ushort> output)
        => Convolve(depth, height, width, z, planes, 1, 1, 1, taps, output, axis);
}
