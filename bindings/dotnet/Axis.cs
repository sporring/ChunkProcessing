using System;
using System.Runtime.InteropServices;

namespace ChunkProcessing;

/// <summary>Spatial coordinate of the one-dimensional kernel.</summary>
public enum Axis
{
    /// <summary>Horizontal coordinate.</summary>
    X = 0,
    /// <summary>Row coordinate.</summary>
    Y = 1,
    /// <summary>Plane coordinate.</summary>
    Z = 2,
}

public static unsafe partial class Native
{
    /// <summary>Upper bound on tap count. Actual storage must be addressable.</summary>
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

    /// <summary>Get the first global Z and plane count needed for an odd kernel on the chosen axis.</summary>
    /// <param name="depth">Number of XY planes in the complete stack.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="axis">Spatial axis along which to sample.</param>
    /// <param name="tapCount">Positive odd number of kernel coefficients.</param>
    public static (ulong First, int Count) AxisInputRange(ulong depth, ulong z, Axis axis, int tapCount)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        if (tapCount < 1) throw new ArgumentOutOfRangeException(nameof(tapCount));
        ulong* pair = stackalloc ulong[2];
        Check(cp_v1_axis_range(depth, z, (int)axis, (ulong)tapCount, pair));
        return (pair[0], checked((int)pair[1]));
    }

    /// <summary>Correlate along one axis using odd Float32 taps in stored order. Integer stores round to nearest even and saturate.</summary>
    /// <param name="depth">Number of XY planes in the complete stack.</param>
    /// <param name="height">Number of rows per plane.</param>
    /// <param name="width">Logical pixels per row, excluding padding.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="planes">Ordered borrowed XY planes covering the clipped input range. Each Z is global.</param>
    /// <param name="axis">Spatial axis along which to sample.</param>
    /// <param name="taps">Odd-length weights, in sampling order with the center at the middle tap.</param>
    /// <param name="output">Writable result for the active samples.</param>
    public static void ConvolveAxisPlaneInto(ulong depth, ulong height, ulong width, ulong z,
        ReadOnlySpan<Plane> planes, Axis axis, ReadOnlySpan<float> taps,
        Span<byte> output)
        => Convolve(depth, height, width, z, planes, 1, 1, 1, taps, output, default, axis);

    /// <summary>Correlate along one axis using odd Float32 taps in stored order. Integer stores round to nearest even and saturate.</summary>
    /// <param name="depth">Number of XY planes in the complete stack.</param>
    /// <param name="height">Number of rows per plane.</param>
    /// <param name="width">Logical pixels per row, excluding padding.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="planes">Ordered borrowed XY planes covering the clipped input range. Each Z is global.</param>
    /// <param name="axis">Spatial axis along which to sample.</param>
    /// <param name="taps">Odd-length weights, in sampling order with the center at the middle tap.</param>
    /// <param name="output">Writable result for the active samples.</param>
    /// <param name="planeWorkspace">Aligned bytes from PlaneWorkspaceBytes for the descriptor count. Omit only when the query returns zero.</param>
    public static void ConvolveAxisPlaneInto(ulong depth, ulong height, ulong width, ulong z,
        ReadOnlySpan<Plane> planes, Axis axis, ReadOnlySpan<float> taps,
        Span<byte> output, Span<byte> planeWorkspace)
        => Convolve(depth, height, width, z, planes, 1, 1, 1, taps, output, planeWorkspace, axis);

    /// <summary>Correlate along one axis using odd Float32 taps in stored order. Integer stores round to nearest even and saturate.</summary>
    /// <param name="depth">Number of XY planes in the complete stack.</param>
    /// <param name="height">Number of rows per plane.</param>
    /// <param name="width">Logical pixels per row, excluding padding.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="planes">Ordered borrowed XY planes covering the clipped input range. Each Z is global.</param>
    /// <param name="axis">Spatial axis along which to sample.</param>
    /// <param name="taps">Odd-length weights, in sampling order with the center at the middle tap.</param>
    /// <param name="output">Writable result for the active samples.</param>
    public static void ConvolveAxisPlaneInto(ulong depth, ulong height, ulong width, ulong z,
        ReadOnlySpan<Plane> planes, Axis axis, ReadOnlySpan<float> taps,
        Span<sbyte> output)
        => Convolve(depth, height, width, z, planes, 1, 1, 1, taps, output, default, axis);

    /// <summary>Correlate along one axis using odd Float32 taps in stored order. Integer stores round to nearest even and saturate.</summary>
    /// <param name="depth">Number of XY planes in the complete stack.</param>
    /// <param name="height">Number of rows per plane.</param>
    /// <param name="width">Logical pixels per row, excluding padding.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="planes">Ordered borrowed XY planes covering the clipped input range. Each Z is global.</param>
    /// <param name="axis">Spatial axis along which to sample.</param>
    /// <param name="taps">Odd-length weights, in sampling order with the center at the middle tap.</param>
    /// <param name="output">Writable result for the active samples.</param>
    /// <param name="planeWorkspace">Aligned bytes from PlaneWorkspaceBytes for the descriptor count. Omit only when the query returns zero.</param>
    public static void ConvolveAxisPlaneInto(ulong depth, ulong height, ulong width, ulong z,
        ReadOnlySpan<Plane> planes, Axis axis, ReadOnlySpan<float> taps,
        Span<sbyte> output, Span<byte> planeWorkspace)
        => Convolve(depth, height, width, z, planes, 1, 1, 1, taps, output, planeWorkspace, axis);

    /// <summary>Correlate along one axis using odd Float32 taps in stored order. Integer stores round to nearest even and saturate.</summary>
    /// <param name="depth">Number of XY planes in the complete stack.</param>
    /// <param name="height">Number of rows per plane.</param>
    /// <param name="width">Logical pixels per row, excluding padding.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="planes">Ordered borrowed XY planes covering the clipped input range. Each Z is global.</param>
    /// <param name="axis">Spatial axis along which to sample.</param>
    /// <param name="taps">Odd-length weights, in sampling order with the center at the middle tap.</param>
    /// <param name="output">Writable result for the active samples.</param>
    public static void ConvolveAxisPlaneInto(ulong depth, ulong height, ulong width, ulong z,
        ReadOnlySpan<Plane> planes, Axis axis, ReadOnlySpan<float> taps,
        Span<ushort> output)
        => Convolve(depth, height, width, z, planes, 1, 1, 1, taps, output, default, axis);

    /// <summary>Correlate along one axis using odd Float32 taps in stored order. Integer stores round to nearest even and saturate.</summary>
    /// <param name="depth">Number of XY planes in the complete stack.</param>
    /// <param name="height">Number of rows per plane.</param>
    /// <param name="width">Logical pixels per row, excluding padding.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="planes">Ordered borrowed XY planes covering the clipped input range. Each Z is global.</param>
    /// <param name="axis">Spatial axis along which to sample.</param>
    /// <param name="taps">Odd-length weights, in sampling order with the center at the middle tap.</param>
    /// <param name="output">Writable result for the active samples.</param>
    /// <param name="planeWorkspace">Aligned bytes from PlaneWorkspaceBytes for the descriptor count. Omit only when the query returns zero.</param>
    public static void ConvolveAxisPlaneInto(ulong depth, ulong height, ulong width, ulong z,
        ReadOnlySpan<Plane> planes, Axis axis, ReadOnlySpan<float> taps,
        Span<ushort> output, Span<byte> planeWorkspace)
        => Convolve(depth, height, width, z, planes, 1, 1, 1, taps, output, planeWorkspace, axis);

    /// <summary>Correlate along one axis using odd Float32 taps in stored order. Integer stores round to nearest even and saturate.</summary>
    /// <param name="depth">Number of XY planes in the complete stack.</param>
    /// <param name="height">Number of rows per plane.</param>
    /// <param name="width">Logical pixels per row, excluding padding.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="planes">Ordered borrowed XY planes covering the clipped input range. Each Z is global.</param>
    /// <param name="axis">Spatial axis along which to sample.</param>
    /// <param name="taps">Odd-length weights, in sampling order with the center at the middle tap.</param>
    /// <param name="output">Writable result for the active samples.</param>
    public static void ConvolveAxisPlaneInto(ulong depth, ulong height, ulong width, ulong z,
        ReadOnlySpan<Plane> planes, Axis axis, ReadOnlySpan<float> taps,
        Span<short> output)
        => Convolve(depth, height, width, z, planes, 1, 1, 1, taps, output, default, axis);

    /// <summary>Correlate along one axis using odd Float32 taps in stored order. Integer stores round to nearest even and saturate.</summary>
    /// <param name="depth">Number of XY planes in the complete stack.</param>
    /// <param name="height">Number of rows per plane.</param>
    /// <param name="width">Logical pixels per row, excluding padding.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="planes">Ordered borrowed XY planes covering the clipped input range. Each Z is global.</param>
    /// <param name="axis">Spatial axis along which to sample.</param>
    /// <param name="taps">Odd-length weights, in sampling order with the center at the middle tap.</param>
    /// <param name="output">Writable result for the active samples.</param>
    /// <param name="planeWorkspace">Aligned bytes from PlaneWorkspaceBytes for the descriptor count. Omit only when the query returns zero.</param>
    public static void ConvolveAxisPlaneInto(ulong depth, ulong height, ulong width, ulong z,
        ReadOnlySpan<Plane> planes, Axis axis, ReadOnlySpan<float> taps,
        Span<short> output, Span<byte> planeWorkspace)
        => Convolve(depth, height, width, z, planes, 1, 1, 1, taps, output, planeWorkspace, axis);

    /// <summary>Correlate along one axis using odd Float32 taps in stored order. Accumulate in Float64. Integer stores round to nearest even and saturate.</summary>
    /// <param name="depth">Number of XY planes in the complete stack.</param>
    /// <param name="height">Number of rows per plane.</param>
    /// <param name="width">Logical pixels per row, excluding padding.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="planes">Ordered borrowed XY planes covering the clipped input range. Each Z is global.</param>
    /// <param name="axis">Spatial axis along which to sample.</param>
    /// <param name="taps">Odd-length weights, in sampling order with the center at the middle tap.</param>
    /// <param name="output">Writable result for the active samples.</param>
    public static void ConvolveAxisPlaneInto(ulong depth, ulong height, ulong width, ulong z,
        ReadOnlySpan<Plane> planes, Axis axis, ReadOnlySpan<float> taps,
        Span<int> output)
        => Convolve(depth, height, width, z, planes, 1, 1, 1, taps, output, default, axis);

    /// <summary>Correlate along one axis using odd Float32 taps in stored order. Accumulate in Float64. Integer stores round to nearest even and saturate.</summary>
    /// <param name="depth">Number of XY planes in the complete stack.</param>
    /// <param name="height">Number of rows per plane.</param>
    /// <param name="width">Logical pixels per row, excluding padding.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="planes">Ordered borrowed XY planes covering the clipped input range. Each Z is global.</param>
    /// <param name="axis">Spatial axis along which to sample.</param>
    /// <param name="taps">Odd-length weights, in sampling order with the center at the middle tap.</param>
    /// <param name="output">Writable result for the active samples.</param>
    /// <param name="planeWorkspace">Aligned bytes from PlaneWorkspaceBytes for the descriptor count. Omit only when the query returns zero.</param>
    public static void ConvolveAxisPlaneInto(ulong depth, ulong height, ulong width, ulong z,
        ReadOnlySpan<Plane> planes, Axis axis, ReadOnlySpan<float> taps,
        Span<int> output, Span<byte> planeWorkspace)
        => Convolve(depth, height, width, z, planes, 1, 1, 1, taps, output, planeWorkspace, axis);

    /// <summary>Correlate along one axis using odd Float32 taps in stored order. Integer stores round to nearest even and saturate.</summary>
    /// <param name="depth">Number of XY planes in the complete stack.</param>
    /// <param name="height">Number of rows per plane.</param>
    /// <param name="width">Logical pixels per row, excluding padding.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="planes">Ordered borrowed XY planes covering the clipped input range. Each Z is global.</param>
    /// <param name="axis">Spatial axis along which to sample.</param>
    /// <param name="taps">Odd-length weights, in sampling order with the center at the middle tap.</param>
    /// <param name="output">Writable result for the active samples.</param>
    public static void ConvolveAxisPlaneInto(ulong depth, ulong height, ulong width, ulong z,
        ReadOnlySpan<Plane> planes, Axis axis, ReadOnlySpan<float> taps,
        Span<float> output)
        => Convolve(depth, height, width, z, planes, 1, 1, 1, taps, output, default, axis);

    /// <summary>Correlate along one axis using odd Float32 taps in stored order. Integer stores round to nearest even and saturate.</summary>
    /// <param name="depth">Number of XY planes in the complete stack.</param>
    /// <param name="height">Number of rows per plane.</param>
    /// <param name="width">Logical pixels per row, excluding padding.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="planes">Ordered borrowed XY planes covering the clipped input range. Each Z is global.</param>
    /// <param name="axis">Spatial axis along which to sample.</param>
    /// <param name="taps">Odd-length weights, in sampling order with the center at the middle tap.</param>
    /// <param name="output">Writable result for the active samples.</param>
    /// <param name="planeWorkspace">Aligned bytes from PlaneWorkspaceBytes for the descriptor count. Omit only when the query returns zero.</param>
    public static void ConvolveAxisPlaneInto(ulong depth, ulong height, ulong width, ulong z,
        ReadOnlySpan<Plane> planes, Axis axis, ReadOnlySpan<float> taps,
        Span<float> output, Span<byte> planeWorkspace)
        => Convolve(depth, height, width, z, planes, 1, 1, 1, taps, output, planeWorkspace, axis);
}
