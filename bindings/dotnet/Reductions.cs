using System;
using System.Runtime.InteropServices;

namespace ChunkProcessing;

public enum Projection { Identity = 0, Abs = 1, Square = 2, SqrtAbs = 3, LogAbs = 4 }

[StructLayout(LayoutKind.Sequential)]
public struct Statistics
{
    public ulong Count;
    public double Min, Max, Sum, Mean, Centered;
    public readonly double Variance => Count < 2 ? 0 : Centered / (Count - 1);
    public readonly double StdDev => Math.Sqrt(Variance);
}

[StructLayout(LayoutKind.Sequential)]
public struct Moments3
{
    public ulong Count;
    public double X, Y, Z, XX, XY, XZ, YY, YZ, ZZ;
}

public static unsafe partial class Native
{
    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_stats_f32(float* src, ulong n, Statistics* dst);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_stats_merge(Statistics* earlier, Statistics* later, Statistics* dst);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_merge_counts(ulong* counts, ulong len, ulong* partial, ulong n);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_projection_f32(float* src, ulong n, int op, float* sum, ulong len);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_moments3_update(Moments3* state, float* x, ulong nx,
        float* y, ulong ny, float* z, ulong nz);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_covariance3(Moments3* state, double* rows, ulong len);

    public static Statistics StatisticsOf(ReadOnlySpan<float> src)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        Statistics result;
        fixed (float* x = src) Check(cp_v1_stats_f32(x, (ulong)src.Length, &result));
        return result;
    }

    public static Statistics Merge(Statistics earlier, Statistics later)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        Statistics result;
        Check(cp_v1_stats_merge(&earlier, &later, &result));
        return result;
    }

    public static void MergeCounts(Span<ulong> counts, ReadOnlySpan<ulong> partial)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (ulong* a = counts, b = partial)
            Check(cp_v1_merge_counts(a, (ulong)counts.Length, b, (ulong)partial.Length));
    }

    public static void AccumulateProjection(ReadOnlySpan<float> plane, Projection op, Span<float> sum)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (float* x = plane, dst = sum)
            Check(cp_v1_projection_f32(x, (ulong)plane.Length, (int)op, dst, (ulong)sum.Length));
    }

    public static void UpdateCovariance3(ref Moments3 state, ReadOnlySpan<float> x,
        ReadOnlySpan<float> y, ReadOnlySpan<float> z)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (Moments3* s = &state)
        fixed (float* a = x, b = y, c = z)
            Check(cp_v1_moments3_update(s, a, (ulong)x.Length, b, (ulong)y.Length, c, (ulong)z.Length));
    }

    public static void Covariance3Into(in Moments3 state, Span<double> rows)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (Moments3* s = &state)
        fixed (double* d = rows) Check(cp_v1_covariance3(s, d, (ulong)rows.Length));
    }

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_histogram_u8(byte* src, ulong n, ulong* bins, ulong len);

    public static void HistogramInto(ReadOnlySpan<byte> src, Span<ulong> bins)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (byte* x = src)
        fixed (ulong* d = bins)
            Check(cp_v1_histogram_u8(x, (ulong)src.Length, d, (ulong)bins.Length));
    }

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_histogram_i8(sbyte* src, ulong n, ulong* bins, ulong len);

    public static void HistogramInto(ReadOnlySpan<sbyte> src, Span<ulong> bins)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (sbyte* x = src)
        fixed (ulong* d = bins)
            Check(cp_v1_histogram_i8(x, (ulong)src.Length, d, (ulong)bins.Length));
    }

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_histogram_u16(ushort* src, ulong n, ulong* bins, ulong len);

    public static void HistogramInto(ReadOnlySpan<ushort> src, Span<ulong> bins)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (ushort* x = src)
        fixed (ulong* d = bins)
            Check(cp_v1_histogram_u16(x, (ulong)src.Length, d, (ulong)bins.Length));
    }

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_histogram_i16(short* src, ulong n, ulong* bins, ulong len);

    public static void HistogramInto(ReadOnlySpan<short> src, Span<ulong> bins)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (short* x = src)
        fixed (ulong* d = bins)
            Check(cp_v1_histogram_i16(x, (ulong)src.Length, d, (ulong)bins.Length));
    }

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_accumulate_histogram_u8(byte* src, ulong n, ulong* bins, ulong len);

    public static void AccumulateHistogramInto(ReadOnlySpan<byte> src, Span<ulong> bins)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (byte* x = src)
        fixed (ulong* d = bins)
            Check(cp_v1_accumulate_histogram_u8(x, (ulong)src.Length, d, (ulong)bins.Length));
    }

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_accumulate_histogram_i8(sbyte* src, ulong n, ulong* bins, ulong len);

    public static void AccumulateHistogramInto(ReadOnlySpan<sbyte> src, Span<ulong> bins)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (sbyte* x = src)
        fixed (ulong* d = bins)
            Check(cp_v1_accumulate_histogram_i8(x, (ulong)src.Length, d, (ulong)bins.Length));
    }

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_accumulate_histogram_u16(ushort* src, ulong n, ulong* bins, ulong len);

    public static void AccumulateHistogramInto(ReadOnlySpan<ushort> src, Span<ulong> bins)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (ushort* x = src)
        fixed (ulong* d = bins)
            Check(cp_v1_accumulate_histogram_u16(x, (ulong)src.Length, d, (ulong)bins.Length));
    }

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_accumulate_histogram_i16(short* src, ulong n, ulong* bins, ulong len);

    public static void AccumulateHistogramInto(ReadOnlySpan<short> src, Span<ulong> bins)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (short* x = src)
        fixed (ulong* d = bins)
            Check(cp_v1_accumulate_histogram_i16(x, (ulong)src.Length, d, (ulong)bins.Length));
    }
}
