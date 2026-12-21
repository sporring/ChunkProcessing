using System;
using System.Runtime.InteropServices;

namespace ChunkProcessing;

/// <summary>Sample transformation before projection accumulation.</summary>
public enum Projection
{
    /// <summary>Accumulate the sample directly.</summary>
    Identity = 0,
    /// <summary>Absolute value.</summary>
    Abs = 1,
    /// <summary>Square of the sample.</summary>
    Square = 2,
    /// <summary>Square root of the absolute value.</summary>
    SqrtAbs = 3,
    /// <summary>Natural logarithm of one plus the absolute value.</summary>
    LogAbs = 4,
}

/// <summary>Mergeable scalar summary using a centered sum of squares.</summary>
[StructLayout(LayoutKind.Sequential)]
public struct Statistics
{
    /// <summary>Number of accumulated samples.</summary>
    public ulong Count;
    /// <summary>Smallest observed sample.</summary>
    public double Min;
    /// <summary>Largest observed sample.</summary>
    public double Max;
    /// <summary>Sum of the samples.</summary>
    public double Sum;
    /// <summary>Running arithmetic mean.</summary>
    public double Mean;
    /// <summary>Sum of squared deviations from the mean.</summary>
    public double Centered;
    /// <summary>Sample variance with denominator Count minus one, or zero below two samples.</summary>
    public readonly double Variance => Count < 2 ? 0 : Centered / (Count - 1);
    /// <summary>Square root of the sample variance.</summary>
    public readonly double StdDev => Math.Sqrt(Variance);
}

/// <summary>Running XYZ sums and symmetric products for covariance.</summary>
[StructLayout(LayoutKind.Sequential)]
public struct Moments3
{
    /// <summary>Number of accumulated samples.</summary>
    public ulong Count;
    /// <summary>Accumulated X component.</summary>
    public double X;
    /// <summary>Accumulated Y component.</summary>
    public double Y;
    /// <summary>Accumulated Z component.</summary>
    public double Z;
    /// <summary>Accumulated XX product.</summary>
    public double XX;
    /// <summary>Accumulated XY product.</summary>
    public double XY;
    /// <summary>Accumulated XZ product.</summary>
    public double XZ;
    /// <summary>Accumulated YY product.</summary>
    public double YY;
    /// <summary>Accumulated YZ product.</summary>
    public double YZ;
    /// <summary>Accumulated ZZ product.</summary>
    public double ZZ;
}

public static unsafe partial class Native
{
    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_stats_merge(Statistics* earlier, Statistics* later, Statistics* dst);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_merge_counts(ulong* counts, ulong len, ulong* partial, ulong n);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_moments3_update(Moments3* state, float* x, ulong nx,
        float* y, ulong ny, float* z, ulong nz);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_covariance3(Moments3* state, double* rows, ulong len);

    /// <summary>Combine two partial statistics in logical order.</summary>
    public static Statistics Merge(Statistics earlier, Statistics later)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        Statistics result;
        Check(cp_v1_stats_merge(&earlier, &later, &result));
        return result;
    }

    /// <summary>Add partial bin counts into counts. Discard the accumulator after overflow.</summary>
    public static void MergeCounts(Span<ulong> counts, ReadOnlySpan<ulong> partial)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (ulong* a = counts, b = partial)
            Check(cp_v1_merge_counts(a, (ulong)counts.Length, b, (ulong)partial.Length));
    }

    /// <summary>Accumulate aligned XYZ samples into the running moment state.</summary>
    public static void UpdateCovariance3(ref Moments3 state, ReadOnlySpan<float> x,
        ReadOnlySpan<float> y, ReadOnlySpan<float> z)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (Moments3* s = &state)
        fixed (float* a = x, b = y, c = z)
            Check(cp_v1_moments3_update(s, a, (ulong)x.Length, b, (ulong)y.Length, c, (ulong)z.Length));
    }

    /// <summary>Write the symmetric three-by-three covariance matrix in row-major order.</summary>
    public static void Covariance3Into(in Moments3 state, Span<double> rows)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (Moments3* s = &state)
        fixed (double* d = rows) Check(cp_v1_covariance3(s, d, (ulong)rows.Length));
    }

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_histogram_u8(byte* src, ulong n, ulong* bins, ulong len);

    /// <summary>Replace the entire dense histogram with counts for this input span.</summary>
    public static void HistogramInto(ReadOnlySpan<byte> src, Span<ulong> bins)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (byte* x = src)
        fixed (ulong* d = bins)
            Check(cp_v1_histogram_u8(x, (ulong)src.Length, d, (ulong)bins.Length));
    }

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_histogram_i8(sbyte* src, ulong n, ulong* bins, ulong len);

    /// <summary>Replace the entire dense histogram with counts for this input span.</summary>
    public static void HistogramInto(ReadOnlySpan<sbyte> src, Span<ulong> bins)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (sbyte* x = src)
        fixed (ulong* d = bins)
            Check(cp_v1_histogram_i8(x, (ulong)src.Length, d, (ulong)bins.Length));
    }

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_histogram_u16(ushort* src, ulong n, ulong* bins, ulong len);

    /// <summary>Replace the entire dense histogram with counts for this input span.</summary>
    public static void HistogramInto(ReadOnlySpan<ushort> src, Span<ulong> bins)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (ushort* x = src)
        fixed (ulong* d = bins)
            Check(cp_v1_histogram_u16(x, (ulong)src.Length, d, (ulong)bins.Length));
    }

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_histogram_i16(short* src, ulong n, ulong* bins, ulong len);

    /// <summary>Replace the entire dense histogram with counts for this input span.</summary>
    public static void HistogramInto(ReadOnlySpan<short> src, Span<ulong> bins)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (short* x = src)
        fixed (ulong* d = bins)
            Check(cp_v1_histogram_i16(x, (ulong)src.Length, d, (ulong)bins.Length));
    }

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_accumulate_histogram_u8(byte* src, ulong n, ulong* bins, ulong len);

    /// <summary>Add this span to an existing dense histogram. Start with zeroed bins.</summary>
    public static void AccumulateHistogramInto(ReadOnlySpan<byte> src, Span<ulong> bins)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (byte* x = src)
        fixed (ulong* d = bins)
            Check(cp_v1_accumulate_histogram_u8(x, (ulong)src.Length, d, (ulong)bins.Length));
    }

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_accumulate_histogram_i8(sbyte* src, ulong n, ulong* bins, ulong len);

    /// <summary>Add this span to an existing dense histogram. Start with zeroed bins.</summary>
    public static void AccumulateHistogramInto(ReadOnlySpan<sbyte> src, Span<ulong> bins)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (sbyte* x = src)
        fixed (ulong* d = bins)
            Check(cp_v1_accumulate_histogram_i8(x, (ulong)src.Length, d, (ulong)bins.Length));
    }

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_accumulate_histogram_u16(ushort* src, ulong n, ulong* bins, ulong len);

    /// <summary>Add this span to an existing dense histogram. Start with zeroed bins.</summary>
    public static void AccumulateHistogramInto(ReadOnlySpan<ushort> src, Span<ulong> bins)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (ushort* x = src)
        fixed (ulong* d = bins)
            Check(cp_v1_accumulate_histogram_u16(x, (ulong)src.Length, d, (ulong)bins.Length));
    }

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_accumulate_histogram_i16(short* src, ulong n, ulong* bins, ulong len);

    /// <summary>Add this span to an existing dense histogram. Start with zeroed bins.</summary>
    public static void AccumulateHistogramInto(ReadOnlySpan<short> src, Span<ulong> bins)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (short* x = src)
        fixed (ulong* d = bins)
            Check(cp_v1_accumulate_histogram_i16(x, (ulong)src.Length, d, (ulong)bins.Length));
    }
}
