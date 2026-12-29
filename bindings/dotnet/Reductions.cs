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

/// <summary>Borrowed histogram coordinates and counts. Keep both spans
/// unchanged during each synchronous call. Rust validates them on each use.</summary>
public readonly ref struct HistogramView
{
    internal readonly uint Kind;
    internal readonly long Origin;
    internal readonly double First, Step;
    internal readonly ReadOnlySpan<double> Keys;
    internal readonly ReadOnlySpan<ulong> Counts;

    private HistogramView(uint kind, long origin, double first, double step,
        ReadOnlySpan<double> keys, ReadOnlySpan<ulong> counts)
    {
        Kind = kind;
        Origin = origin;
        First = first;
        Step = step;
        Keys = keys;
        Counts = counts;
    }

    /// <summary>Describe a histogram with consecutive integer bin coordinates in the exact Double range ±2⁵³.</summary>
    /// <param name="first">Coordinate represented by the first count.</param>
    /// <param name="counts">Population of each histogram bin in coordinate order.</param>
    public static HistogramView Integer(long first, ReadOnlySpan<ulong> counts)
        => new(0, first, 0, 0, default, counts);

    /// <summary>Describe equally spaced histogram bins with finite, increasing coordinates first + i * step.</summary>
    /// <param name="first">Coordinate represented by the first count.</param>
    /// <param name="step">Positive spacing between successive bin coordinates.</param>
    /// <param name="counts">Population of each histogram bin in coordinate order.</param>
    public static HistogramView Uniform(double first, double step, ReadOnlySpan<ulong> counts)
        => new(1, 0, first, step, default, counts);

    /// <summary>Describe a histogram with one increasing, finite coordinate per count, including empty bins.</summary>
    /// <param name="keys">Increasing sparse sample coordinates corresponding to counts.</param>
    /// <param name="counts">Population of each histogram bin in coordinate order.</param>
    public static HistogramView Explicit(ReadOnlySpan<double> keys, ReadOnlySpan<ulong> counts)
        => new(2, 0, 0, 0, keys, counts);
}

public static unsafe partial class Native
{
    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_histogram_estimate(uint kind, long origin,
        double first, double step, double* keys, ulong nkeys, ulong* counts,
        ulong len, uint estimator, double q, double* dst);

    private static double Estimate(HistogramView h, uint estimator, double q = 0)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        double result;
        fixed (ulong* counts = h.Counts)
        fixed (double* keys = h.Keys)
        {
            int status = cp_v1_histogram_estimate(h.Kind, h.Origin, h.First, h.Step,
                keys, (ulong)h.Keys.Length, counts, (ulong)h.Counts.Length, estimator, q, &result);
            if (status == 4) throw new OverflowException("Histogram total, coordinate or estimate overflow.");
            Check(status);
        }
        return result;
    }

    /// <summary>Find Otsu’s intensity threshold at the midpoint of the first split that maximizes between-class variance.</summary>
    /// <param name="histogram">Bin coordinates and nonnegative populations. Include empty bins in coordinate order.</param>
    /// <returns>Midpoint between adjacent occupied coordinates, or the only occupied coordinate.</returns>
    /// <example>
    /// <code>
    /// ulong[] counts = { 3, 0, 3 };
    /// var histogram = HistogramView.Integer(-1, counts);
    /// double level = Native.OtsuThreshold(histogram); // 0
    /// double median = Native.Quantile(histogram, 0.5); // -1
    /// </code>
    /// </example>
    public static double OtsuThreshold(HistogramView histogram) => Estimate(histogram, 0);

    /// <summary>Find an intensity threshold that preserves the first three raw moments of the histogram.</summary>
    /// <param name="histogram">Bin coordinates and nonnegative populations. Include empty bins in coordinate order.</param>
    /// <returns>Threshold in bin coordinate units. A single occupied bin returns its coordinate.</returns>
    public static double MomentsThreshold(HistogramView histogram) => Estimate(histogram, 1);

    /// <summary>Find the histogram quantile by returning the first occupied coordinate whose cumulative count reaches max(1, ceil(q × total)).
    /// For q = 0.5 this selects the lower median.</summary>
    /// <param name="histogram">Bin coordinates and nonnegative populations. Include empty bins in coordinate order.</param>
    /// <param name="q">Fraction from zero to one. One half selects the lower median.</param>
    /// <returns>An occupied coordinate. Zero and one select the lowest and highest occupied bins.</returns>
    public static double Quantile(HistogramView histogram, double q) => Estimate(histogram, 2, q);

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
    /// <param name="earlier">Statistics for the earlier region.</param>
    /// <param name="later">Statistics for the following region.</param>
    public static Statistics Merge(Statistics earlier, Statistics later)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        Statistics result;
        Check(cp_v1_stats_merge(&earlier, &later, &result));
        return result;
    }

    /// <summary>Add partial bin counts into counts. Discard the accumulator after overflow.</summary>
    /// <param name="counts">Running histogram, updated in place. Discard after overflow.</param>
    /// <param name="partial">Counts of the next region in matching bins.</param>
    public static void MergeCounts(Span<ulong> counts, ReadOnlySpan<ulong> partial)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (ulong* a = counts, b = partial)
            Check(cp_v1_merge_counts(a, (ulong)counts.Length, b, (ulong)partial.Length));
    }

    /// <summary>Accumulate aligned XYZ samples into the running moment state.</summary>
    /// <param name="state">XYZ moment accumulator. Start with a zero-initialized value.</param>
    /// <param name="x">X components, one per vector.</param>
    /// <param name="y">Y components, one per vector.</param>
    /// <param name="z">Z components, one per vector.</param>
    public static void UpdateCovariance3(ref Moments3 state, ReadOnlySpan<float> x,
        ReadOnlySpan<float> y, ReadOnlySpan<float> z)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (Moments3* s = &state)
        fixed (float* a = x, b = y, c = z)
            Check(cp_v1_moments3_update(s, a, (ulong)x.Length, b, (ulong)y.Length, c, (ulong)z.Length));
    }

    /// <summary>Write population covariances in row-major XYZ order. Supply at least one observation.</summary>
    /// <param name="state">XYZ moment accumulator. Start with a zero-initialized value.</param>
    /// <param name="rows">Writable nine-element covariance matrix in row-major order.</param>
    public static void Covariance3Into(in Moments3 state, Span<double> rows)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (Moments3* s = &state)
        fixed (double* d = rows) Check(cp_v1_covariance3(s, d, (ulong)rows.Length));
    }
}
