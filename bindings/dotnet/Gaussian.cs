using System;
using System.Runtime.InteropServices;

namespace ChunkProcessing;

/// Plan once per axis before retaining windows or renting image buffers.
public readonly struct GaussianPass
{
    private readonly float[]? taps;
    public bool IsIdentity { get; }
    public int Radius { get; }
    public ReadOnlySpan<float> Taps => taps;

    internal GaussianPass(bool identity, int radius, float[]? taps)
        => (IsIdentity, Radius, this.taps) = (identity, radius, taps);
}

public static unsafe partial class Native
{
    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_plan_gaussian_axis(double sigma, byte hasWindow,
        uint windowSize, float* taps, ulong length, ulong* info);

    public static GaussianPass PlanGaussianAxis(double sigma, uint? windowSize = null)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        byte present = windowSize.HasValue ? (byte)1 : (byte)0;
        uint width = windowSize.GetValueOrDefault();
        ulong* info = stackalloc ulong[3];
        Check(cp_v1_plan_gaussian_axis(sigma, present, width, null, 0, info));
        if (info[0] != 0) return new GaussianPass(true, 0, null);

        var taps = new float[checked((int)info[2])];
        fixed (float* dst = taps)
            Check(cp_v1_plan_gaussian_axis(sigma, present, width, dst, (ulong)taps.Length, info));
        return new GaussianPass(false, checked((int)info[1]), taps);
    }
}
