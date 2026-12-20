using System;
using System.Runtime.InteropServices;

namespace ChunkProcessing;

public enum PlaneBoundary { Zero = 0, Replicate = 1 }
public enum TensorResponse { Harris = 0, Forstner = 1 }

public readonly record struct TensorKeypointPlan(GaussianPass Initial, GaussianPass Integration)
{
    // One plane each for the gradient and strict spatial selection.
    public int SourceRadius => checked(Initial.Radius + Integration.Radius + 2);
}

public static unsafe partial class Native
{
    private static uint TensorWidth(double scale)
    {
        double radius = Math.Ceiling(3 * scale);
        if (!(radius > 0 && radius <= (Array.MaxLength - 1) / 2))
            throw new ArgumentOutOfRangeException(nameof(scale));
        return 2 * (uint)radius + 1;
    }

    /// Plan both positive scales before acquiring the first source window.
    public static TensorKeypointPlan PlanTensorKeypoints(double sigma, double rho)
    {
        uint initial = TensorWidth(sigma), integration = TensorWidth(rho);
        return new(PlanGaussianAxis(sigma, initial), PlanGaussianAxis(rho, integration));
    }

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_convolve_xy_f32(ulong height, ulong width, float* src, ulong n,
        int axis, float* taps, ulong nt, int boundary, float* dst, ulong len);

    /// Full XY plane only. For Z use the independent plane table overload.
    public static void ConvolveAxisPlaneInto(Shape2 shape, ReadOnlySpan<float> src, Axis axis,
        ReadOnlySpan<float> taps, PlaneBoundary boundary, Span<float> dst)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (float* s = src, t = taps, d = dst)
            Check(cp_v1_convolve_xy_f32(shape.Height, shape.Width, s, (ulong)src.Length,
                (int)axis, t, (ulong)taps.Length, (int)boundary, d, (ulong)dst.Length));
    }

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_tensor_response3_f32(float* xx, ulong nxx, float* xy, ulong nxy,
        float* xz, ulong nxz, float* yy, ulong nyy, float* yz, ulong nyz, float* zz, ulong nzz,
        int kind, float k, float* dst, ulong len);

    public static void TensorResponse3Into(ReadOnlySpan<float> xx, ReadOnlySpan<float> xy,
        ReadOnlySpan<float> xz, ReadOnlySpan<float> yy, ReadOnlySpan<float> yz,
        ReadOnlySpan<float> zz, TensorResponse kind, float k, Span<float> dst)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (float* a = xx, b = xy, c = xz, d = yy, e = yz, f = zz, output = dst)
            Check(cp_v1_tensor_response3_f32(a, (ulong)xx.Length, b, (ulong)xy.Length,
                c, (ulong)xz.Length, d, (ulong)yy.Length, e, (ulong)yz.Length,
                f, (ulong)zz.Length, (int)kind, k, output, (ulong)dst.Length));
    }

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_strict_maxima_plane_f32(ulong height, ulong width, float* previous,
        ulong np, float* center, ulong nc, float* next, ulong nn, double threshold,
        int* indices, ulong capacity, ulong* count);

    /// Supply at least (height-2)*(width-2) offsets, clamping each extent at zero.
    public static int StrictMaximaPlaneInto(Shape2 shape, ReadOnlySpan<float> previous,
        ReadOnlySpan<float> center, ReadOnlySpan<float> next, double threshold, Span<int> indices)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        ulong count;
        fixed (float* a = previous, b = center, c = next)
        fixed (int* output = indices)
            Check(cp_v1_strict_maxima_plane_f32(shape.Height, shape.Width,
                a, (ulong)previous.Length, b, (ulong)center.Length, c, (ulong)next.Length,
                threshold, output, (ulong)indices.Length, &count));
        return checked((int)count);
    }
}
