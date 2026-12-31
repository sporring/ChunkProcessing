using System;
using System.Runtime.InteropServices;

namespace ChunkProcessing;

/// <summary>Exterior used at physical X and Y edges. Supply real Z neighbors across partitions.</summary>
public enum PlaneBoundary
{
    /// <summary>Use zero outside the domain.</summary>
    Zero = 0,
    /// <summary>Repeat the closest edge sample.</summary>
    Replicate = 1,
    /// <summary>Reflect with the edge repeated.</summary>
    Reflect = 2,
    /// <summary>Reflect without repeating the edge.</summary>
    Mirror = 3,
    /// <summary>Repeat the image periodically.</summary>
    Periodic = 4,
    /// <summary>Use the supplied constant.</summary>
    Constant = 5,
}
/// <summary>Scale-normalized score from six symmetric Hessian components.</summary>
public enum HessianResponse
{
    /// <summary>Absolute Hessian determinant.</summary>
    Blob = 0,
    /// <summary>Product of the two smaller absolute eigenvalues divided by the stabilized largest.</summary>
    Tube = 1,
    /// <summary>Product of largest and smallest absolute eigenvalues divided by the stabilized middle.</summary>
    Sheet = 2,
}
/// <summary>Corner score from a symmetric structure tensor.</summary>
public enum TensorResponse
{
    /// <summary>Determinant minus k times the cubed trace.</summary>
    Harris = 0,
    /// <summary>Determinant divided by trace above the trace cutoff.</summary>
    Forstner = 1,
}

/// <summary>Group the Gaussian passes for initial smoothing and integration shared by the tensor components.</summary>
/// <param name="Initial">Smoothing pass applied before differentiation.</param>
/// <param name="Integration">Smoothing pass applied to each gradient product.</param>
public readonly record struct TensorKeypointPlan(GaussianPass Initial, GaussianPass Integration)
{
    /// <summary>Source planes required on each side, including gradient and local selection.</summary>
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

    /// <summary>Prepare the Gaussian smoothing pass for keypoint detection at a positive scale with radius ceil(3 sigma). Include additional support for selection.</summary>
    /// <param name="sigma">Gaussian standard deviation in sample units.</param>
    public static GaussianPass PlanKeypointGaussian(double sigma)
        => PlanGaussianAxis(sigma, TensorWidth(sigma));

    /// <summary>Prepare the initial and integration smoothing passes for structure tensor keypoints before retaining source planes.</summary>
    /// <param name="sigma">Gaussian standard deviation in sample units.</param>
    /// <param name="rho">Gaussian integration scale for gradient products in sample units.</param>
    public static TensorKeypointPlan PlanTensorKeypoints(double sigma, double rho)
    {
        uint initial = TensorWidth(sigma), integration = TensorWidth(rho);
        return new(PlanGaussianAxis(sigma, initial), PlanGaussianAxis(rho, integration));
    }

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_convolve_xy_f32(ulong height, ulong width, float* src, ulong n,
        int axis, float* taps, ulong nt, int boundary, float* dst, ulong len);

    /// <summary>Convolve along one axis with an odd number of Float32 taps. Integer stores round to nearest even and saturate.</summary>
    /// <remarks>Full XY plane only. For Z use the independent plane table overload.</remarks>
    /// <param name="shape">Plane height and width in pixels.</param>
    /// <param name="src">Active input samples in logical order, excluding pool capacity.</param>
    /// <param name="axis">Spatial axis along which to sample.</param>
    /// <param name="taps">Odd-length kernel reversed about its middle tap for convolution.</param>
    /// <param name="boundary">How to extend the image at a physical XY edge.</param>
    /// <param name="dst">Writable result, disjoint from the inputs and workspace.</param>
    /// <param name="cval">Finite sample for constant extension.</param>
    public static void ConvolveAxisPlaneInto(Shape2 shape, ReadOnlySpan<float> src, Axis axis,
        ReadOnlySpan<float> taps, PlaneBoundary boundary, Span<float> dst, float cval = 0)
    {
        if (boundary is not (PlaneBoundary.Zero or PlaneBoundary.Replicate))
        {
            if (axis is not (Axis.X or Axis.Y)) throw new ArgumentOutOfRangeException(nameof(axis));
            var edge = boundary switch {
                PlaneBoundary.Reflect => Boundary.Reflect,
                PlaneBoundary.Mirror => Boundary.Mirror,
                PlaneBoundary.Periodic => Boundary.Periodic,
                PlaneBoundary.Constant => Boundary.Constant,
                _ => throw new ArgumentOutOfRangeException(nameof(boundary))
            };
            ConvolveAxisInto<float, float>(new Shape3(1, shape.Height, shape.Width), src, axis, taps, dst, edge, cval);
            return;
        }
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (float* s = src, t = taps, d = dst)
            Check(cp_v1_convolve_xy_f32(shape.Height, shape.Width, s, (ulong)src.Length,
                (int)axis, t, (ulong)taps.Length, (int)boundary, d, (ulong)dst.Length));
    }

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_tensor_response3_f32(float* xx, ulong nxx, float* xy, ulong nxy,
        float* xz, ulong nxz, float* yy, ulong nyy, float* yz, ulong nyz, float* zz, ulong nzz,
        int kind, float k, float* dst, ulong len);

    /// <summary>Write Harris or Förstner responses without eigendecomposition. Only Harris uses k.</summary>
    /// <param name="xx">Borrowed XX component, one entry per symmetric matrix.</param>
    /// <param name="xy">Borrowed XY component, one entry per symmetric matrix.</param>
    /// <param name="xz">Borrowed XZ component, one entry per symmetric matrix.</param>
    /// <param name="yy">Borrowed YY component, one entry per symmetric matrix.</param>
    /// <param name="yz">Borrowed YZ component, one entry per symmetric matrix.</param>
    /// <param name="zz">Borrowed ZZ component, one entry per symmetric matrix.</param>
    /// <param name="kind">Response formula to evaluate for each symmetric matrix.</param>
    /// <param name="k">Harris trace penalty coefficient. Ignored for Förstner.</param>
    /// <param name="dst">Writable result, disjoint from the inputs and workspace.</param>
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
    private static extern int cp_v1_hessian_response3_f32(float* xx, ulong nxx, float* xy, ulong nxy,
        float* xz, ulong nxz, float* yy, ulong nyy, float* yz, ulong nyz, float* zz, ulong nzz,
        int kind, double sigma, float* dst, ulong len);

    /// <summary>Write a blob, tube or sheet score multiplied by sigma to the sixth power.</summary>
    /// <param name="xx">Borrowed XX component, one entry per symmetric matrix.</param>
    /// <param name="xy">Borrowed XY component, one entry per symmetric matrix.</param>
    /// <param name="xz">Borrowed XZ component, one entry per symmetric matrix.</param>
    /// <param name="yy">Borrowed YY component, one entry per symmetric matrix.</param>
    /// <param name="yz">Borrowed YZ component, one entry per symmetric matrix.</param>
    /// <param name="zz">Borrowed ZZ component, one entry per symmetric matrix.</param>
    /// <param name="kind">Response formula to evaluate for each symmetric matrix.</param>
    /// <param name="sigma">Detector scale used for sixth-power response normalization.</param>
    /// <param name="dst">Writable result, disjoint from the inputs and workspace.</param>
    public static void HessianResponse3Into(ReadOnlySpan<float> xx, ReadOnlySpan<float> xy,
        ReadOnlySpan<float> xz, ReadOnlySpan<float> yy, ReadOnlySpan<float> yz,
        ReadOnlySpan<float> zz, HessianResponse kind, double sigma, Span<float> dst)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (float* a = xx, b = xy, c = xz, d = yy, e = yz, f = zz, output = dst)
            Check(cp_v1_hessian_response3_f32(a, (ulong)xx.Length, b, (ulong)xy.Length,
                c, (ulong)xz.Length, d, (ulong)yy.Length, e, (ulong)yz.Length,
                f, (ulong)zz.Length, (int)kind, sigma, output, (ulong)dst.Length));
    }

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_strict_maxima_plane_f32(ulong height, ulong width, float* previous,
        ulong np, float* center, ulong nc, float* next, ulong nn, double threshold,
        int* indices, ulong capacity, ulong* count);

    /// <summary>Return the number of strict 26-neighbor maxima meeting the threshold. Only the returned prefix of indices is written.</summary>
    /// <returns>Count of increasing row-major offsets. Reserve max(0, height − 2) times max(0, width − 2) entries.</returns>
    /// <param name="shape">Plane height and width in pixels.</param>
    /// <param name="previous">Response plane immediately before the center in Z.</param>
    /// <param name="center">Response plane to scan, excluding its outermost XY border.</param>
    /// <param name="next">Response plane immediately after the center in Z.</param>
    /// <param name="threshold">Minimum eligible response. Equal neighboring values disqualify a peak.</param>
    /// <param name="indices">Writable linear XY offsets. Read only the returned prefix.</param>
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

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_strict_scale_extrema_plane_f32(ulong height, ulong width,
        PlaneDescriptor* src, ulong n, byte mask, double contrast, int* indices, ulong capacity, ulong* count);

    /// <summary>Select strict signed minima and maxima from differenced planes. Return the number of XY offsets written.</summary>
    /// <remarks>Each scale supplies three matching Z planes. Omit lower only at the first scale or upper only at the last. Consume the returned prefix before reuse.</remarks>
    /// <returns>Count of increasing row-major offsets. Reserve max(0, height − 2) times max(0, width − 2) entries.</returns>
    /// <param name="shape">Plane height and width in pixels.</param>
    /// <param name="lower">Previous scale, three consecutive Z planes. Empty at the first scale.</param>
    /// <param name="current">Three Z planes at the scale being tested.</param>
    /// <param name="upper">Next scale, three consecutive Z planes. Empty at the last scale.</param>
    /// <param name="contrast">Minimum absolute response for a candidate extremum.</param>
    /// <param name="indices">Writable linear XY offsets. Read only the returned prefix.</param>
    public static int StrictScaleExtremaPlaneInto(Shape2 shape, ReadOnlySpan<Plane> lower,
        ReadOnlySpan<Plane> current, ReadOnlySpan<Plane> upper, double contrast, Span<int> indices)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        if (current.Length != 3 || lower.Length is not (0 or 3) || upper.Length is not (0 or 3)
            || (lower.IsEmpty && upper.IsEmpty))
            throw new ArgumentException("Expected two or three complete scale triples.");
        byte mask = (byte)((lower.IsEmpty ? 0 : 1) | (upper.IsEmpty ? 0 : 2));
        PlaneDescriptor* table = stackalloc PlaneDescriptor[9];
        Span<GCHandle> pins = stackalloc GCHandle[9];
        int pinned = 0;
        try
        {
            Pin(lower, sizeof(float), table, pins, ref pinned);
            Pin(current, sizeof(float), table + pinned, pins[pinned..], ref pinned);
            Pin(upper, sizeof(float), table + pinned, pins[pinned..], ref pinned);
            ulong count;
            fixed (int* output = indices)
                Check(cp_v1_strict_scale_extrema_plane_f32(shape.Height, shape.Width, table,
                    (ulong)pinned, mask, contrast, output, (ulong)indices.Length, &count));
            return checked((int)count);
        }
        finally
        {
            while (pinned > 0) pins[--pinned].Free();
        }
    }
}
