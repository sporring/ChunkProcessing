using System;
using System.Runtime.InteropServices;

namespace ChunkProcessing;

/// <summary>A stationary point in a plane, with descending curvature eigenvalues.</summary>
/// <param name="Position">Subpixel XY coordinates.</param>
/// <param name="Largest">Larger Hessian eigenvalue.</param>
/// <param name="Smallest">Smaller Hessian eigenvalue.</param>
/// <param name="Kind">Local curvature classification.</param>
[StructLayout(LayoutKind.Sequential)]
public readonly record struct CriticalPoint2(Point2 Position, double Largest, double Smallest, CriticalKind Kind);

public static unsafe partial class Native
{
    // Descriptor-only adapters. Rows uses the leading slab index as Y.
    private static Shape3 XY(Shape2 shape) => new(1, shape.Height, shape.Width);
    private static Shape3 Rows(Shape2 shape) => new(shape.Height, 1, shape.Width);

    private static void OneImage<T>(RegionCall* call, ReadOnlySpan<T> src, Span<T> dst,
        Span<T> scratch = default) where T : unmanaged
    {
        fixed (T* p = src)
        fixed (T* q = dst, w = scratch)
        {
            call->Source = Loan.Of(p, src.Length);
            call->Dst[0] = Loan.Of(q, dst.Length);
            call->Work[0] = Loan.Of(w, scratch.Length);
            RunRegion(call);
        }
    }

    /// <summary>Compute the minimum over a reflected 3×3 neighborhood.</summary>
    /// <param name="shape">Image dimensions in YX order.</param>
    /// <param name="src">Active input samples in row-major order, without pool padding.</param>
    /// <param name="dst">Disjoint writable result for the active samples.</param>
    public static void MinimumInto<T>(Shape2 shape, ReadOnlySpan<T> src, Span<T> dst) where T : unmanaged
    {
        var call = RegionFor<T>(XY(shape), RegionOp.Minimum);
        OneImage(&call, src, dst);
    }

    /// <summary>Compute the maximum over a reflected 3×3 neighborhood.</summary>
    /// <param name="shape">Image dimensions in YX order.</param>
    /// <param name="src">Active input samples in row-major order, without pool padding.</param>
    /// <param name="dst">Disjoint writable result for the active samples.</param>
    public static void MaximumInto<T>(Shape2 shape, ReadOnlySpan<T> src, Span<T> dst) where T : unmanaged
    {
        var call = RegionFor<T>(XY(shape), RegionOp.Maximum);
        OneImage(&call, src, dst);
    }

    /// <summary>Count samples for the preferred planar median workspace.</summary>
    /// <param name="shape">Image dimensions in YX order.</param>
    /// <param name="radius">Support radius in pixels.</param>
    public static int MedianPreferredScratchLength<T>(Shape2 shape, uint radius) where T : unmanaged
        => MedianPreferredScratchLength<T>(XY(shape), radius);

    /// <summary>Select the exact neighborhood median, ignoring singleton axes.</summary>
    /// <param name="shape">Image dimensions in YX order.</param>
    /// <param name="src">Active input samples in row-major order, without pool padding.</param>
    /// <param name="radius">Support radius in pixels.</param>
    /// <param name="dst">Disjoint writable result for the active samples.</param>
    /// <param name="scratch">Use MedianPreferredScratchLength for this shape and radius.</param>
    /// <param name="boundary">Extension at physical image edges.</param>
    /// <param name="cval">Exterior value for constant extension.</param>
    public static void MedianInto<T>(Shape2 shape, ReadOnlySpan<T> src, uint radius, Span<T> dst,
        Span<T> scratch, Boundary boundary = Boundary.Zero, T cval = default) where T : unmanaged
    {
        var call = RegionFor<T>(XY(shape), RegionOp.Median);
        call.A = radius;
        call.B = (byte)boundary;
        *(T*)&call.C = cval;
        OneImage(&call, src, dst, scratch);
    }

    /// <summary>Resize a plane using endpoint alignment.</summary>
    /// <param name="shape">Image dimensions in YX order.</param>
    /// <param name="src">Active input samples in row-major order, without pool padding.</param>
    /// <param name="output">Destination dimensions in YX order.</param>
    /// <param name="dst">Disjoint writable result for the active samples.</param>
    /// <param name="linear">Use linear interpolation when true and nearest neighbor otherwise.</param>
    public static void ResizeInto<T>(Shape2 shape, ReadOnlySpan<T> src, Shape2 output, Span<T> dst,
        bool linear = true) where T : unmanaged
    {
        var call = RegionFor<T>(XY(shape), RegionOp.Resize);
        call.Output = XY(output);
        call.A = linear ? 1UL : 0UL;
        OneImage(&call, src, dst);
    }

    /// <summary>Copy a rectangular subimage into a contiguous destination.</summary>
    /// <param name="shape">Image dimensions in YX order.</param>
    /// <param name="src">Active input samples in row-major order, without pool padding.</param>
    /// <param name="output">Destination dimensions in YX order.</param>
    /// <param name="offsetY">First source row.</param>
    /// <param name="offsetX">First source column.</param>
    /// <param name="dst">Disjoint writable result for the active samples.</param>
    public static void CropInto<T>(Shape2 shape, ReadOnlySpan<T> src, Shape2 output, ulong offsetY,
        ulong offsetX, Span<T> dst) where T : unmanaged
        => CropInto(XY(shape), src, XY(output), 0, offsetY, offsetX, dst);

    /// <summary>Sample a plane by bilinear interpolation under an inverse XY affine map.</summary>
    /// <param name="shape">Image dimensions in YX order.</param>
    /// <param name="src">Active input samples in row-major order, without pool padding.</param>
    /// <param name="output">Destination dimensions in YX order.</param>
    /// <param name="rows">Two rows of three coefficients mapping output XY to source XY, translation last.</param>
    /// <param name="background">Value returned outside the image.</param>
    /// <param name="dst">Disjoint writable result for the active samples.</param>
    public static void AffineInto(Shape2 shape, ReadOnlySpan<float> src, Shape2 output,
        ReadOnlySpan<double> rows, float background, Span<float> dst)
    {
        if (rows.Length != 6) throw new ArgumentException("Expected two XY rows with translation.");
        var call = RegionFor<float>(Rows(shape), RegionOp.Affine2);
        call.Output = Rows(output);
        call.A = BitConverter.SingleToUInt32Bits(background);
        for (int i = 0; i < 6; ++i) call.Real[i] = rows[i];
        OneImage(&call, src, dst);
    }

    /// <summary>Convolve a plane with a centered kernel, reversing both axes.</summary>
    /// <param name="shape">Image dimensions in YX order.</param>
    /// <param name="src">Active input samples in row-major order, without pool padding.</param>
    /// <param name="kernel">Odd kernel height and width.</param>
    /// <param name="weights">Kernel coefficients in array order.</param>
    /// <param name="dst">Disjoint writable result for the active samples.</param>
    /// <param name="boundary">Extension at physical image edges.</param>
    /// <param name="cval">Exterior value for constant extension.</param>
    public static void ConvolveInto<T, K>(Shape2 shape, ReadOnlySpan<T> src, Shape2 kernel,
        ReadOnlySpan<K> weights, Span<T> dst, Boundary boundary = Boundary.Zero, double cval = 0)
        where T : unmanaged where K : unmanaged
        => ConvolveInto(XY(shape), src, XY(kernel), weights, dst, boundary, cval);

    /// <summary>Correlate a plane with a centered kernel in sampling order.</summary>
    /// <param name="shape">Image dimensions in YX order.</param>
    /// <param name="src">Active input samples in row-major order, without pool padding.</param>
    /// <param name="kernel">Odd kernel height and width.</param>
    /// <param name="weights">Kernel coefficients in array order.</param>
    /// <param name="dst">Disjoint writable result for the active samples.</param>
    /// <param name="boundary">Extension at physical image edges.</param>
    /// <param name="cval">Exterior value for constant extension.</param>
    public static void CorrelateInto<T, K>(Shape2 shape, ReadOnlySpan<T> src, Shape2 kernel,
        ReadOnlySpan<K> weights, Span<T> dst, Boundary boundary = Boundary.Zero, double cval = 0)
        where T : unmanaged where K : unmanaged
        => CorrelateBoundary(XY(shape), src, XY(kernel), weights, dst, boundary, cval);

    /// <summary>Convolve along one axis of an XY image.</summary>
    /// <param name="shape">Image dimensions in YX order.</param>
    /// <param name="src">Active input samples in row-major order, without pool padding.</param>
    /// <param name="axis">X or Y.</param>
    /// <param name="weights">Kernel coefficients in array order.</param>
    /// <param name="dst">Disjoint writable result for the active samples.</param>
    /// <param name="boundary">Extension at physical image edges.</param>
    /// <param name="cval">Exterior value for constant extension.</param>
    public static void ConvolveAxisInto<T, K>(Shape2 shape, ReadOnlySpan<T> src, Axis axis, ReadOnlySpan<K> weights,
        Span<T> dst, Boundary boundary = Boundary.Zero, double cval = 0) where T : unmanaged where K : unmanaged
        => ConvolveAxisInto(XY(shape), src, Axis2(axis), weights, dst, boundary, cval);

    private static Axis Axis2(Axis axis) => axis is Axis.X or Axis.Y ? axis : throw new ArgumentOutOfRangeException(nameof(axis));

    /// <summary>Compute a centered partial derivative along X or Y.</summary>
    /// <param name="shape">Image dimensions in YX order.</param>
    /// <param name="src">Active input samples in row-major order, without pool padding.</param>
    /// <param name="axis">X or Y.</param>
    /// <param name="order">Derivative order from one through six.</param>
    /// <param name="dst">Disjoint writable result for the active samples.</param>
    public static void DerivativeInto(Shape2 shape, ReadOnlySpan<float> src, Axis axis, uint order, Span<float> dst)
        => DerivativeInto(XY(shape), src, Axis2(axis), order, dst);

    /// <summary>Smooth along Y then X with the same per-pass conversion rules as GaussianZyxInto.</summary>
    /// <param name="shape">Image dimensions in YX order.</param>
    /// <param name="src">Active input samples in row-major order, without pool padding.</param>
    /// <param name="sigma">Nonnegative scales in YX order. Zero skips the axis.</param>
    /// <param name="dst">Disjoint writable result for the active samples.</param>
    /// <param name="scratch">One image of sample storage suffices.</param>
    /// <param name="radius">Optional YX radii. Omit for four-sigma support.</param>
    /// <param name="boundary">Extension at physical image edges.</param>
    /// <param name="cval">Exterior value for constant extension.</param>
    public static void GaussianYxInto<T>(Shape2 shape, ReadOnlySpan<T> src, ReadOnlySpan<double> sigma,
        Span<T> dst, Span<T> scratch, ReadOnlySpan<ulong> radius = default,
        Boundary boundary = Boundary.Zero, double cval = 0) where T : unmanaged
    {
        if (sigma.Length != 2 || radius.Length is not (0 or 2)) throw new ArgumentException("Expected YX pairs.");
        var call = RegionFor<T>(XY(shape), RegionOp.Gaussian);
        call.Real[1] = sigma[0];
        call.Real[2] = sigma[1];
        call.Real[3] = ArrayBoundary(boundary);
        call.Real[4] = cval;
        if (radius.IsEmpty) call.A = call.B = call.C = ulong.MaxValue;
        else (call.B, call.C) = (radius[0], radius[1]);
        OneImage(&call, src, dst, scratch);
    }

    /// <summary>Average a rectangular neighborhood using one uniform pass per axis.</summary>
    /// <param name="shape">Image dimensions in YX order.</param>
    /// <param name="src">Active input samples in row-major order, without pool padding.</param>
    /// <param name="radiusY">Half-width along Y in pixels.</param>
    /// <param name="radiusX">Half-width along X in pixels.</param>
    /// <param name="scratch">One plane for YX. For ZYX use one plus min(depth, 2 × radiusZ + 1) planes.</param>
    /// <param name="dst">Disjoint writable result for the active samples.</param>
    /// <param name="boundary">Extension at physical image edges.</param>
    /// <param name="cval">Exterior value for constant extension.</param>
    public static void BoxInto<T>(Shape2 shape, ReadOnlySpan<T> src, uint radiusY, uint radiusX,
        Span<T> scratch, Span<T> dst, Boundary boundary = Boundary.Zero, double cval = 0) where T : unmanaged
    {
        var call = RegionFor<T>(Rows(shape), RegionOp.Box2);
        (call.B, call.C) = (radiusY, radiusX);
        call.Real[0] = (byte)boundary;
        call.Real[1] = cval;
        OneImage(&call, src, dst, scratch);
    }

    /// <summary>Average a cuboid neighborhood with three uniform passes.</summary>
    /// <param name="shape">Volume dimensions in ZYX order.</param>
    /// <param name="src">Active input samples in row-major order, without pool padding.</param>
    /// <param name="radiusZ">Half-width along Z in pixels.</param>
    /// <param name="radiusY">Half-width along Y in pixels.</param>
    /// <param name="radiusX">Half-width along X in pixels.</param>
    /// <param name="scratch">One plane for YX. For ZYX use one plus min(depth, 2 × radiusZ + 1) planes.</param>
    /// <param name="dst">Disjoint writable result for the active samples.</param>
    /// <param name="boundary">Extension at physical image edges.</param>
    /// <param name="cval">Exterior value for constant extension.</param>
    public static void BoxInto<T>(Shape3 shape, ReadOnlySpan<T> src, uint radiusZ, uint radiusY, uint radiusX,
        Span<T> scratch, Span<T> dst, Boundary boundary = Boundary.Zero, double cval = 0) where T : unmanaged
    {
        var call = RegionFor<T>(shape, RegionOp.Box);
        (call.A, call.B, call.C) = (radiusZ, radiusY, radiusX);
        call.Real[0] = (byte)boundary;
        call.Real[1] = cval;
        OneImage(&call, src, dst, scratch);
    }

    private static void Spatial2(RegionCall* call, ReadOnlySpan<float> src, ReadOnlySpan<Plane> slabs,
        Span<float> a, Span<float> b, Span<float> c, Span<float> scratch, Span<byte> workspace)
    {
        fixed (float* input = src)
        fixed (float* pa = a, pb = b, pc = c, pw = scratch)
        {
            call->Dst[0] = Loan.Of(pa, a.Length);
            call->Dst[1] = Loan.Of(pb, b.Length);
            call->Dst[2] = Loan.Of(pc, c.Length);
            call->Work[0] = Loan.Of(pw, scratch.Length);
            if (slabs.IsEmpty)
            {
                call->Source = Loan.Of(input, src.Length);
                RunRegion(call);
            }
            else RunWindow<float>(call, slabs, workspace);
        }
    }

    /// <summary>Count temporary Float32 samples for a planar structure tensor strip.</summary>
    /// <param name="shape">Image dimensions in YX order.</param>
    /// <param name="y">Global first output row.</param>
    /// <param name="height">Number of full output rows.</param>
    /// <param name="sigma">Smoothing scale in pixels before differentiation.</param>
    /// <param name="radius">Support radius in pixels.</param>
    /// <param name="rho">Integration scale in pixels for gradient products.</param>
    /// <param name="integrationRadius">Integration support radius in pixels.</param>
    public static int StructureTensorWorkspaceLength(Shape2 shape, ulong y, ulong height,
        double sigma, uint radius, double rho, uint integrationRadius)
    {
        var call = RegionFor<float>(Rows(shape), RegionOp.TensorLength2, y);
        call.Output = new(height, 1, shape.Width);
        Tensor(&call, sigma, radius, rho, integrationRadius);
        return RunRegion(&call);
    }


    /// <summary>Compute centered X and Y derivatives.</summary>
    /// <param name="shape">Image dimensions in YX order.</param>
    /// <param name="src">Active input samples in row-major order, without pool padding.</param>
    /// <param name="dx">Writable X component.</param>
    /// <param name="dy">Writable Y component.</param>
    /// <param name="boundary">Extension at physical image edges.</param>
    /// <param name="cval">Exterior value for constant extension.</param>
    public static void GradientInto(Shape2 shape, ReadOnlySpan<float> src,
        Span<float> dx, Span<float> dy,
        PlaneBoundary boundary = PlaneBoundary.Zero, float cval = 0)
    {
        var call = RegionFor<float>(Rows(shape), RegionOp.Gradient2);
        call.A = (ulong)boundary;
        call.Real[0] = cval;
        Spatial2(&call, src, default, dx, dy, default, default, default);
    }

    /// <summary>Compute centered X and Y derivatives. Read borrowed row strips.</summary>
    /// <param name="shape">Image dimensions in YX order.</param>
    /// <param name="slabs">Consecutive full-width strips including support rows. Each index is a global first row.</param>
    /// <param name="y">Global first output row.</param>
    /// <param name="dx">Writable X component.</param>
    /// <param name="dy">Writable Y component.</param>
    /// <param name="boundary">Extension at physical image edges.</param>
    /// <param name="cval">Exterior value for constant extension.</param>
    /// <param name="workspace">Descriptor storage sized by WindowWorkspaceBytes for the number of row strips.</param>
    public static void GradientWindowInto(Shape2 shape, ReadOnlySpan<Plane> slabs, ulong y,
        Span<float> dx, Span<float> dy,
        PlaneBoundary boundary = PlaneBoundary.Zero, float cval = 0, Span<byte> workspace = default)
    {
        var call = RegionFor<float>(Rows(shape), RegionOp.Gradient2, y);
        call.A = (ulong)boundary;
        call.Real[0] = cval;
        Spatial2(&call, default, slabs, dx, dy, default, default, workspace);
    }

    /// <summary>Compute the three independent entries of the planar Hessian.</summary>
    /// <param name="shape">Image dimensions in YX order.</param>
    /// <param name="src">Active input samples in row-major order, without pool padding.</param>
    /// <param name="xx">Writable XX component.</param>
    /// <param name="xy">Writable XY component.</param>
    /// <param name="yy">Writable YY component.</param>
    /// <param name="boundary">Extension at physical image edges.</param>
    /// <param name="cval">Exterior value for constant extension.</param>
    public static void HessianInto(Shape2 shape, ReadOnlySpan<float> src,
        Span<float> xx, Span<float> xy, Span<float> yy,
        PlaneBoundary boundary = PlaneBoundary.Zero, float cval = 0)
    {
        var call = RegionFor<float>(Rows(shape), RegionOp.Hessian2);
        call.A = (ulong)boundary;
        call.Real[0] = cval;
        Spatial2(&call, src, default, xx, xy, yy, default, default);
    }

    /// <summary>Compute the three independent entries of the planar Hessian. Read borrowed row strips.</summary>
    /// <param name="shape">Image dimensions in YX order.</param>
    /// <param name="slabs">Consecutive full-width strips including support rows. Each index is a global first row.</param>
    /// <param name="y">Global first output row.</param>
    /// <param name="xx">Writable XX component.</param>
    /// <param name="xy">Writable XY component.</param>
    /// <param name="yy">Writable YY component.</param>
    /// <param name="boundary">Extension at physical image edges.</param>
    /// <param name="cval">Exterior value for constant extension.</param>
    /// <param name="workspace">Descriptor storage sized by WindowWorkspaceBytes for the number of row strips.</param>
    public static void HessianWindowInto(Shape2 shape, ReadOnlySpan<Plane> slabs, ulong y,
        Span<float> xx, Span<float> xy, Span<float> yy,
        PlaneBoundary boundary = PlaneBoundary.Zero, float cval = 0, Span<byte> workspace = default)
    {
        var call = RegionFor<float>(Rows(shape), RegionOp.Hessian2, y);
        call.A = (ulong)boundary;
        call.Real[0] = cval;
        Spatial2(&call, default, slabs, xx, xy, yy, default, workspace);
    }

    /// <summary>Smooth, differentiate and integrate the XY gradient products.</summary>
    /// <param name="shape">Image dimensions in YX order.</param>
    /// <param name="src">Active input samples in row-major order, without pool padding.</param>
    /// <param name="sigma">Smoothing scale in pixels before differentiation.</param>
    /// <param name="radius">Support radius in pixels.</param>
    /// <param name="rho">Integration scale in pixels for gradient products.</param>
    /// <param name="integrationRadius">Integration support radius in pixels.</param>
    /// <param name="scratch">Float32 samples from StructureTensorWorkspaceLength for these output rows.</param>
    /// <param name="xx">Writable XX component.</param>
    /// <param name="xy">Writable XY component.</param>
    /// <param name="yy">Writable YY component.</param>
    public static void StructureTensorInto(Shape2 shape, ReadOnlySpan<float> src,
        double sigma, uint radius, double rho, uint integrationRadius, Span<float> scratch,
        Span<float> xx, Span<float> xy, Span<float> yy)
    {
        var call = RegionFor<float>(Rows(shape), RegionOp.Tensor2);
        Tensor(&call, sigma, radius, rho, integrationRadius);
        Spatial2(&call, src, default, xx, xy, yy, scratch, default);
    }

    /// <summary>Smooth, differentiate and integrate the XY gradient products. Read borrowed row strips.</summary>
    /// <param name="shape">Image dimensions in YX order.</param>
    /// <param name="slabs">Consecutive full-width strips including support rows. Each index is a global first row.</param>
    /// <param name="y">Global first output row.</param>
    /// <param name="sigma">Smoothing scale in pixels before differentiation.</param>
    /// <param name="radius">Support radius in pixels.</param>
    /// <param name="rho">Integration scale in pixels for gradient products.</param>
    /// <param name="integrationRadius">Integration support radius in pixels.</param>
    /// <param name="scratch">Float32 samples from StructureTensorWorkspaceLength for these output rows.</param>
    /// <param name="xx">Writable XX component.</param>
    /// <param name="xy">Writable XY component.</param>
    /// <param name="yy">Writable YY component.</param>
    /// <param name="workspace">Descriptor storage sized by WindowWorkspaceBytes for the number of row strips.</param>
    public static void StructureTensorWindowInto(Shape2 shape, ReadOnlySpan<Plane> slabs, ulong y,
        double sigma, uint radius, double rho, uint integrationRadius, Span<float> scratch,
        Span<float> xx, Span<float> xy, Span<float> yy, Span<byte> workspace = default)
    {
        var call = RegionFor<float>(Rows(shape), RegionOp.Tensor2, y);
        Tensor(&call, sigma, radius, rho, integrationRadius);
        Spatial2(&call, default, slabs, xx, xy, yy, scratch, workspace);
    }

    /// <summary>Measure normalized planar Sobel magnitude with zero exterior.</summary>
    /// <param name="shape">Image dimensions in YX order.</param>
    /// <param name="src">Active input samples in row-major order, without pool padding.</param>
    /// <param name="dst">Disjoint writable result for the active samples.</param>
    public static void SobelMagnitudeInto(Shape2 shape, ReadOnlySpan<float> src,
        Span<float> dst)
    {
        var call = RegionFor<float>(Rows(shape), RegionOp.Sobel2);
        Spatial2(&call, src, default, dst, default, default, default, default);
    }

    /// <summary>Measure normalized planar Sobel magnitude with zero exterior. Read borrowed row strips.</summary>
    /// <param name="shape">Image dimensions in YX order.</param>
    /// <param name="slabs">Consecutive full-width strips including support rows. Each index is a global first row.</param>
    /// <param name="y">Global first output row.</param>
    /// <param name="dst">Disjoint writable result for the active samples.</param>
    /// <param name="workspace">Descriptor storage sized by WindowWorkspaceBytes for the number of row strips.</param>
    public static void SobelMagnitudeWindowInto(Shape2 shape, ReadOnlySpan<Plane> slabs, ulong y,
        Span<float> dst, Span<byte> workspace = default)
    {
        var call = RegionFor<float>(Rows(shape), RegionOp.Sobel2, y);
        Spatial2(&call, default, slabs, dst, default, default, default, workspace);
    }

    /// <summary>Compute the sum of the two centered second derivatives.</summary>
    /// <param name="shape">Image dimensions in YX order.</param>
    /// <param name="src">Active input samples in row-major order, without pool padding.</param>
    /// <param name="dst">Disjoint writable result for the active samples.</param>
    /// <param name="boundary">Extension at physical image edges.</param>
    /// <param name="cval">Exterior value for constant extension.</param>
    public static void LaplacianInto(Shape2 shape, ReadOnlySpan<float> src,
        Span<float> dst,
        PlaneBoundary boundary = PlaneBoundary.Zero, float cval = 0)
    {
        var call = RegionFor<float>(Rows(shape), RegionOp.Laplacian2);
        call.A = (ulong)boundary;
        call.Real[0] = cval;
        Spatial2(&call, src, default, dst, default, default, default, default);
    }

    /// <summary>Compute the sum of the two centered second derivatives. Read borrowed row strips.</summary>
    /// <param name="shape">Image dimensions in YX order.</param>
    /// <param name="slabs">Consecutive full-width strips including support rows. Each index is a global first row.</param>
    /// <param name="y">Global first output row.</param>
    /// <param name="dst">Disjoint writable result for the active samples.</param>
    /// <param name="boundary">Extension at physical image edges.</param>
    /// <param name="cval">Exterior value for constant extension.</param>
    /// <param name="workspace">Descriptor storage sized by WindowWorkspaceBytes for the number of row strips.</param>
    public static void LaplacianWindowInto(Shape2 shape, ReadOnlySpan<Plane> slabs, ulong y,
        Span<float> dst,
        PlaneBoundary boundary = PlaneBoundary.Zero, float cval = 0, Span<byte> workspace = default)
    {
        var call = RegionFor<float>(Rows(shape), RegionOp.Laplacian2, y);
        call.A = (ulong)boundary;
        call.Real[0] = cval;
        Spatial2(&call, default, slabs, dst, default, default, default, workspace);
    }

    /// <summary>Count parent entries including the background slot.</summary>
    /// <param name="shape">Image dimensions in YX order.</param>
    public static int LabelParentLength(Shape2 shape) => LabelParentLength(XY(shape));

    /// <summary>Label four-connected foreground components in row order.</summary>
    /// <param name="shape">Image dimensions in YX order.</param>
    /// <param name="src">Active input samples in row-major order, without pool padding.</param>
    /// <param name="parents">Disjoint union table sized by LabelParentLength.</param>
    /// <param name="dst">Disjoint writable result for the active samples.</param>
    public static int ConnectedComponentsInto(Shape2 shape, ReadOnlySpan<byte> src, Span<uint> parents, Span<uint> dst)
        => LabelInto(shape, src, 1, parents, dst);

    /// <summary>Label foreground with four or eight neighbors and return the component count.</summary>
    /// <param name="shape">Image dimensions in YX order.</param>
    /// <param name="src">Active input samples in row-major order, without pool padding.</param>
    /// <param name="connectivity">Use 1 for four neighbors or 2 for eight.</param>
    /// <param name="parents">Disjoint union table sized by LabelParentLength.</param>
    /// <param name="dst">Disjoint writable result for the active samples.</param>
    public static int LabelInto(Shape2 shape, ReadOnlySpan<byte> src, int connectivity, Span<uint> parents, Span<uint> dst)
    {
        if (connectivity is not (1 or 2)) throw new ArgumentOutOfRangeException(nameof(connectivity));
        var call = RegionFor<byte>(XY(shape), RegionOp.Label);
        call.A = (ulong)connectivity;
        call.B = 32;
        fixed (byte* input = src)
        fixed (uint* p = dst, w = parents)
        {
            call.Source = Loan.Of(input, src.Length);
            call.Dst[0] = Loan.Of(p, dst.Length);
            call.Work[0] = Loan.Of(w, parents.Length);
            return RunRegion(&call);
        }
    }

    /// <summary>Label a plane split into complete rows using four neighbors.</summary>
    /// <param name="shape">Image dimensions in YX order.</param>
    /// <param name="slabs">Consecutive full-width strips including support rows. Each index is a global first row.</param>
    /// <param name="parents">Disjoint union table sized by LabelParentLength.</param>
    /// <param name="dst">Disjoint writable result for the active samples.</param>
    /// <param name="workspace">Descriptor storage sized by WindowWorkspaceBytes for the number of row strips.</param>
    public static int ConnectedComponentsWindowInto(Shape2 shape, ReadOnlySpan<Plane> slabs,
        Span<uint> parents, Span<uint> dst, Span<byte> workspace = default)
        => ConnectedComponentsWindowInto(Rows(shape), slabs, parents, dst, workspace);

    /// <summary>Return the Float64 field length and line bytes required to compute a strip of rows.</summary>
    /// <param name="shape">Image dimensions in YX order.</param>
    /// <param name="maxOutputRows">Maximum rows emitted per call.</param>
    /// <param name="radius">Support radius in pixels.</param>
    public static DistanceScratch DistanceScratchFor(Shape2 shape, uint maxOutputRows, uint radius)
        => DistanceScratchFor(Rows(shape), maxOutputRows, radius);

    /// <summary>Compute signed distances without a virtual background frame.</summary>
    /// <param name="shape">Image dimensions in YX order.</param>
    /// <param name="src">Active input samples in row-major order, without pool padding.</param>
    /// <param name="radius">Support radius in pixels.</param>
    /// <param name="field">Reusable distance field from DistanceScratchFor.</param>
    /// <param name="line">Disjoint double storage for the line bytes reported by DistanceScratchFor.</param>
    /// <param name="dst">Disjoint writable result for the active samples.</param>
    public static void SignedDistanceInto(Shape2 shape, ReadOnlySpan<byte> src, uint radius, Span<double> field,
        Span<double> line, Span<float> dst)
        => Distance2(shape, src, default, 0, radius, field, line, dst, default);

    /// <summary>Compute signed distances for a full-width strip with clipped row support.</summary>
    /// <param name="shape">Image dimensions in YX order.</param>
    /// <param name="slabs">Consecutive full-width strips including support rows. Each index is a global first row.</param>
    /// <param name="y">Global first output row.</param>
    /// <param name="radius">Support radius in pixels.</param>
    /// <param name="field">Reusable distance field from DistanceScratchFor.</param>
    /// <param name="line">Disjoint double storage for the line bytes reported by DistanceScratchFor.</param>
    /// <param name="dst">Disjoint writable result for the active samples.</param>
    /// <param name="workspace">Descriptor storage sized by WindowWorkspaceBytes for the number of row strips.</param>
    public static void SignedDistanceWindowInto(Shape2 shape, ReadOnlySpan<Plane> slabs, ulong y,
        uint radius, Span<double> field, Span<double> line, Span<float> dst, Span<byte> workspace = default)
        => Distance2(shape, default, slabs, y, radius, field, line, dst, workspace);

    private static void Distance2(Shape2 shape, ReadOnlySpan<byte> src, ReadOnlySpan<Plane> slabs, ulong y,
        uint radius, Span<double> field, Span<double> line, Span<float> dst, Span<byte> workspace)
    {
        var call = RegionFor<byte>(Rows(shape), RegionOp.Distance2, y);
        call.A = radius;
        fixed (byte* p = src)
        fixed (double* f = field, l = line)
        fixed (float* d = dst)
        {
            call.Source = Loan.Of(p, src.Length);
            call.Dst[0] = Loan.Of(d, dst.Length);
            call.Work[0] = Loan.Of(f, field.Length);
            call.Work[1] = Loan.Of(l, line.Length);
            if (slabs.IsEmpty) RunRegion(&call);
            else RunWindow<byte>(&call, slabs, workspace);
        }
    }

    /// <summary>Measure Euclidean distance to zero in a plane. All foreground uses the virtual YX site (-1,0).</summary>
    /// <param name="shape">Image dimensions in YX order.</param>
    /// <param name="src">Active input samples in row-major order, without pool padding.</param>
    /// <param name="line">Disjoint triples of doubles, one triple per sample on the longest axis.</param>
    /// <param name="dst">Disjoint writable result for the active samples.</param>
    public static void EdtInto(Shape2 shape, ReadOnlySpan<byte> src, Span<double> line, Span<double> dst)
        => Edt(Rows(shape), RegionOp.Edt2, src, line, dst);

    /// <summary>Measure Euclidean distance to zero in a volume. All foreground uses the virtual ZYX site (-1,0,0).</summary>
    /// <param name="shape">Volume dimensions in ZYX order.</param>
    /// <param name="src">Active input samples in row-major order, without pool padding.</param>
    /// <param name="line">Disjoint triples of doubles, one triple per sample on the longest axis.</param>
    /// <param name="dst">Disjoint writable result for the active samples.</param>
    public static void EdtInto(Shape3 shape, ReadOnlySpan<byte> src, Span<double> line, Span<double> dst)
        => Edt(shape, RegionOp.Edt3, src, line, dst);

    private static void Edt(Shape3 shape, RegionOp op, ReadOnlySpan<byte> src, Span<double> line, Span<double> dst)
    {
        var call = RegionFor<byte>(shape, op);
        fixed (byte* p = src)
        fixed (double* d = dst, l = line)
        {
            call.Source = Loan.Of(p, src.Length);
            call.Dst[0] = Loan.Of(d, dst.Length);
            call.Work[0] = Loan.Of(l, line.Length);
            RunRegion(&call);
        }
    }

    /// <summary>Clear small foreground objects or fill four-connected holes. The XY border closes each region.</summary>
    /// <param name="shape">Image dimensions in YX order.</param>
    /// <param name="src">Active input samples in row-major order, without pool padding.</param>
    /// <param name="limit">Inclusive upper bound on component size in pixels.</param>
    /// <param name="labels">Disjoint scratch labels, one per pixel.</param>
    /// <param name="parents">Disjoint union table sized by LabelParentLength.</param>
    /// <param name="sizes">One counter per parent entry including background.</param>
    /// <param name="dst">Disjoint writable result for the active samples.</param>
    /// <param name="fill">Zero removes foreground objects. A positive value fills eligible background, including along the border.</param>
    public static void EditInto(Shape2 shape, ReadOnlySpan<byte> src, uint limit, Span<uint> labels,
        Span<uint> parents, Span<ulong> sizes, Span<byte> dst, byte fill = 0)
        => Edit2(shape, src, default, limit, labels, parents, sizes, dst, fill, default);

    /// <summary>Edit complete four-connected regions across row owners. Only the image border closes holes.</summary>
    /// <param name="shape">Image dimensions in YX order.</param>
    /// <param name="slabs">Consecutive full-width strips including support rows. Each index is a global first row.</param>
    /// <param name="limit">Inclusive upper bound on component size in pixels.</param>
    /// <param name="labels">Disjoint scratch labels, one per pixel.</param>
    /// <param name="parents">Disjoint union table sized by LabelParentLength.</param>
    /// <param name="sizes">One counter per parent entry including background.</param>
    /// <param name="dst">Disjoint writable result for the active samples.</param>
    /// <param name="fill">Zero removes foreground objects. A positive value fills eligible background, including along the border.</param>
    /// <param name="workspace">Descriptor storage sized by WindowWorkspaceBytes for the number of row strips.</param>
    public static void EditWindowInto(Shape2 shape, ReadOnlySpan<Plane> slabs, uint limit, Span<uint> labels,
        Span<uint> parents, Span<ulong> sizes, Span<byte> dst, byte fill = 0, Span<byte> workspace = default)
        => Edit2(shape, default, slabs, limit, labels, parents, sizes, dst, fill, workspace);

    private static void Edit2(Shape2 shape, ReadOnlySpan<byte> src, ReadOnlySpan<Plane> slabs, uint limit,
        Span<uint> labels, Span<uint> parents, Span<ulong> sizes, Span<byte> dst, byte fill, Span<byte> workspace)
    {
        var call = RegionFor<byte>(Rows(shape), RegionOp.Edit2);
        (call.A, call.B) = (limit, fill);
        fixed (byte* p = src)
        fixed (byte* d = dst)
        fixed (uint* l = labels, w = parents)
        fixed (ulong* s = sizes)
        {
            call.Source = Loan.Of(p, src.Length);
            call.Dst[0] = Loan.Of(d, dst.Length);
            call.Work[0] = Loan.Of(l, labels.Length);
            call.Work[1] = Loan.Of(w, parents.Length);
            call.Work[2] = Loan.Of(s, sizes.Length);
            if (slabs.IsEmpty) RunRegion(&call);
            else RunWindow<byte>(&call, slabs, workspace);
        }
    }

    /// <summary>Find subpixel stationary points in the complete plane.</summary>
    /// <param name="shape">Image dimensions in YX order.</param>
    /// <param name="src">Active input samples in row-major order, without pool padding.</param>
    /// <param name="firstCell">Zero to start, then the continuation index returned by the previous call.</param>
    /// <param name="dst">Space for complete XY or XYZ points. Only the returned prefix is initialized.</param>
    public static ExtremaBatch ExtremaInto<T>(Shape2 shape, ReadOnlySpan<T> src, ulong firstCell,
        Span<CriticalPoint2> dst) where T : unmanaged
    {
        var call = RegionFor<T>(Rows(shape), RegionOp.Stationary2);
        call.A = firstCell;
        ulong next = 0;
        fixed (T* p = src)
        fixed (CriticalPoint2* d = dst)
        {
            call.Source = Loan.Of(p, src.Length);
            call.Dst[0] = Loan.Of(d, dst.Length);
            call.Dst[1] = Loan.Of(&next, 1);
            int count = RunRegion(&call);
            return new(count, next == ulong.MaxValue ? null : next);
        }
    }

    /// <summary>Interpolate the Hessian at a subpixel point inside the derivative grid.</summary>
    /// <param name="shape">Image dimensions in YX order.</param>
    /// <param name="src">Active input samples in row-major order, without pool padding.</param>
    /// <param name="point">Subpixel XY position.</param>
    /// <param name="dst">Three entries in XX, XY, YY order.</param>
    public static void HessianAtInto<T>(Shape2 shape, ReadOnlySpan<T> src, Point2 point,
        Span<double> dst) where T : unmanaged
    {
        var call = RegionFor<T>(Rows(shape), RegionOp.HessianAt2);
        call.Real[0] = point.X;
        call.Real[1] = point.Y;
        fixed (T* p = src)
        fixed (double* d = dst)
        {
            call.Source = Loan.Of(p, src.Length);
            call.Dst[0] = Loan.Of(d, dst.Length);
            RunRegion(&call);
        }
    }

    /// <summary>Find strict pixel extrema away from the border.</summary>
    /// <param name="shape">Image dimensions in YX order.</param>
    /// <param name="src">Active input samples in row-major order, without pool padding.</param>
    /// <param name="kind">Maximum, minimum or unknown to accept either polarity.</param>
    /// <param name="threshold">Response cutoff.</param>
    /// <param name="firstCell">Zero to start, then the continuation index returned by the previous call.</param>
    /// <param name="dst">Space for complete XY or XYZ points. Only the returned prefix is initialized.</param>
    public static ExtremaBatch FastExtremaInto(Shape2 shape, ReadOnlySpan<float> src, CriticalKind kind,
        double threshold, ulong firstCell, Span<nuint> dst)
        => Peaks(Rows(shape), RegionOp.Fast2, src, default, default, kind, threshold, firstCell, dst);

    /// <summary>Find strict voxel extrema away from the border.</summary>
    /// <param name="shape">Volume dimensions in ZYX order.</param>
    /// <param name="src">Active input samples in row-major order, without pool padding.</param>
    /// <param name="kind">Maximum, minimum or unknown to accept either polarity.</param>
    /// <param name="threshold">Response cutoff.</param>
    /// <param name="firstCell">Zero to start, then the continuation index returned by the previous call.</param>
    /// <param name="dst">Space for complete XY or XYZ points. Only the returned prefix is initialized.</param>
    public static ExtremaBatch FastExtremaInto(Shape3 shape, ReadOnlySpan<float> src, CriticalKind kind,
        double threshold, ulong firstCell, Span<nuint> dst)
        => Peaks(shape, RegionOp.Fast3, src, default, default, kind, threshold, firstCell, dst);

    /// <summary>Compare a planar response against spatial neighbors and adjoining scales.</summary>
    /// <param name="shape">Image dimensions in YX order.</param>
    /// <param name="src">Active input samples in row-major order, without pool padding.</param>
    /// <param name="lower">Response at the next smaller scale.</param>
    /// <param name="upper">Response at the next larger scale.</param>
    /// <param name="threshold">Response cutoff.</param>
    /// <param name="firstCell">Zero to start, then the continuation index returned by the previous call.</param>
    /// <param name="dst">Space for complete XY or XYZ points. Only the returned prefix is initialized.</param>
    public static ExtremaBatch ScaleExtremaInto(Shape2 shape, ReadOnlySpan<float> src, ReadOnlySpan<float> lower,
        ReadOnlySpan<float> upper, double threshold, ulong firstCell, Span<nuint> dst)
        => Peaks(Rows(shape), RegionOp.Scale2, src, lower, upper, default, threshold, firstCell, dst);

    /// <summary>Compare a volume response against spatial neighbors and adjoining scales.</summary>
    /// <param name="shape">Volume dimensions in ZYX order.</param>
    /// <param name="src">Active input samples in row-major order, without pool padding.</param>
    /// <param name="lower">Response at the next smaller scale.</param>
    /// <param name="upper">Response at the next larger scale.</param>
    /// <param name="threshold">Response cutoff.</param>
    /// <param name="firstCell">Zero to start, then the continuation index returned by the previous call.</param>
    /// <param name="dst">Space for complete XY or XYZ points. Only the returned prefix is initialized.</param>
    public static ExtremaBatch ScaleExtremaInto(Shape3 shape, ReadOnlySpan<float> src, ReadOnlySpan<float> lower,
        ReadOnlySpan<float> upper, double threshold, ulong firstCell, Span<nuint> dst)
        => Peaks(shape, RegionOp.Scale3, src, lower, upper, default, threshold, firstCell, dst);

    private static ExtremaBatch Peaks(Shape3 shape, RegionOp op, ReadOnlySpan<float> src, ReadOnlySpan<float> lower,
        ReadOnlySpan<float> upper, CriticalKind kind, double threshold, ulong firstCell, Span<nuint> dst)
    {
        var call = RegionFor<float>(shape, op);
        call.A = firstCell;
        call.B = (ulong)kind;
        call.Real[0] = threshold;
        ulong next = 0;
        fixed (float* p = src, a = lower, b = upper)
        fixed (nuint* d = dst)
        {
            call.Source = Loan.Of(p, src.Length);
            call.Weights = Loan.Of(a, lower.Length);
            call.Metadata = Loan.Of(b, upper.Length);
            call.Dst[0] = Loan.Of(d, dst.Length);
            call.Dst[1] = Loan.Of(&next, 1);
            int count = RunRegion(&call);
            return new(count, next == ulong.MaxValue ? null : next);
        }
    }

    /// <summary>Compute Euclidean lengths of XY vectors.</summary>
    /// <param name="x">X components in pixel order.</param>
    /// <param name="y">Y components in pixel order.</param>
    /// <param name="dst">Disjoint writable result for the active samples.</param>
    public static void MagnitudeInto(ReadOnlySpan<float> x, ReadOnlySpan<float> y, Span<float> dst)
        => Fields2(RegionOp.Magnitude2, x, y, default, default, dst);

    /// <summary>Compute squared XY lengths without a square root.</summary>
    /// <param name="x">X components in pixel order.</param>
    /// <param name="y">Y components in pixel order.</param>
    /// <param name="dst">Disjoint writable result for the active samples.</param>
    public static void SquaredMagnitudeInto(ReadOnlySpan<float> x, ReadOnlySpan<float> y, Span<float> dst)
        => Fields2(RegionOp.Squared2, x, y, default, default, dst);

    /// <summary>Take the dot product of each XY vector with a fixed reference.</summary>
    /// <param name="x">X components in pixel order.</param>
    /// <param name="y">Y components in pixel order.</param>
    /// <param name="vx">X coefficient.</param>
    /// <param name="vy">Y coefficient.</param>
    /// <param name="dst">Disjoint writable result for the active samples.</param>
    public static void Dot2Into(ReadOnlySpan<float> x, ReadOnlySpan<float> y, float vx, float vy, Span<float> dst)
        => Fields2(RegionOp.Dot2, x, y, default, [vx, vy], dst);

    /// <summary>Project each XY vector onto two fixed rows.</summary>
    /// <param name="x">X components in pixel order.</param>
    /// <param name="y">Y components in pixel order.</param>
    /// <param name="basis">Four row-major projection coefficients.</param>
    /// <param name="dx">Writable X component.</param>
    /// <param name="dy">Writable Y component.</param>
    public static void Project2Into(ReadOnlySpan<float> x, ReadOnlySpan<float> y, ReadOnlySpan<float> basis,
        Span<float> dx, Span<float> dy)
    {
        if (basis.Length != 4) throw new ArgumentException("Expected a 2 by 2 matrix.");
        Fields2(RegionOp.Project2, x, y, default, basis, dx, dy);
    }

    /// <summary>Compute determinant minus k times the squared trace at each point.</summary>
    /// <param name="xx">Input XX components.</param>
    /// <param name="xy">Input XY components.</param>
    /// <param name="yy">Input YY components.</param>
    /// <param name="k">Harris trace penalty.</param>
    /// <param name="dst">Disjoint writable result for the active samples.</param>
    public static void HarrisResponse2Into(ReadOnlySpan<float> xx, ReadOnlySpan<float> xy,
        ReadOnlySpan<float> yy, float k, Span<float> dst)
        => Fields2(RegionOp.Harris2, xx, xy, yy, [k], dst);

    /// <summary>Compute determinant over trace, returning zero below the trace cutoff.</summary>
    /// <param name="xx">Input XX components.</param>
    /// <param name="xy">Input XY components.</param>
    /// <param name="yy">Input YY components.</param>
    /// <param name="dst">Disjoint writable result for the active samples.</param>
    public static void ForstnerResponse2Into(ReadOnlySpan<float> xx, ReadOnlySpan<float> xy,
        ReadOnlySpan<float> yy, Span<float> dst)
        => Fields2(RegionOp.Forstner2, xx, xy, yy, default, dst);

    private static void Fields2(RegionOp op, ReadOnlySpan<float> x, ReadOnlySpan<float> y,
        ReadOnlySpan<float> third, ReadOnlySpan<float> args, Span<float> dst, Span<float> other = default)
    {
        var call = RegionFor<float>(new Shape3(1, 1, (ulong)x.Length), op);
        for (int i = 0; i < args.Length; i++) call.Real[i] = args[i];
        fixed (float* a = x, b = y, c = third)
        fixed (float* d = dst, e = other)
        {
            call.Source = Loan.Of(a, x.Length);
            call.Weights = Loan.Of(b, y.Length);
            call.Metadata = Loan.Of(c, third.Length);
            call.Dst[0] = Loan.Of(d, dst.Length);
            call.Dst[1] = Loan.Of(e, other.Length);
            RunRegion(&call);
        }
    }

    /// <summary>Apply the directional disk approximation directly to packed YX rows.</summary>
    /// <param name="shape">Image dimensions in YX order.</param>
    /// <param name="filter">Dilation, erosion, opening or closing.</param>
    /// <param name="radius">Support radius in pixels.</param>
    /// <param name="src">UInt64 rows with low bits first and high padding cleared.</param>
    /// <param name="output">Packed result with the same layout.</param>
    /// <param name="scratch">Empty for radius zero. Otherwise the same length as the input.</param>
    public static void PackedZonohedralInto(Shape2 shape, BinaryFilter filter, uint radius,
        ReadOnlySpan<ulong> src, Span<ulong> output, Span<ulong> scratch)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        if ((uint)filter > (uint)BinaryFilter.Close) throw new ArgumentOutOfRangeException(nameof(filter));
        fixed (ulong* a = src, d = output, t = scratch)
            Check(cp_v1_packed_zonohedral(1, shape.Height, shape.Width, (byte)(4 + (byte)filter),
                radius, a, (ulong)src.Length, d, (ulong)output.Length, t, (ulong)scratch.Length));
    }

    private static RegionCall DiskCall<T>(Shape2 shape, NeighborhoodOp operation, uint radius,
        bool approximate) where T : unmanaged
    {
        var call = RegionFor<T>(Rows(shape), RegionOp.Disk);
        call.A = (byte)operation;
        call.B = radius;
        call.Real[0] = approximate ? 1 : 0;
        return call;
    }

    /// <summary>Count scratch samples needed to filter one image with a disk.</summary>
    /// <param name="shape">Image dimensions in YX order.</param>
    /// <param name="operation">Minimum, maximum, dilation, opening, closing or a top hat.</param>
    /// <param name="radius">Radius in pixels from zero through 32.</param>
    /// <param name="approximate">Use directional passes with discrete anchors instead of the exact disk.</param>
    public static int DiskWorkspaceLength<T>(Shape2 shape, NeighborhoodOp operation, uint radius,
        bool approximate = false) where T : unmanaged
    {
        var call = DiskCall<T>(shape, operation, radius, approximate);
        call.C = 1;
        return RunRegion(&call);
    }

    /// <summary>Filter a scalar image with a Euclidean disk or a directional approximation and zero exterior.</summary>
    /// <param name="shape">Image dimensions in YX order.</param>
    /// <param name="src">Active input samples in row-major order, without pool padding.</param>
    /// <param name="operation">Minimum, maximum, dilation, opening, closing or a top hat.</param>
    /// <param name="radius">Radius in pixels from zero through 32.</param>
    /// <param name="scratch">Disjoint samples counted by DiskWorkspaceLength.</param>
    /// <param name="dst">Disjoint writable result for the active samples.</param>
    /// <param name="approximate">Use directional passes with discrete anchors instead of the exact disk.</param>
    public static void DiskInto<T>(Shape2 shape, ReadOnlySpan<T> src, NeighborhoodOp operation,
        uint radius, Span<T> scratch, Span<T> dst, bool approximate = false) where T : unmanaged
    {
        var call = DiskCall<T>(shape, operation, radius, approximate);
        OneImage(&call, src, dst, scratch);
    }

    private static int Footprint<T>(Shape2 shape, ReadOnlySpan<T> src, NeighborhoodOp operation,
        ReadOnlySpan<int> offsets, Span<T> scratch, Span<T> dst, Boundary boundary, double cval,
        RegionOp op, bool query) where T : unmanaged
    {
        var call = RegionFor<T>(Rows(shape), op);
        call.A = (byte)operation;
        call.B = (byte)boundary;
        call.Real[1] = cval;
        fixed (int* p = offsets)
        {
            call.Weights = Loan.Of(p, offsets.Length);
            if (query)
            {
                call.C = 1;
                return RunRegion(&call);
            }
            OneImage(&call, src, dst, scratch);
            return 0;
        }
    }

    /// <summary>Apply an anchored rectangular minimum, maximum, dilation or compound morphological filter.</summary>
    /// <param name="shape">Image dimensions in YX order.</param>
    /// <param name="src">Active input samples in row-major order, without pool padding.</param>
    /// <param name="operation">Neighborhood statistic or morphological operation.</param>
    /// <param name="size">Rectangle height and width.</param>
    /// <param name="anchorY">Zero-based row of the anchor inside the rectangle.</param>
    /// <param name="anchorX">Zero-based column of the anchor inside the rectangle.</param>
    /// <param name="scratch">Six times the longer side in samples.</param>
    /// <param name="dst">Disjoint writable result for the active samples.</param>
    /// <param name="boundary">Extension at physical image edges.</param>
    /// <param name="cval">Exterior value for constant extension.</param>
    public static void RectangleInto<T>(Shape2 shape, ReadOnlySpan<T> src, NeighborhoodOp operation,
        Shape2 size, uint anchorY, uint anchorX, Span<T> scratch, Span<T> dst,
        Boundary boundary = Boundary.Zero, double cval = 0) where T : unmanaged
    {
        ReadOnlySpan<int> spec = stackalloc int[4] { checked((int)size.Height), checked((int)size.Width),
            checked((int)anchorY), checked((int)anchorX) };
        Footprint(shape, src, operation, spec, scratch, dst, boundary, cval, RegionOp.Rectangle2, false);
    }

    /// <summary>Count scratch samples for an explicit list of pixel offsets.</summary>
    /// <param name="shape">Image dimensions in YX order.</param>
    /// <param name="operation">Neighborhood statistic or morphological operation.</param>
    /// <param name="offsets">Flattened list of signed row and column offsets, one pair per sample.</param>
    /// <param name="boundary">Extension at physical image edges.</param>
    /// <param name="cval">Exterior value for constant extension.</param>
    public static int NeighborhoodWorkspaceLength<T>(Shape2 shape, NeighborhoodOp operation,
        ReadOnlySpan<int> offsets, Boundary boundary = Boundary.Zero, double cval = 0) where T : unmanaged
        => Footprint<T>(shape, default, operation, offsets, default, default, boundary, cval,
            RegionOp.Neighborhood2, true);

    /// <summary>Apply a rank or morphological filter using the listed offsets around each pixel.</summary>
    /// <param name="shape">Image dimensions in YX order.</param>
    /// <param name="src">Active input samples in row-major order, without pool padding.</param>
    /// <param name="operation">Neighborhood statistic or morphological operation.</param>
    /// <param name="offsets">Flattened list of signed row and column offsets, one pair per sample.</param>
    /// <param name="scratch">Disjoint samples counted by NeighborhoodWorkspaceLength.</param>
    /// <param name="dst">Disjoint writable result for the active samples.</param>
    /// <param name="boundary">Extension at physical image edges.</param>
    /// <param name="cval">Exterior value for constant extension.</param>
    public static void NeighborhoodInto<T>(Shape2 shape, ReadOnlySpan<T> src, NeighborhoodOp operation,
        ReadOnlySpan<int> offsets, Span<T> scratch, Span<T> dst,
        Boundary boundary = Boundary.Zero, double cval = 0) where T : unmanaged
        => Footprint(shape, src, operation, offsets, scratch, dst, boundary, cval,
            RegionOp.Neighborhood2, false);

    /// <summary>Compute a separable Gaussian partial of a Float32 or Float64 image.</summary>
    /// <param name="shape">Image dimensions in YX order.</param>
    /// <param name="src">Active input samples in row-major order, without pool padding.</param>
    /// <param name="sigma">Nonnegative scales in YX order. Zero skips the axis.</param>
    /// <param name="orders">Derivative orders in YX order, each from zero through six. At least one must be positive.</param>
    /// <param name="scratch">One image of sample storage suffices.</param>
    /// <param name="dst">Disjoint writable result for the active samples.</param>
    /// <param name="boundary">Extension at physical image edges.</param>
    /// <param name="cval">Exterior value for constant extension.</param>
    public static void GaussianPartialInto<T>(Shape2 shape, ReadOnlySpan<T> src, ReadOnlySpan<double> sigma,
        ReadOnlySpan<byte> orders, Span<T> scratch, Span<T> dst,
        Boundary boundary = Boundary.Zero, double cval = 0) where T : unmanaged
    {
        if (sigma.Length != 2 || orders.Length != 2) throw new ArgumentException("Expected YX pairs");
        var call = RegionFor<T>(Rows(shape), RegionOp.Partial2);
        (call.A, call.B) = (orders[0], orders[1]);
        call.Real[0] = (byte)boundary;
        call.Real[1] = cval;
        call.Real[2] = sigma[0];
        call.Real[3] = sigma[1];
        OneImage(&call, src, dst, scratch);
    }

    /// <summary>Find a half-open YX bounding rectangle for each positive label, indexed by label minus one.</summary>
    /// <param name="shape">Image dimensions in YX order.</param>
    /// <param name="labels">Input labels in row order, with zero for background.</param>
    /// <param name="starts">Inclusive YX pairs for present labels.</param>
    /// <param name="stops">Exclusive YX pairs for present labels.</param>
    /// <param name="present">One byte per label, one when present and zero otherwise.</param>
    public static void BoundingBoxesInto(Shape2 shape, ReadOnlySpan<uint> labels,
        Span<nint> starts, Span<nint> stops, Span<byte> present)
    {
        var call = RegionFor<uint>(Rows(shape), RegionOp.Boxes2);
        fixed (uint* p = labels)
        fixed (nint* a = starts, b = stops)
        fixed (byte* d = present)
        {
            call.Source = Loan.Of(p, labels.Length);
            call.Dst[0] = Loan.Of(a, starts.Length);
            call.Dst[1] = Loan.Of(b, stops.Length);
            call.Dst[2] = Loan.Of(d, present.Length);
            RunRegion(&call);
        }
    }

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_sample_f32(ulong d, ulong h, ulong w, void* src, ulong n,
        ulong od, ulong oh, ulong ow, void* dst, ulong m, byte operation, byte order, byte mode,
        double fill, double* a, double* b, double* c);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_sample_f64(ulong d, ulong h, ulong w, void* src, ulong n,
        ulong od, ulong oh, ulong ow, void* dst, ulong m, byte operation, byte order, byte mode,
        double fill, double* a, double* b, double* c);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_spline_f32(ulong d, ulong h, ulong w, void* src, ulong n,
        ulong od, ulong oh, ulong ow, void* dst, ulong m, byte operation, byte order, byte mode,
        double fill, double* a, double* b, double* c, byte rank, double* work, ulong length);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_spline_f64(ulong d, ulong h, ulong w, void* src, ulong n,
        ulong od, ulong oh, ulong ow, void* dst, ulong m, byte operation, byte order, byte mode,
        double fill, double* a, double* b, double* c, byte rank, double* work, ulong length);

    /// <summary>Sample a Float32 or Float64 image at fractional coordinates with constant exterior.</summary>
    /// <param name="shape">Image dimensions in YX order.</param>
    /// <param name="src">Active input samples in row-major order, without pool padding.</param>
    /// <param name="y">Row positions, one per output.</param>
    /// <param name="x">Column positions, one per output.</param>
    /// <param name="order">Zero for nearest, one for linear or two through five for spline interpolation.</param>
    /// <param name="scratch">Empty for orders zero and one. Otherwise provide one double per input pixel for spline coefficients.</param>
    /// <param name="dst">Disjoint writable result for the active samples.</param>
    /// <param name="background">Value returned outside the image.</param>
    public static void SampleInto<T>(Shape2 shape, ReadOnlySpan<T> src, ReadOnlySpan<double> y,
        ReadOnlySpan<double> x, int order, Span<double> scratch, Span<T> dst,
        double background = 0) where T : unmanaged
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        if (typeof(T) != typeof(float) && typeof(T) != typeof(double)) throw new NotSupportedException();
        if (x.Length != dst.Length || y.Length != dst.Length || dst.IsEmpty || (uint)order > 5 ||
            (order < 2 && !scratch.IsEmpty)) throw new ArgumentException("Check coordinates, order and scratch");
        ulong n = (ulong)src.Length, m = (ulong)dst.Length, k = (ulong)scratch.Length;
        ulong h = shape.Height, w = shape.Width;
        byte o = (byte)order;
        fixed (T* p = src, q = dst)
        fixed (double* a = y, b = x, t = scratch)
        {
            bool single = typeof(T) == typeof(float);
            int status = order < 2
                ? single ? cp_v1_sample_f32(1,h,w,p,n,1,1,m,q,m,3,o,0,background,null,a,b)
                         : cp_v1_sample_f64(1,h,w,p,n,1,1,m,q,m,3,o,0,background,null,a,b)
                : single ? cp_v1_spline_f32(1,h,w,p,n,1,1,m,q,m,3,o,0,background,null,a,b,2,t,k)
                         : cp_v1_spline_f64(1,h,w,p,n,1,1,m,q,m,3,o,0,background,null,a,b,2,t,k);
            Check(status);
        }
    }
}

/// <summary>Choose a rank or morphological operation for a flat neighborhood.</summary>
public enum NeighborhoodOp : byte
{
    /// <summary>Middle sample of the ordered footprint.</summary>
    Median,
    /// <summary>Smallest sampled value.</summary>
    Minimum,
    /// <summary>Largest sampled value.</summary>
    Maximum,
    /// <summary>Maximum over reflected offsets.</summary>
    Dilation,
    /// <summary>Erosion followed by dilation.</summary>
    Opening,
    /// <summary>Dilation followed by erosion.</summary>
    Closing,
    /// <summary>Subtract the opening from the input.</summary>
    WhiteTophat,
    /// <summary>Subtract the input from its closing.</summary>
    BlackTophat,
}
