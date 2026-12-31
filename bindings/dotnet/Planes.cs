using System;
using System.Runtime.InteropServices;

namespace ChunkProcessing;

/// <summary>Specify the positive dimensions of a plane in height, width order. X is contiguous.</summary>
/// <param name="Height">Rows along Y.</param>
/// <param name="Width">Contiguous samples per row along X.</param>
public readonly record struct Shape2(ulong Height, ulong Width);
/// <summary>Spatial sampling between grid locations.</summary>
public enum Interpolation
{
    /// <summary>Select the closest grid point.</summary>
    Nearest = 0,
    /// <summary>Interpolate between adjacent grid points.</summary>
    Linear = 1,
}
/// <summary>Describe the workspace for signed distances using the field length in elements, line storage in bytes and its alignment.</summary>
/// <param name="FieldLength">Number of double elements required in the distance field.</param>
/// <param name="LineBytes">Total line workspace in bytes, including any external plane table.</param>
/// <param name="LineAlignment">Required alignment of the line buffer in bytes.</param>
public readonly record struct DistanceScratch(int FieldLength, int LineBytes, int LineAlignment);

public static unsafe partial class Native
{
    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_distance_scratch(ulong depth, ulong height, ulong width,
        uint maxOutputDepth, uint radius, ulong* triple);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_signed_distance_slab(ulong depth, ulong height, ulong width,
        uint radius, PlaneDescriptor* masks, ulong n, PlaneDescriptor* outputs, ulong count,
        double* field, ulong elements, byte* line, ulong bytes);

    private const int InlinePlanes = 64;
    private static int TableBytes(ulong count) => count <= InlinePlanes ? 0
        : checked((int)count * (sizeof(PlaneDescriptor) + sizeof(GCHandle)));

    /// <summary>Get workspace requirements for a signed distance slab including plane descriptors where needed.</summary>
    /// <param name="shape">Logical depth, height and width in pixels, including planes outside this call.</param>
    /// <param name="maxOutputDepth">Largest number of consecutive result planes per call.</param>
    /// <param name="radius">Positive band radius. Distances at or beyond this cutoff become NaN.</param>
    public static DistanceScratch DistanceScratchFor(Shape3 shape, uint maxOutputDepth, uint radius)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        ulong* triple = stackalloc ulong[3];
        Check(cp_v1_distance_scratch(shape.Depth, shape.Height, shape.Width, maxOutputDepth, radius, triple));
        ulong inputs = Math.Min(shape.Depth, maxOutputDepth + 2UL * radius);
        ulong outputs = Math.Min(shape.Depth, maxOutputDepth);
        int bytes = checked((int)triple[1] + TableBytes(inputs + outputs));
        return new(checked((int)triple[0]), bytes, checked((int)triple[2]));
    }

    /// <summary>Write banded signed distances from mask planes into independent output planes. Use DistanceScratchFor to size storage.</summary>
    /// <param name="shape">Logical depth, height and width in pixels, including planes outside this call.</param>
    /// <param name="radius">Positive band radius. Distances at or beyond this cutoff become NaN.</param>
    /// <param name="masks">Borrowed byte masks including the required clipped Z support.</param>
    /// <param name="outputs">Independent writable Float32 planes in increasing global Z.</param>
    /// <param name="field">Reusable Float64 field sized by DistanceScratchFor.</param>
    /// <param name="lineScratch">Aligned byte workspace using LineBytes and LineAlignment from DistanceScratchFor.</param>
    public static void SignedDistanceSlabInto(Shape3 shape, uint radius, ReadOnlySpan<Plane> masks,
        ReadOnlySpan<Plane> outputs, Span<double> field, Span<byte> lineScratch)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        if (masks.IsEmpty || outputs.IsEmpty || masks.Length < outputs.Length ||
            (ulong)masks.Length > shape.Depth || radius == 0)
            throw new ArgumentException("Invalid distance window.");
        int n = checked(masks.Length + outputs.Length);
        int metadata = TableBytes((ulong)n);
        if (lineScratch.Length < metadata) throw new ArgumentException("Insufficient line workspace.");
        // Large windows use caller memory instead of an unbounded stack or
        // a pooled array. Check aliases before storing even the first handle.
        Span<byte> extra = default;
        if (metadata != 0)
        {
            fixed (byte* line = lineScratch)
                if (((nuint)line & 7) != 0) throw new ArgumentException("Unaligned line workspace.");
            int numericalBytes = checked(24 * (int)Math.Max((ulong)masks.Length, Math.Max(shape.Height, shape.Width)));
            if (lineScratch.Length - metadata < numericalBytes)
                throw new ArgumentException("Insufficient line workspace.");
            extra = lineScratch.Slice(numericalBytes, metadata);
            if (MemoryMarshal.Cast<byte, double>(lineScratch).Overlaps(field))
                throw new ArgumentException("Overlapping field and descriptor workspace.");
            CheckTableStorage(lineScratch, masks);
            CheckTableStorage(lineScratch, outputs);
            lineScratch = lineScratch[..numericalBytes];
        }
        int split = masks.Length;
        int inputs = 0, results = 0;
        Span<PlaneDescriptor> table = metadata == 0 ? stackalloc PlaneDescriptor[n]
            : MemoryMarshal.Cast<byte, PlaneDescriptor>(extra[..(n * sizeof(PlaneDescriptor))]);
        Span<GCHandle> pins = metadata == 0 ? stackalloc GCHandle[n]
            : MemoryMarshal.Cast<byte, GCHandle>(extra[(n * sizeof(PlaneDescriptor))..]);
        fixed (PlaneDescriptor* p = table)
        fixed (double* f = field)
        fixed (byte* line = lineScratch)
        {
            try
            {
                Pin(masks, 1, p, pins, ref inputs);
                Pin(outputs, sizeof(float), p + split, pins[split..], ref results);
                Check(cp_v1_signed_distance_slab(shape.Depth, shape.Height, shape.Width, radius,
                    p, (ulong)masks.Length, p + split, (ulong)outputs.Length,
                    f, (ulong)field.Length, line, (ulong)lineScratch.Length));
            }
            finally
            {
                while (results > 0) pins[split + --results].Free();
                while (inputs > 0) pins[--inputs].Free();
                extra.Clear();
            }
        }
    }

    private static void CheckTableStorage(Span<byte> table, ReadOnlySpan<Plane> planes)
    {
        foreach (ref readonly var p in planes)
            if (!p.InBounds || table.Overlaps(p.Storage.AsSpan(p.ByteOffset, p.ByteLength)))
                throw new ArgumentException("Invalid plane or overlapping descriptor workspace.");
    }

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_stencil_f32(ulong depth, ulong height, ulong width, ulong z,
        int op, PlaneDescriptor* src, ulong count, PlaneDescriptor* outputs, ulong components);

    private static PlaneDescriptor Target(float* p, int length, ulong z) =>
        new() { Data = (IntPtr)p, Length = (ulong)length, Z = z };

    private static void Stencil(Shape3 shape, ulong z, int op, ReadOnlySpan<Plane> src,
        PlaneDescriptor* dst, ulong components)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        if (src.Length is < 1 or > 3) throw new ArgumentException("Expected 1 to 3 source planes.");
        PlaneDescriptor* table = stackalloc PlaneDescriptor[3];
        Span<GCHandle> pins = stackalloc GCHandle[3];
        int pinned = 0;
        try
        {
            Pin(src, sizeof(float), table, pins, ref pinned);
            Check(cp_v1_stencil_f32(shape.Depth, shape.Height, shape.Width, z, op, table,
                (ulong)src.Length, dst, components));
        }
        finally
        {
            while (pinned > 0) pins[--pinned].Free();
        }
    }

    /// <summary>Measure edge strength on one XY plane using the normalized 3D Sobel gradient and zero outside the volume.</summary>
    /// <param name="shape">Logical depth, height and width in pixels, including planes outside this call.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="src">Ordered borrowed XY planes covering the clipped input range. Each Z is global.</param>
    /// <param name="dst">Writable result, disjoint from the inputs and workspace.</param>
    public static void SobelMagnitudePlaneInto(Shape3 shape, ulong z, ReadOnlySpan<Plane> src, Span<float> dst)
    {
        fixed (float* p = dst)
        {
            var output = Target(p, dst.Length, z);
            Stencil(shape, z, 0, src, &output, 1);
        }
    }

    private static int StencilOp(int op, PlaneBoundary boundary) => boundary switch
    {
        PlaneBoundary.Zero => op,
        PlaneBoundary.Replicate => op + 3,
        _ => throw new ArgumentOutOfRangeException(nameof(boundary))
    };

    /// <summary>Estimate the X, Y and Z components of the intensity gradient on one plane of a smoothed volume. A unit rise along X gives an interior X component of +1. The default XY exterior is zero.</summary>
    /// <param name="shape">Logical depth, height and width in pixels, including planes outside this call.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="smoothed">Ordered smoothed XY planes including the required neighbors.</param>
    /// <param name="dx">Writable X derivative, one value per output sample.</param>
    /// <param name="dy">Writable Y derivative, one value per output sample.</param>
    /// <param name="dz">Writable Z derivative, one value per output sample.</param>
    public static void GradientPlaneInto(Shape3 shape, ulong z, ReadOnlySpan<Plane> smoothed,
        Span<float> dx, Span<float> dy, Span<float> dz)
        => GradientPlaneInto(shape, z, smoothed, PlaneBoundary.Zero, dx, dy, dz);

    /// <summary>Estimate the X, Y and Z components of the intensity gradient on one plane of a smoothed volume. A unit rise along X gives an interior X component of +1. The default XY exterior is zero.</summary>
    /// <param name="shape">Logical depth, height and width in pixels, including planes outside this call.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="smoothed">Ordered smoothed XY planes including the required neighbors.</param>
    /// <param name="boundary">How to extend the image at a physical XY edge.</param>
    /// <param name="dx">Writable X derivative, one value per output sample.</param>
    /// <param name="dy">Writable Y derivative, one value per output sample.</param>
    /// <param name="dz">Writable Z derivative, one value per output sample.</param>
    /// <param name="cval">Finite sample for constant XY extension.</param>
    public static void GradientPlaneInto(Shape3 shape, ulong z, ReadOnlySpan<Plane> smoothed,
        PlaneBoundary boundary, Span<float> dx, Span<float> dy, Span<float> dz, float cval = 0)
    {
        if (boundary is not (PlaneBoundary.Zero or PlaneBoundary.Replicate))
        {
            if ((ulong)dx.Length != checked(shape.Height * shape.Width)) throw new ArgumentException("Expected one plane.");
            GradientWindowInto(shape, smoothed, z, dx, dy, dz, boundary, default, cval);
            return;
        }
        fixed (float* x = dx, y = dy, v = dz)
        {
            PlaneDescriptor* outputs = stackalloc PlaneDescriptor[] {
                Target(x, dx.Length, z), Target(y, dy.Length, z), Target(v, dz.Length, z)
            };
            Stencil(shape, z, StencilOp(1, boundary), smoothed, outputs, 3);
        }
    }

    /// <summary>Compute the Hessian on one plane of a smoothed volume to measure local curvature. Write its components in XX, XY, XZ, YY, YZ and ZZ order. The default XY exterior is zero.</summary>
    /// <param name="shape">Logical depth, height and width in pixels, including planes outside this call.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="smoothed">Ordered smoothed XY planes including the required neighbors.</param>
    /// <param name="xx">Writable XX component, one entry per symmetric matrix.</param>
    /// <param name="xy">Writable XY component, one entry per symmetric matrix.</param>
    /// <param name="xz">Writable XZ component, one entry per symmetric matrix.</param>
    /// <param name="yy">Writable YY component, one entry per symmetric matrix.</param>
    /// <param name="yz">Writable YZ component, one entry per symmetric matrix.</param>
    /// <param name="zz">Writable ZZ component, one entry per symmetric matrix.</param>
    public static void HessianPlaneInto(Shape3 shape, ulong z, ReadOnlySpan<Plane> smoothed,
        Span<float> xx, Span<float> xy, Span<float> xz, Span<float> yy, Span<float> yz, Span<float> zz)
        => HessianPlaneInto(shape, z, smoothed, PlaneBoundary.Zero, xx, xy, xz, yy, yz, zz);

    /// <summary>Compute the Hessian on one plane of a smoothed volume to measure local curvature. Write its components in XX, XY, XZ, YY, YZ and ZZ order. The default XY exterior is zero.</summary>
    /// <param name="shape">Logical depth, height and width in pixels, including planes outside this call.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="smoothed">Ordered smoothed XY planes including the required neighbors.</param>
    /// <param name="boundary">How to extend the image at a physical XY edge.</param>
    /// <param name="xx">Writable XX component, one entry per symmetric matrix.</param>
    /// <param name="xy">Writable XY component, one entry per symmetric matrix.</param>
    /// <param name="xz">Writable XZ component, one entry per symmetric matrix.</param>
    /// <param name="yy">Writable YY component, one entry per symmetric matrix.</param>
    /// <param name="yz">Writable YZ component, one entry per symmetric matrix.</param>
    /// <param name="zz">Writable ZZ component, one entry per symmetric matrix.</param>
    /// <param name="cval">Finite sample for constant XY extension.</param>
    public static void HessianPlaneInto(Shape3 shape, ulong z, ReadOnlySpan<Plane> smoothed,
        PlaneBoundary boundary, Span<float> xx, Span<float> xy, Span<float> xz, Span<float> yy, Span<float> yz, Span<float> zz, float cval = 0)
    {
        if (boundary is not (PlaneBoundary.Zero or PlaneBoundary.Replicate))
        {
            if ((ulong)xx.Length != checked(shape.Height * shape.Width)) throw new ArgumentException("Expected one plane.");
            HessianWindowInto(shape, smoothed, z, xx, xy, xz, yy, yz, zz, boundary, default, cval);
            return;
        }
        fixed (float* a = xx, b = xy, c = xz, d = yy, e = yz, f = zz)
        {
            PlaneDescriptor* outputs = stackalloc PlaneDescriptor[] {
                Target(a, xx.Length, z), Target(b, xy.Length, z), Target(c, xz.Length, z),
                Target(d, yy.Length, z), Target(e, yz.Length, z), Target(f, zz.Length, z)
            };
            Stencil(shape, z, StencilOp(2, boundary), smoothed, outputs, 6);
        }
    }

    /// <summary>Compute the Laplacian on one XY plane by summing the three axial second differences. The default XY exterior is zero.</summary>
    /// <param name="shape">Logical depth, height and width in pixels, including planes outside this call.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="smoothed">Ordered smoothed XY planes including the required neighbors.</param>
    /// <param name="dst">Writable result, disjoint from the inputs and workspace.</param>
    public static void LaplacianPlaneInto(Shape3 shape, ulong z, ReadOnlySpan<Plane> smoothed, Span<float> dst)
        => LaplacianPlaneInto(shape, z, smoothed, PlaneBoundary.Zero, dst);

    /// <summary>Compute the Laplacian on one XY plane by summing the three axial second differences. The default XY exterior is zero.</summary>
    /// <param name="shape">Logical depth, height and width in pixels, including planes outside this call.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="smoothed">Ordered smoothed XY planes including the required neighbors.</param>
    /// <param name="boundary">How to extend the image at a physical XY edge.</param>
    /// <param name="dst">Writable result, disjoint from the inputs and workspace.</param>
    /// <param name="cval">Finite sample for constant XY extension.</param>
    public static void LaplacianPlaneInto(Shape3 shape, ulong z, ReadOnlySpan<Plane> smoothed,
        PlaneBoundary boundary, Span<float> dst, float cval = 0)
    {
        if (boundary is not (PlaneBoundary.Zero or PlaneBoundary.Replicate))
        {
            if ((ulong)dst.Length != checked(shape.Height * shape.Width)) throw new ArgumentException("Expected one plane.");
            LaplacianWindowInto(shape, smoothed, z, dst, boundary, default, cval);
            return;
        }
        fixed (float* p = dst)
        {
            var output = Target(p, dst.Length, z);
            Stencil(shape, z, StencilOp(3, boundary), smoothed, &output, 1);
        }
    }
}
