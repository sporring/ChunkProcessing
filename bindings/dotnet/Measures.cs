using System;
using System.Runtime.InteropServices;

namespace ChunkProcessing;

public static unsafe partial class Native
{
    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_length(ulong dim, void* lines, ulong count,
        double dx, double dy, double dz, double* length);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_binary_volume(ulong packed, void* data, ulong count,
        ulong depth, ulong height, ulong width, double dx, double dy, double dz, double* volume);

    /// <summary>Measure the physical distance between the endpoints of an XY segment.</summary>
    /// <param name="line">Finite endpoints in pixel coordinates.</param>
    /// <param name="spacing">Positive finite sample sizes in XY order.</param>
    public static double Length(this Line2 line, Point2 spacing)
        => Length(new ReadOnlySpan<Line2>(in line), spacing);

    /// <summary>Measure the physical distance between the endpoints of an XYZ segment.</summary>
    /// <param name="line">Finite endpoints in voxel coordinates.</param>
    /// <param name="spacing">Positive finite sample sizes in XYZ order.</param>
    public static double Length(this Line3 line, Point3 spacing)
        => Length(new ReadOnlySpan<Line3>(in line), spacing);

    /// <summary>Sum physical segment lengths without connecting separate parts of an XY curve.</summary>
    /// <param name="lines">Active segment prefix. An empty span gives zero.</param>
    /// <param name="spacing">Positive finite sample sizes in XY order.</param>
    public static double Length(ReadOnlySpan<Line2> lines, Point2 spacing)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        double result;
        fixed (Line2* data = lines)
            Check(cp_v1_length(2, data, (ulong)lines.Length, spacing.X, spacing.Y, 1, &result));
        return result;
    }

    /// <summary>Sum physical segment lengths without connecting separate parts of an XYZ curve.</summary>
    /// <param name="lines">Active segment prefix. An empty span gives zero.</param>
    /// <param name="spacing">Positive finite sample sizes in XYZ order.</param>
    public static double Length(ReadOnlySpan<Line3> lines, Point3 spacing)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        double result;
        fixed (Line3* data = lines)
            Check(cp_v1_length(3, data, (ulong)lines.Length, spacing.X, spacing.Y, spacing.Z, &result));
        return result;
    }

    /// <summary>Measure one triangle in squared physical units, independent of winding.</summary>
    /// <param name="triangle">Finite vertices in voxel coordinates.</param>
    /// <param name="spacing">Positive finite sample sizes in XYZ order.</param>
    public static double SurfaceArea(this Triangle triangle, Point3 spacing)
        => SurfaceArea(new ReadOnlySpan<Triangle>(in triangle), spacing);

    /// <summary>Sum the unsigned areas of all supplied triangles without adding boundary caps.</summary>
    /// <param name="triangles">Active face prefix. An empty span gives zero.</param>
    /// <param name="spacing">Positive finite sample sizes in XYZ order.</param>
    public static double SurfaceArea(ReadOnlySpan<Triangle> triangles, Point3 spacing)
        => SurfaceArea(triangles, spacing.X, spacing.Y, spacing.Z);

    /// <summary>Measure foreground volume in cubic physical units. Each nonzero byte counts as one voxel.</summary>
    /// <param name="mask">One byte per voxel, active span only.</param>
    /// <param name="shape">Depth, height and width in voxels.</param>
    /// <param name="spacing">Positive finite voxel sizes in XYZ order.</param>
    public static double Volume(ReadOnlySpan<byte> mask, Shape3 shape, Point3 spacing)
        => BinaryVolume(0, mask, shape, spacing);

    /// <summary>Measure foreground volume in cubic physical units directly from a packed mask.</summary>
    /// <param name="mask">Packed rows, low bit first, with zero high padding.</param>
    /// <param name="shape">Logical depth, height and width in voxels.</param>
    /// <param name="spacing">Positive finite voxel sizes in XYZ order.</param>
    public static double Volume(ReadOnlySpan<ulong> mask, Shape3 shape, Point3 spacing)
        => BinaryVolume(1, mask, shape, spacing);

    private static double BinaryVolume<T>(ulong packed, ReadOnlySpan<T> mask,
        Shape3 shape, Point3 spacing) where T : unmanaged
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        double result;
        fixed (T* data = mask)
            Check(cp_v1_binary_volume(packed, data, (ulong)mask.Length, shape.Depth,
                shape.Height, shape.Width, spacing.X, spacing.Y, spacing.Z, &result));
        return result;
    }
}
