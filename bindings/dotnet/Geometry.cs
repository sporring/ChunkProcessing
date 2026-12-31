using System;
using System.Runtime.InteropServices;

namespace ChunkProcessing;

/// <summary>A Cartesian location in voxel coordinates.</summary>
/// <param name="X">Column coordinate.</param>
/// <param name="Y">Row coordinate.</param>
/// <param name="Z">Plane coordinate.</param>
[StructLayout(LayoutKind.Sequential)]
public readonly record struct Point3(double X, double Y, double Z);

/// <summary>One ordered triangle in an isosurface, stored as nine consecutive doubles.</summary>
/// <param name="A">First vertex.</param>
/// <param name="B">Second vertex in winding order.</param>
/// <param name="C">Third vertex in winding order.</param>
[StructLayout(LayoutKind.Sequential)]
public readonly record struct Triangle(Point3 A, Point3 B, Point3 C);

/// <summary>Progress through one pair of planes. Process the written prefix before resuming.</summary>
/// <param name="Written">Number of triangles written.</param>
/// <param name="NextCell">First unprocessed cell on this pair, or null when complete.</param>
public readonly record struct MeshBatch(int Written, ulong? NextCell);

/// <summary>One physical boundary of the measured image.</summary>
public enum SurfaceFace
{
    /// <summary>First column.</summary>
    MinX = 1,
    /// <summary>Last column.</summary>
    MaxX = 2,
    /// <summary>First row.</summary>
    MinY = 3,
    /// <summary>Last row.</summary>
    MaxY = 4,
    /// <summary>First plane.</summary>
    MinZ = 5,
    /// <summary>Last plane.</summary>
    MaxZ = 6
}

public static unsafe partial class Native
{
    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_surface_plane(ulong kind, ulong height, ulong width,
        void* lower, ulong nl, void* upper, ulong nu, Point3* origin, double iso,
        ulong mode, ulong firstCell, Triangle* dst, ulong capacity, ulong* progress);

    private static MeshBatch SurfaceBatch<T>(Shape2 shape, ReadOnlySpan<T> lower,
        ReadOnlySpan<T> upper, Point3 origin, double iso, ulong mode, ulong firstCell,
        Span<Triangle> dst) where T : unmanaged
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        ulong kind = ScalarKind<T>();
        if (kind > 8) throw new NotSupportedException("Mesh extraction supports integers up to 32 bits.");
        ulong* progress = stackalloc ulong[2];
        fixed (T* a = lower, b = upper)
        fixed (Triangle* output = dst)
            Check(cp_v1_surface_plane(kind, shape.Height, shape.Width, a, (ulong)lower.Length,
                b, (ulong)upper.Length, &origin, iso, mode, firstCell, output, (ulong)dst.Length, progress));
        return new MeshBatch(checked((int)progress[0]), progress[1] == ulong.MaxValue ? null : progress[1]);
    }

    /// <summary>Extract an open isosurface from two adjacent planes without exterior samples.
    /// Discard this batch if a nonfinite sample is encountered.</summary>
    /// <typeparam name="T">8–32 bit integers, Single or Double.</typeparam>
    /// <param name="shape">Height and width of each contiguous plane.</param>
    /// <param name="lower">Active samples of the lower plane.</param>
    /// <param name="upper">Active samples of the next plane at Z + 1.</param>
    /// <param name="origin">Global integral XYZ location of the first lower sample.</param>
    /// <param name="iso">Finite level. Values at or above it are inside.</param>
    /// <param name="firstCell">Zero initially, then NextCell for this pair.</param>
    /// <param name="dst">Caller-owned storage for at least 12 triangles, disjoint from both planes.</param>
    /// <returns>Written prefix length and a continuation if any cells remain.</returns>
    public static MeshBatch MarchingTetrahedraPlaneInto<T>(Shape2 shape, ReadOnlySpan<T> lower,
        ReadOnlySpan<T> upper, Point3 origin, double iso, ulong firstCell, Span<Triangle> dst)
        where T : unmanaged => SurfaceBatch(shape, lower, upper, origin, iso, 0, firstCell, dst);

    /// <summary>Generate only the extra triangles that close one boundary strip for display.
    /// Keep these separate from measured surface area. Discard failed batches.</summary>
    /// <typeparam name="T">8–32 bit integers, Single or Double.</typeparam>
    /// <param name="shape">Height and width of each contiguous plane.</param>
    /// <param name="lower">Active samples of the lower plane.</param>
    /// <param name="upper">Active samples of the next plane at Z + 1.</param>
    /// <param name="origin">Global integral XYZ location of the first lower sample.</param>
    /// <param name="iso">Finite level. Values at or above it are inside.</param>
    /// <param name="face">Global boundary to clip. Use MinZ only on the first pair and MaxZ only on the last.</param>
    /// <param name="firstCell">Zero initially, then NextCell for this pair and face.</param>
    /// <param name="dst">Caller-owned storage for at least four triangles, disjoint from both planes.</param>
    /// <returns>Written prefix length and a continuation if any cells remain.</returns>
    public static MeshBatch SurfaceCapsPlaneInto<T>(Shape2 shape, ReadOnlySpan<T> lower,
        ReadOnlySpan<T> upper, Point3 origin, double iso, SurfaceFace face, ulong firstCell,
        Span<Triangle> dst) where T : unmanaged
    {
        if (face is < SurfaceFace.MinX or > SurfaceFace.MaxZ) throw new ArgumentOutOfRangeException(nameof(face));
        return SurfaceBatch(shape, lower, upper, origin, iso, (ulong)face, firstCell, dst);
    }

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_marching_tetrahedra_plane(ulong kind, ulong height, ulong width,
        void* lower, ulong nl, void* upper, ulong nu, Point3* origins, double iso,
        ulong firstCell, Triangle* dst, ulong capacity, ulong* progress);

    /// <summary>Reproduce zero-padded extraction with the original winding and midpoint rule.
    /// Each cell is split into six tetrahedra. Supply at most one empty plane, at a physical Z face.
    /// Discard this batch if a nonfinite sample is encountered.</summary>
    /// <typeparam name="T">Signed or unsigned 8, 16 or 32-bit integer, Single or Double.</typeparam>
    /// <param name="shape">Height and width of each plane, with X contiguous.</param>
    /// <param name="lower">Lower plane, or empty for the exterior before the first plane.</param>
    /// <param name="upper">Upper plane, or empty for the exterior after the last plane.</param>
    /// <param name="lowerOrigin">Integral global XYZ coordinates of the lower plane's first sample, even for an exterior plane.</param>
    /// <param name="upperOrigin">Integral global XYZ coordinates of the upper plane's first sample, including exterior planes.</param>
    /// <param name="iso">Finite level. Samples at or above this value are inside.</param>
    /// <param name="firstCell">Zero initially. Supply the returned NextCell to resume on the same pair.</param>
    /// <param name="dst">Caller-owned buffer of at least 12 triangles. Keep it separate from both inputs.</param>
    /// <returns>Written prefix length and a continuation if any cells remain.</returns>
    public static MeshBatch MarchingTetrahedraPaddedPlaneInto<T>(Shape2 shape,
        ReadOnlySpan<T> lower, ReadOnlySpan<T> upper, Point3 lowerOrigin, Point3 upperOrigin,
        double iso, ulong firstCell, Span<Triangle> dst) where T : unmanaged
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        ulong kind = ScalarKind<T>();
        if (kind > 8) throw new NotSupportedException("Mesh extraction supports integers up to 32 bits.");
        Point3* origins = stackalloc Point3[2] { lowerOrigin, upperOrigin };
        ulong* progress = stackalloc ulong[2];
        fixed (T* a = lower, b = upper)
        fixed (Triangle* output = dst)
            Check(cp_v1_marching_tetrahedra_plane(kind, shape.Height, shape.Width,
                a, (ulong)lower.Length, b, (ulong)upper.Length, origins, iso,
                firstCell, output, (ulong)dst.Length, progress));
        return new MeshBatch(checked((int)progress[0]), progress[1] == ulong.MaxValue ? null : progress[1]);
    }

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_surface_area(Triangle* triangles, ulong count,
        double xUnit, double yUnit, double zUnit, double* area);

    /// <summary>Measure the physical surface area of a batch of triangles in voxel coordinates.</summary>
    /// <param name="triangles">Active triangle prefix only.</param>
    /// <param name="xUnit">Positive finite width of a voxel.</param>
    /// <param name="yUnit">Positive finite height of a voxel.</param>
    /// <param name="zUnit">Positive finite distance between planes.</param>
    /// <returns>Sum of triangle areas in squared physical units. Empty input gives zero.</returns>
    public static double SurfaceArea(ReadOnlySpan<Triangle> triangles, double xUnit, double yUnit, double zUnit)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        double area;
        fixed (Triangle* input = triangles)
            Check(cp_v1_surface_area(input, (ulong)triangles.Length, xUnit, yUnit, zUnit, &area));
        return area;
    }
}
