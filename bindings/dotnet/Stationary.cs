using System;
using System.Runtime.InteropServices;

namespace ChunkProcessing;

/// <summary>A Cartesian location in a plane.</summary>
/// <param name="X">Column coordinate.</param>
/// <param name="Y">Row coordinate.</param>
[StructLayout(LayoutKind.Sequential)]
public readonly record struct Point2(double X, double Y);

/// <summary>A finite straight segment in the plane.</summary>
/// <param name="A">First endpoint.</param>
/// <param name="B">Second endpoint.</param>
[StructLayout(LayoutKind.Sequential)]
public readonly record struct Line2(Point2 A, Point2 B);

/// <summary>A finite straight segment in space.</summary>
/// <param name="A">First endpoint.</param>
/// <param name="B">Second endpoint.</param>
[StructLayout(LayoutKind.Sequential)]
public readonly record struct Line3(Point3 A, Point3 B);

/// <summary>Local curvature at a simultaneous zero of all three partials.</summary>
public enum CriticalKind : ulong
{
    /// <summary>Unspecified polarity. The Hessian classifier never emits this value.</summary>
    Unknown = 0,
    /// <summary>Negative definite Hessian.</summary>
    Maximum = 1,
    /// <summary>Positive definite Hessian.</summary>
    Minimum = 2,
    /// <summary>Mixed signs.</summary>
    Saddle = 3,
    /// <summary>At least one numerically zero eigenvalue.</summary>
    Degenerate = 4
}

/// <summary>A subpixel stationary point with descending Hessian eigenvalues.</summary>
/// <param name="Position">Global XYZ sample coordinates.</param>
/// <param name="Largest">Largest eigenvalue.</param>
/// <param name="Middle">Middle eigenvalue.</param>
/// <param name="Smallest">Smallest eigenvalue.</param>
/// <param name="Kind">Local curvature classification.</param>
[StructLayout(LayoutKind.Sequential)]
public readonly record struct CriticalPoint(Point3 Position, double Largest, double Middle, double Smallest, CriticalKind Kind);

/// <summary>Progress through a volume or cell layer.</summary>
/// <param name="Written">Number of initialized points.</param>
/// <param name="NextCell">Continuation on the same input or null on completion.</param>
public readonly record struct ExtremaBatch(int Written, ulong? NextCell);

/// <summary>Progress through two primitive lists in left-major order.</summary>
/// <param name="Written">Number of intersections in the output prefix.</param>
/// <param name="NextPair">Continuation on the same inputs or null on completion.</param>
public readonly record struct IntersectionBatch(int Written, ulong? NextPair);

public static unsafe partial class Native
{
    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_stationary(ulong kind, ulong depth, ulong height, ulong width,
        PlaneDescriptor* src, ulong count, ulong first, Point3* point, void* dst, ulong capacity, ulong* progress);

    private static ExtremaBatch Stationary<T>(Shape3 shape, ReadOnlySpan<T> src,
        ReadOnlySpan<Plane> planes, bool stream, ulong first, Point3* point, void* dst, int length) where T : unmanaged
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        ulong kind = ScalarKind<T>();
        if (kind > 8) throw new NotSupportedException();
        if (stream && planes.Length != 4) throw new ArgumentException("Supply four adjacent planes.");
        PlaneDescriptor* table = stackalloc PlaneDescriptor[4];
        Span<GCHandle> pins = stackalloc GCHandle[4];
        ulong* progress = stackalloc ulong[2];
        int pinned = 0;
        try
        {
            fixed (T* data = src)
            {
                if (stream) Pin(planes, sizeof(T), table, pins, ref pinned);
                else table[0] = new PlaneDescriptor { Data = (IntPtr)data, Length = (ulong)src.Length, Z = 0 };
                Check(cp_v1_stationary(kind, shape.Depth, shape.Height, shape.Width, table,
                    stream ? 4UL : 1UL, first, point, dst, (ulong)length, progress));
            }
            return point != null ? default :
                new ExtremaBatch(checked((int)progress[0]), progress[1] == ulong.MaxValue ? null : progress[1]);
        }
        finally
        {
            while (pinned > 0) pins[--pinned].Free();
        }
    }

    /// <summary>Find simultaneous zeros of the three centered partials and classify their Hessians.
    /// Cells require one real neighboring sample on each side. Discard failed batches.</summary>
    /// <typeparam name="T">8–32 bit integers, Single or Double.</typeparam>
    /// <param name="shape">Global ZYX dimensions.</param>
    /// <param name="src">Contiguous finite samples.</param>
    /// <param name="firstCell">Zero initially, then NextCell for this volume.</param>
    /// <param name="dst">Caller-owned storage for at least six hits.</param>
    /// <returns>Written prefix and next cell or null on completion.</returns>
    public static ExtremaBatch ExtremaInto<T>(Shape3 shape, ReadOnlySpan<T> src, ulong firstCell,
        Span<CriticalPoint> dst) where T : unmanaged
    {
        fixed (CriticalPoint* output = dst)
            return Stationary(shape, src, default, false, firstCell, null, output, dst.Length);
    }

    /// <summary>Find subpixel stationary points in the cells between planes z and z+1.</summary>
    /// <typeparam name="T">8–32 bit integers, Single or Double.</typeparam>
    /// <param name="shape">Global ZYX dimensions.</param>
    /// <param name="planes">Four borrowed full XY planes from z−1 through z+2.</param>
    /// <param name="z">Lower cell plane from 1 through depth−3.</param>
    /// <param name="firstCell">Zero initially, then NextCell for this layer.</param>
    /// <param name="dst">At least six records. Discard a failed batch.</param>
    /// <returns>Written prefix and next cell or null on completion.</returns>
    public static ExtremaBatch ExtremaPlaneInto<T>(Shape3 shape, ReadOnlySpan<Plane> planes, ulong z,
        ulong firstCell, Span<CriticalPoint> dst) where T : unmanaged
    {
        if (z == 0 || planes.Length != 4 || planes[0].Z != z - 1) throw new ArgumentException("Wrong cell layer.");
        fixed (CriticalPoint* output = dst)
            return Stationary<T>(shape, default, planes, true, firstCell, null, output, dst.Length);
    }

    /// <summary>Interpolate the six centered Hessian entries at a fractional location.</summary>
    /// <typeparam name="T">8–32 bit integers, Single or Double.</typeparam>
    /// <param name="shape">Global ZYX dimensions with at least four samples per axis.</param>
    /// <param name="src">Contiguous finite scalar samples.</param>
    /// <param name="point">Global XYZ coordinates within the one-sample interior.</param>
    /// <param name="dst">Six doubles in XX, XY, XZ, YY, YZ, ZZ order.</param>
    public static void HessianAtInto<T>(Shape3 shape, ReadOnlySpan<T> src, Point3 point,
        Span<double> dst) where T : unmanaged
    {
        fixed (double* output = dst)
            Stationary(shape, src, default, false, 0, &point, output, dst.Length);
    }

    /// <summary>Interpolate the Hessian directly from four adjacent planes.</summary>
    /// <typeparam name="T">8–32 bit integers, Single or Double.</typeparam>
    /// <param name="shape">Global ZYX dimensions.</param>
    /// <param name="planes">Four full XY planes starting one below the owning cell layer.</param>
    /// <param name="point">Global XYZ position. The last interior sample belongs to the previous cell.</param>
    /// <param name="dst">Six doubles in XX, XY, XZ, YY, YZ, ZZ order.</param>
    public static void HessianPlaneAtInto<T>(Shape3 shape, ReadOnlySpan<Plane> planes,
        Point3 point, Span<double> dst) where T : unmanaged
    {
        fixed (double* output = dst)
            Stationary<T>(shape, default, planes, true, 0, &point, output, dst.Length);
    }

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_matrix3(double* data, ulong count, ulong op, double* output);

    private static double Matrix3(ReadOnlySpan<double> matrix, ulong op)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        double result;
        fixed (double* p = matrix) Check(cp_v1_matrix3(p, (ulong)matrix.Length, op, &result));
        return result;
    }

    /// <summary>Compute the determinant of one real 3×3 matrix.</summary>
    /// <param name="matrix">Nine row-major entries or six symmetric upper triangle entries.</param>
    /// <returns>The signed volume scale.</returns>
    public static double Determinant(ReadOnlySpan<double> matrix) => Matrix3(matrix, 1);

    /// <summary>Sum the diagonal of one real 3×3 matrix.</summary>
    /// <param name="matrix">Nine row-major entries or six symmetric upper triangle entries.</param>
    /// <returns>The trace, equal to the Laplacian for a Hessian.</returns>
    public static double Trace(ReadOnlySpan<double> matrix) => Matrix3(matrix, 2);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_intersections(ulong mode, void* a, ulong na, void* b, ulong nb,
        ulong first, void* dst, ulong capacity, ulong* progress);

    private static IntersectionBatch Intersections<A, B, D>(ulong mode, ReadOnlySpan<A> a,
        ReadOnlySpan<B> b, ulong first, Span<D> dst) where A : unmanaged where B : unmanaged where D : unmanaged
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        ulong* progress = stackalloc ulong[2];
        fixed (A* x = a)
        fixed (B* y = b)
        fixed (D* output = dst)
            Check(cp_v1_intersections(mode, x, (ulong)a.Length, y, (ulong)b.Length, first,
                output, (ulong)dst.Length, progress));
        return new IntersectionBatch(checked((int)progress[0]), progress[1] == ulong.MaxValue ? null : progress[1]);
    }

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_transform_points(ulong dim, void* data, ulong n, double* rows, ulong length);

    private static void TransformVertices<T>(Span<T> vertices, ReadOnlySpan<double> rows, ulong dim) where T : unmanaged
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (T* p = vertices)
        fixed (double* m = rows)
            Check(cp_v1_transform_points(dim, p, (ulong)vertices.Length * (ulong)sizeof(T) / (8 * dim), m, (ulong)rows.Length));
    }

    /// <summary>Find XY crossings between two segment lists, skipping collinear pairs. Shared edges can yield repeated hits.</summary>
    /// <param name="a">Left list of Line2 primitives.</param>
    /// <param name="b">Right list of Line2 primitives in the same coordinates.</param>
    /// <param name="firstPair">Zero initially, then NextPair for these inputs.</param>
    /// <param name="dst">Nonempty disjoint result storage.</param>
    /// <returns>Written prefix and next pair or null on completion.</returns>
    public static IntersectionBatch IntersectLinesInto(ReadOnlySpan<Line2> a, ReadOnlySpan<Line2> b,
        ulong firstPair, Span<Point2> dst) => Intersections(1, a, b, firstPair, dst);

    /// <summary>Find transverse XYZ crossings of segments and triangular faces. Shared edges can yield repeated hits.</summary>
    /// <param name="a">Left list of Line3 primitives.</param>
    /// <param name="b">Right list of Triangle primitives in the same coordinates.</param>
    /// <param name="firstPair">Zero initially, then NextPair for these inputs.</param>
    /// <param name="dst">Nonempty disjoint result storage.</param>
    /// <returns>Written prefix and next pair or null on completion.</returns>
    public static IntersectionBatch IntersectLineSurfaceInto(ReadOnlySpan<Line3> a, ReadOnlySpan<Triangle> b,
        ulong firstPair, Span<Point3> dst) => Intersections(2, a, b, firstPair, dst);

    /// <summary>Find positive-length intersection segments of nonparallel triangular faces. Shared edges can yield repeated hits.</summary>
    /// <param name="a">Left list of Triangle primitives.</param>
    /// <param name="b">Right list of Triangle primitives in the same coordinates.</param>
    /// <param name="firstPair">Zero initially, then NextPair for these inputs.</param>
    /// <param name="dst">Nonempty disjoint result storage.</param>
    /// <returns>Written prefix and next pair or null on completion.</returns>
    public static IntersectionBatch IntersectSurfacesInto(ReadOnlySpan<Triangle> a, ReadOnlySpan<Triangle> b,
        ulong firstPair, Span<Line3> dst) => Intersections(3, a, b, firstPair, dst);

    /// <summary>Apply a Cartesian affine map to every vertex in place without reordering.</summary>
    /// <param name="vertices">Exclusive point, segment or triangle storage.</param>
    /// <param name="rows">Row-major 2×3 or 3×4 coefficients with translation last, disjoint from the vertices.</param>
    public static void TransformInPlace(Span<Point2> vertices, ReadOnlySpan<double> rows)
        => TransformVertices(vertices, rows, 2);

    /// <summary>Apply a Cartesian affine map to every vertex in place without reordering.</summary>
    /// <param name="vertices">Exclusive point, segment or triangle storage.</param>
    /// <param name="rows">Row-major 2×3 or 3×4 coefficients with translation last, disjoint from the vertices.</param>
    public static void TransformInPlace(Span<Line2> vertices, ReadOnlySpan<double> rows)
        => TransformVertices(vertices, rows, 2);

    /// <summary>Apply a Cartesian affine map to every vertex in place without reordering.</summary>
    /// <param name="vertices">Exclusive point, segment or triangle storage.</param>
    /// <param name="rows">Row-major 2×3 or 3×4 coefficients with translation last, disjoint from the vertices.</param>
    public static void TransformInPlace(Span<Point3> vertices, ReadOnlySpan<double> rows)
        => TransformVertices(vertices, rows, 3);

    /// <summary>Apply a Cartesian affine map to every vertex in place without reordering.</summary>
    /// <param name="vertices">Exclusive point, segment or triangle storage.</param>
    /// <param name="rows">Row-major 2×3 or 3×4 coefficients with translation last, disjoint from the vertices.</param>
    public static void TransformInPlace(Span<Line3> vertices, ReadOnlySpan<double> rows)
        => TransformVertices(vertices, rows, 3);

    /// <summary>Apply a Cartesian affine map to every vertex in place without reordering.</summary>
    /// <param name="vertices">Exclusive point, segment or triangle storage.</param>
    /// <param name="rows">Row-major 2×3 or 3×4 coefficients with translation last, disjoint from the vertices.</param>
    public static void TransformInPlace(Span<Triangle> vertices, ReadOnlySpan<double> rows)
        => TransformVertices(vertices, rows, 3);
}
