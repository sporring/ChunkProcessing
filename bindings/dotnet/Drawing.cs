using System;
using System.Runtime.InteropServices;

namespace ChunkProcessing;

/// <summary>Range of planes touched before clipping, with the order of the input batch.</summary>
/// <param name="FirstPlane">Lowest touched plane. Both bounds are zero for an empty batch.</param>
/// <param name="EndPlane">One beyond the greatest touched plane, including long segments and faces.</param>
/// <param name="IsSorted">True if the first touched planes are nondecreasing.</param>
public readonly record struct ZSpan(long FirstPlane, long EndPlane, bool IsSorted);

public static unsafe partial class Native
{
    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_draw(ulong dim, ulong vertices, void* data, ulong count,
        ulong depth, ulong height, ulong width, ulong x, ulong y, ulong z,
        ulong bytes, void* value, void* dst, ulong length);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_z_order(ulong vertices, void* data, ulong count, ulong sort, long* span);

    private static ulong DrawingIndex(double x)
    {
        if (!(x >= 0 && x < (1UL << 52)) || x != Math.Truncate(x))
            throw new ArgumentOutOfRangeException(nameof(x), "Use nonnegative integer sample indices below 2^52.");
        return (ulong)x;
    }

    private static void Draw<P, T>(ulong dim, ulong vertices, ReadOnlySpan<P> items,
        Shape3 shape, Point3 origin, T value, Span<T> dst) where P : unmanaged where T : unmanaged
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        _ = ScalarKind<T>();
        fixed (P* data = items)
        fixed (T* output = dst)
            Check(cp_v1_draw(dim, vertices, data, (ulong)items.Length,
                shape.Depth, shape.Height, shape.Width, DrawingIndex(origin.X), DrawingIndex(origin.Y),
                DrawingIndex(origin.Z), (ulong)sizeof(T), &value, output, (ulong)dst.Length));
    }

    private static ZSpan DrawingOrder(ulong vertices, void* data, int length, ulong sort)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        long* span = stackalloc long[3];
        Check(cp_v1_z_order(vertices, data, (ulong)length, sort, span));
        return new ZSpan(span[0], span[1], span[2] != 0);
    }

    /// <summary>Paint all cells touched by points in an image at the origin. Include shared edges and corners.</summary>
    /// <param name="items">Finite XY points in any order. No sorting or allocation.</param>
    /// <param name="shape">Destination dimensions in YX order.</param>
    /// <param name="value">Replacement sample of the destination type.</param>
    /// <param name="dst">Initialized, disjoint active pixels. Untouched samples retain their values.</param>
    public static void DrawInto<T>(ReadOnlySpan<Point2> items, Shape2 shape, T value, Span<T> dst) where T : unmanaged
        => DrawInto(items, shape, default(Point2), value, dst);

    /// <summary>Paint all cells touched by points in a positioned tile. Include shared edges and corners.</summary>
    /// <param name="items">Finite XY points in any order. No sorting or allocation.</param>
    /// <param name="shape">Destination dimensions in YX order.</param>
    /// <param name="origin">Global XY index of the first sample, integral and nonnegative.</param>
    /// <param name="value">Replacement sample of the destination type.</param>
    /// <param name="dst">Initialized, disjoint active pixels. Untouched samples retain their values.</param>
    public static void DrawInto<T>(ReadOnlySpan<Point2> items, Shape2 shape, Point2 origin, T value, Span<T> dst) where T : unmanaged
        => Draw(2, 1, items, new Shape3(1, shape.Height, shape.Width), new Point3(origin.X, origin.Y, 0), value, dst);

    /// <summary>Paint all cells touched by segments in an image at the origin. Include shared edges and corners.</summary>
    /// <param name="items">Finite XY segments in any order. No sorting or allocation.</param>
    /// <param name="shape">Destination dimensions in YX order.</param>
    /// <param name="value">Replacement sample of the destination type.</param>
    /// <param name="dst">Initialized, disjoint active pixels. Untouched samples retain their values.</param>
    public static void DrawInto<T>(ReadOnlySpan<Line2> items, Shape2 shape, T value, Span<T> dst) where T : unmanaged
        => DrawInto(items, shape, default(Point2), value, dst);

    /// <summary>Paint all cells touched by segments in a positioned tile. Include shared edges and corners.</summary>
    /// <param name="items">Finite XY segments in any order. No sorting or allocation.</param>
    /// <param name="shape">Destination dimensions in YX order.</param>
    /// <param name="origin">Global XY index of the first sample, integral and nonnegative.</param>
    /// <param name="value">Replacement sample of the destination type.</param>
    /// <param name="dst">Initialized, disjoint active pixels. Untouched samples retain their values.</param>
    public static void DrawInto<T>(ReadOnlySpan<Line2> items, Shape2 shape, Point2 origin, T value, Span<T> dst) where T : unmanaged
        => Draw(2, 2, items, new Shape3(1, shape.Height, shape.Width), new Point3(origin.X, origin.Y, 0), value, dst);

    /// <summary>Paint all cells touched by points in an image at the origin. Include shared edges and corners.</summary>
    /// <param name="items">Finite XYZ points in any order. No sorting or allocation.</param>
    /// <param name="shape">Destination dimensions in ZYX order.</param>
    /// <param name="value">Replacement sample of the destination type.</param>
    /// <param name="dst">Initialized, disjoint active pixels. Untouched samples retain their values.</param>
    public static void DrawInto<T>(ReadOnlySpan<Point3> items, Shape3 shape, T value, Span<T> dst) where T : unmanaged
        => DrawInto(items, shape, default(Point3), value, dst);

    /// <summary>Paint all cells touched by points in a positioned tile. Include shared edges and corners.</summary>
    /// <param name="items">Finite XYZ points in any order. No sorting or allocation.</param>
    /// <param name="shape">Destination dimensions in ZYX order.</param>
    /// <param name="origin">Global XYZ index of the first sample, integral and nonnegative.</param>
    /// <param name="value">Replacement sample of the destination type.</param>
    /// <param name="dst">Initialized, disjoint active pixels. Untouched samples retain their values.</param>
    public static void DrawInto<T>(ReadOnlySpan<Point3> items, Shape3 shape, Point3 origin, T value, Span<T> dst) where T : unmanaged
        => Draw(3, 1, items, shape, origin, value, dst);

    /// <summary>Check plane coverage and order in one pass without modifying the input.</summary>
    /// <param name="items">Finite XYZ points.</param>
    /// <returns>Signed plane bounds and order after this call.</returns>
    public static ZSpan ZOrder(ReadOnlySpan<Point3> items)
    {
        fixed (Point3* data = items) return DrawingOrder(1, data, items.Length, 0);
    }

    /// <summary>Order complete records by first touched plane in place. Ties may change order.</summary>
    /// <param name="items">Finite XYZ points.</param>
    /// <returns>Signed plane bounds and order after this call.</returns>
    public static ZSpan SortByZInPlace(Span<Point3> items)
    {
        fixed (Point3* data = items) return DrawingOrder(1, data, items.Length, 1);
    }

    /// <summary>Paint all cells touched by segments in an image at the origin. Include shared edges and corners.</summary>
    /// <param name="items">Finite XYZ segments in any order. No sorting or allocation.</param>
    /// <param name="shape">Destination dimensions in ZYX order.</param>
    /// <param name="value">Replacement sample of the destination type.</param>
    /// <param name="dst">Initialized, disjoint active pixels. Untouched samples retain their values.</param>
    public static void DrawInto<T>(ReadOnlySpan<Line3> items, Shape3 shape, T value, Span<T> dst) where T : unmanaged
        => DrawInto(items, shape, default(Point3), value, dst);

    /// <summary>Paint all cells touched by segments in a positioned tile. Include shared edges and corners.</summary>
    /// <param name="items">Finite XYZ segments in any order. No sorting or allocation.</param>
    /// <param name="shape">Destination dimensions in ZYX order.</param>
    /// <param name="origin">Global XYZ index of the first sample, integral and nonnegative.</param>
    /// <param name="value">Replacement sample of the destination type.</param>
    /// <param name="dst">Initialized, disjoint active pixels. Untouched samples retain their values.</param>
    public static void DrawInto<T>(ReadOnlySpan<Line3> items, Shape3 shape, Point3 origin, T value, Span<T> dst) where T : unmanaged
        => Draw(3, 2, items, shape, origin, value, dst);

    /// <summary>Check plane coverage and order in one pass without modifying the input.</summary>
    /// <param name="items">Finite XYZ segments.</param>
    /// <returns>Signed plane bounds and order after this call.</returns>
    public static ZSpan ZOrder(ReadOnlySpan<Line3> items)
    {
        fixed (Line3* data = items) return DrawingOrder(2, data, items.Length, 0);
    }

    /// <summary>Order complete records by first touched plane in place. Ties may change order.</summary>
    /// <param name="items">Finite XYZ segments.</param>
    /// <returns>Signed plane bounds and order after this call.</returns>
    public static ZSpan SortByZInPlace(Span<Line3> items)
    {
        fixed (Line3* data = items) return DrawingOrder(2, data, items.Length, 1);
    }

    /// <summary>Paint all cells touched by triangles in an image at the origin. Include shared edges and corners.</summary>
    /// <param name="items">Finite XYZ triangles in any order. No sorting or allocation.</param>
    /// <param name="shape">Destination dimensions in ZYX order.</param>
    /// <param name="value">Replacement sample of the destination type.</param>
    /// <param name="dst">Initialized, disjoint active pixels. Untouched samples retain their values.</param>
    public static void DrawInto<T>(ReadOnlySpan<Triangle> items, Shape3 shape, T value, Span<T> dst) where T : unmanaged
        => DrawInto(items, shape, default(Point3), value, dst);

    /// <summary>Paint all cells touched by triangles in a positioned tile. Include shared edges and corners.</summary>
    /// <param name="items">Finite XYZ triangles in any order. No sorting or allocation.</param>
    /// <param name="shape">Destination dimensions in ZYX order.</param>
    /// <param name="origin">Global XYZ index of the first sample, integral and nonnegative.</param>
    /// <param name="value">Replacement sample of the destination type.</param>
    /// <param name="dst">Initialized, disjoint active pixels. Untouched samples retain their values.</param>
    public static void DrawInto<T>(ReadOnlySpan<Triangle> items, Shape3 shape, Point3 origin, T value, Span<T> dst) where T : unmanaged
        => Draw(3, 3, items, shape, origin, value, dst);

    /// <summary>Check plane coverage and order in one pass without modifying the input.</summary>
    /// <param name="items">Finite XYZ triangles.</param>
    /// <returns>Signed plane bounds and order after this call.</returns>
    public static ZSpan ZOrder(ReadOnlySpan<Triangle> items)
    {
        fixed (Triangle* data = items) return DrawingOrder(3, data, items.Length, 0);
    }

    /// <summary>Order complete records by first touched plane in place. Ties may change order.</summary>
    /// <param name="items">Finite XYZ triangles.</param>
    /// <returns>Signed plane bounds and order after this call.</returns>
    public static ZSpan SortByZInPlace(Span<Triangle> items)
    {
        fixed (Triangle* data = items) return DrawingOrder(3, data, items.Length, 1);
    }

    /// <summary>Paint all cells touched by stationary points in an image at the origin. Include shared edges and corners.</summary>
    /// <param name="items">Finite XYZ stationary points in any order. No sorting or allocation.</param>
    /// <param name="shape">Destination dimensions in ZYX order.</param>
    /// <param name="value">Replacement sample of the destination type.</param>
    /// <param name="dst">Initialized, disjoint active pixels. Untouched samples retain their values.</param>
    public static void DrawInto<T>(ReadOnlySpan<CriticalPoint> items, Shape3 shape, T value, Span<T> dst) where T : unmanaged
        => DrawInto(items, shape, default(Point3), value, dst);

    /// <summary>Paint all cells touched by stationary points in a positioned tile. Include shared edges and corners.</summary>
    /// <param name="items">Finite XYZ stationary points in any order. No sorting or allocation.</param>
    /// <param name="shape">Destination dimensions in ZYX order.</param>
    /// <param name="origin">Global XYZ index of the first sample, integral and nonnegative.</param>
    /// <param name="value">Replacement sample of the destination type.</param>
    /// <param name="dst">Initialized, disjoint active pixels. Untouched samples retain their values.</param>
    public static void DrawInto<T>(ReadOnlySpan<CriticalPoint> items, Shape3 shape, Point3 origin, T value, Span<T> dst) where T : unmanaged
        => Draw(3, 0, items, shape, origin, value, dst);

    /// <summary>Check plane coverage and order in one pass without modifying the input.</summary>
    /// <param name="items">Finite XYZ stationary points.</param>
    /// <returns>Signed plane bounds and order after this call.</returns>
    public static ZSpan ZOrder(ReadOnlySpan<CriticalPoint> items)
    {
        fixed (CriticalPoint* data = items) return DrawingOrder(0, data, items.Length, 0);
    }

    /// <summary>Order complete records by first touched plane in place. Ties may change order.</summary>
    /// <param name="items">Finite XYZ stationary points.</param>
    /// <returns>Signed plane bounds and order after this call.</returns>
    public static ZSpan SortByZInPlace(Span<CriticalPoint> items)
    {
        fixed (CriticalPoint* data = items) return DrawingOrder(0, data, items.Length, 1);
    }
}
