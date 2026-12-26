using System;
using System.Runtime.InteropServices;

namespace ChunkProcessing;

public static unsafe partial class Native
{
    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_binary_line_packed(uint radius, uint index, byte erode,
        ulong depth, ulong height, ulong width, ulong z, PlaneDescriptor* src,
        ulong count, ulong* dst, ulong len);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_pack_mask(byte* src, ulong n, ulong width, byte strict, ulong* dst, ulong m);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_unpack_mask(ulong* src, ulong n, ulong width, byte* dst, ulong m);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_threshold_packed_u16(ushort* src, ulong n, ushort level,
        byte inclusive, ulong width, ulong* dst, ulong m);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_compare_packed_u16(int op, ushort* a, ulong n,
        ushort* b, ulong k, ulong width, ulong* dst, ulong m);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_packed_logic(int op, ulong* a, ulong n,
        ulong* b, ulong k, ulong width, ulong* dst, ulong m);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_packed_not(ulong* src, ulong n, ulong width, ulong* dst, ulong m);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_packed_count(ulong* src, ulong n, ulong width, ulong* result);

    /// <summary>Pack whole rows of 0/1 bytes. Width counts pixels. Each row starts
    /// at bit zero and uses ceil(width/64) words. Reject other byte values.</summary>
    public static void PackMaskInto(ReadOnlySpan<byte> mask, ulong width, Span<ulong> words)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (byte* a = mask)
        fixed (ulong* d = words)
            Check(cp_v1_pack_mask(a, (ulong)mask.Length, width, 1, d, (ulong)words.Length));
    }

    /// <summary>Unpack whole rows of native words to canonical 0/1 bytes. Width counts pixels.</summary>
    public static void UnpackMaskInto(ReadOnlySpan<ulong> words, ulong width, Span<byte> mask)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (ulong* a = words)
        fixed (byte* d = mask)
            Check(cp_v1_unpack_mask(a, (ulong)words.Length, width, d, (ulong)mask.Length));
    }

    /// <summary>Pack src ≥ level with 1 KiB of local mask scratch. Width counts pixels.</summary>
    public static void ThresholdPackedInto(ReadOnlySpan<ushort> src, ushort level, ulong width, Span<ulong> words)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (ushort* a = src)
        fixed (ulong* d = words)
            Check(cp_v1_threshold_packed_u16(a, (ulong)src.Length, level, 1, width, d, (ulong)words.Length));
    }

    /// <summary>Compare two UInt16 images into whole packed rows. Width counts pixels.</summary>
    public static void ComparePackedInto(Relation op, ReadOnlySpan<ushort> a, ReadOnlySpan<ushort> b,
        ulong width, Span<ulong> words)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (ushort* x = a, y = b)
        fixed (ulong* d = words)
            Check(cp_v1_compare_packed_u16((int)op, x, (ulong)a.Length, y, (ulong)b.Length, width, d, (ulong)words.Length));
    }

    /// <summary>Combine packed masks of equal size. Difference selects a AND NOT b. Width counts pixels.</summary>
    public static void LogicPackedInto(Logic op, ReadOnlySpan<ulong> a, ReadOnlySpan<ulong> b,
        ulong width, Span<ulong> words)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (ulong* x = a, y = b, d = words)
            Check(cp_v1_packed_logic((int)op, x, (ulong)a.Length, y, (ulong)b.Length, width, d, (ulong)words.Length));
    }

    /// <summary>Complement each logical pixel, leaving high padding bits zero. Width counts pixels.</summary>
    public static void NotPackedInto(ReadOnlySpan<ulong> src, ulong width, Span<ulong> words)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (ulong* a = src, d = words)
            Check(cp_v1_packed_not(a, (ulong)src.Length, width, d, (ulong)words.Length));
    }

    /// <summary>Count foreground pixels in complete packed rows with zero high padding. Width counts pixels.</summary>
    public static ulong CountPacked(ReadOnlySpan<ulong> src, ulong width)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        ulong result;
        fixed (ulong* a = src)
            Check(cp_v1_packed_count(a, (ulong)src.Length, width, &result));
        return result;
    }

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_packed_zonohedral(ulong depth, ulong height, ulong width,
        byte filter, uint radius, ulong* src, ulong n, ulong* dst, ulong m, ulong* scratch, ulong k);

    /// <summary>Apply a directional binary filter to a complete packed ZYX volume.
    /// Shape counts pixels. Pass one disjoint packed scratch volume for positive radii
    /// and empty scratch for radius zero. For streams use BinaryPass.ApplyPackedInto.</summary>
    public static void PackedZonohedralInto(Shape3 shape, BinaryFilter filter, uint radius,
        ReadOnlySpan<ulong> src, Span<ulong> output, Span<ulong> scratch)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        if ((uint)filter > (uint)BinaryFilter.Close) throw new ArgumentOutOfRangeException(nameof(filter));
        fixed (ulong* a = src, d = output, t = scratch)
            Check(cp_v1_packed_zonohedral(shape.Depth, shape.Height, shape.Width, (byte)filter,
                radius, a, (ulong)src.Length, d, (ulong)output.Length, t, (ulong)scratch.Length));
    }
}
