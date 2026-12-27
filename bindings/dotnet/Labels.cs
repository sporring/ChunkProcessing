using System;
using System.Runtime.InteropServices;

namespace ChunkProcessing;

public static unsafe partial class Native
{
    /// <summary>Label six-connected nonzero voxels and return the component count.
    /// Supply LabelParentLength(shape) parent entries and one UInt32 per voxel.</summary>
    public static int ConnectedComponentsInto(Shape3 shape, ReadOnlySpan<byte> src, Span<uint> parents, Span<uint> dst)
    {
        var call = RegionFor<byte>(shape, RegionOp.Label);
        call.A = 1;
        call.B = 32;
        fixed (byte* mask = src)
        fixed (uint* p = parents, labels = dst)
        {
            call.Source = Loan.Of(mask, src.Length);
            call.Dst[0] = Loan.Of(labels, dst.Length);
            call.Work[0] = Loan.Of(p, parents.Length);
            return RunRegion(&call);
        }
    }

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_slab_parent_len(ulong depth, ulong height, ulong width, ulong* count);

    /// <summary>Worst-case number of parent elements for one six-connected worker piece, including zero.</summary>
    public static int LabelParentLength(Shape3 shape)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        ulong count;
        Check(cp_v1_slab_parent_len(shape.Depth, shape.Height, shape.Width, &count));
        return checked((int)count);
    }

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_label_plane_u32(ulong h, ulong w, byte* mask, ulong n,
        uint* previous, ulong m, ulong used, uint* parents, ulong len, uint* labels, ulong outLen, ulong* count);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_merge_label_faces_u32(uint* left, ulong n, ulong a,
        uint* right, ulong m, ulong b, uint* parents, ulong len);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_compact_labels_u32(uint* parents, ulong len, ulong* count);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_remap_labels_u32(uint* labels, ulong n, uint* map, ulong len, ulong offset);

    /// <summary>Scan a nonzero mask in Z order. Start with empty previous labels and used = 0.
    /// On success pass the provisional labels and count to the next scan. On false, grow
    /// parents to count + 1 preserving the prefix, then retry with the original used value.
    /// Both spans remain unchanged on false. Discard mutable state after an exception.</summary>
    public static bool TryLabelPlaneInto(Shape2 shape, ReadOnlySpan<byte> mask,
        ReadOnlySpan<uint> previous, int used, Span<uint> parents, Span<uint> labels, out int count)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        ArgumentOutOfRangeException.ThrowIfNegative(used);
        ulong result;
        fixed (byte* src = mask)
        fixed (uint* prev = previous, p = parents, dst = labels)
            Check(cp_v1_label_plane_u32(shape.Height, shape.Width, src, (ulong)mask.Length,
                prev, (ulong)previous.Length, (ulong)used, p, (ulong)parents.Length,
                dst, (ulong)labels.Length, &result));
        if (result >= int.MaxValue) throw new OverflowException("Parent prefix exceeds the span limit.");
        count = (int)result;
        return count < parents.Length;
    }

    /// <summary>Join corresponding foreground pixels on adjacent compact faces.
    /// Offsets count preceding objects. Pass the active parent prefix through the right
    /// piece, including background. Zero only newly appended slots.</summary>
    public static void MergeLabelFaces(ReadOnlySpan<uint> left, int leftOffset,
        ReadOnlySpan<uint> right, int rightOffset, Span<uint> parents)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        ArgumentOutOfRangeException.ThrowIfNegative(leftOffset);
        ArgumentOutOfRangeException.ThrowIfNegative(rightOffset);
        fixed (uint* a = left, b = right, p = parents)
            Check(cp_v1_merge_label_faces_u32(a, (ulong)left.Length, (ulong)leftOffset,
                b, (ulong)right.Length, (ulong)rightOffset, p, (ulong)parents.Length));
    }

    /// <summary>Consume the exact active parent prefix (including zero) in place.
    /// Return the object count and leave a compact first-occurrence lookup table.</summary>
    public static int CompactLabels(Span<uint> parents)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        ulong result;
        fixed (uint* p = parents)
            Check(cp_v1_compact_labels_u32(p, (ulong)parents.Length, &result));
        return checked((int)result);
    }

    /// <summary>Remap nonzero labels in place through map[offset + label].
    /// Use zero offset for local compaction. Discard output after an invalid index.</summary>
    public static void RemapLabels(Span<uint> labels, ReadOnlySpan<uint> map, int offset)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        ArgumentOutOfRangeException.ThrowIfNegative(offset);
        fixed (uint* dst = labels, table = map)
            Check(cp_v1_remap_labels_u32(dst, (ulong)labels.Length, table, (ulong)map.Length, (ulong)offset));
    }

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_label_plane_u64(ulong h, ulong w, byte* mask, ulong n,
        ulong* previous, ulong m, ulong used, ulong* parents, ulong len, ulong* labels, ulong outLen, ulong* count);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_merge_label_faces_u64(ulong* left, ulong n, ulong a,
        ulong* right, ulong m, ulong b, ulong* parents, ulong len);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_compact_labels_u64(ulong* parents, ulong len, ulong* count);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_remap_labels_u64(ulong* labels, ulong n, ulong* map, ulong len, ulong offset);

    /// <summary>Scan a nonzero mask in Z order. Start with empty previous labels and used = 0.
    /// On success pass the provisional labels and count to the next scan. On false, grow
    /// parents to count + 1 preserving the prefix, then retry with the original used value.
    /// Both spans remain unchanged on false. Discard mutable state after an exception.</summary>
    public static bool TryLabelPlaneInto(Shape2 shape, ReadOnlySpan<byte> mask,
        ReadOnlySpan<ulong> previous, int used, Span<ulong> parents, Span<ulong> labels, out int count)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        ArgumentOutOfRangeException.ThrowIfNegative(used);
        ulong result;
        fixed (byte* src = mask)
        fixed (ulong* prev = previous, p = parents, dst = labels)
            Check(cp_v1_label_plane_u64(shape.Height, shape.Width, src, (ulong)mask.Length,
                prev, (ulong)previous.Length, (ulong)used, p, (ulong)parents.Length,
                dst, (ulong)labels.Length, &result));
        if (result >= int.MaxValue) throw new OverflowException("Parent prefix exceeds the span limit.");
        count = (int)result;
        return count < parents.Length;
    }

    /// <summary>Join corresponding foreground pixels on adjacent compact faces.
    /// Offsets count preceding objects. Pass the active parent prefix through the right
    /// piece, including background. Zero only newly appended slots.</summary>
    public static void MergeLabelFaces(ReadOnlySpan<ulong> left, int leftOffset,
        ReadOnlySpan<ulong> right, int rightOffset, Span<ulong> parents)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        ArgumentOutOfRangeException.ThrowIfNegative(leftOffset);
        ArgumentOutOfRangeException.ThrowIfNegative(rightOffset);
        fixed (ulong* a = left, b = right, p = parents)
            Check(cp_v1_merge_label_faces_u64(a, (ulong)left.Length, (ulong)leftOffset,
                b, (ulong)right.Length, (ulong)rightOffset, p, (ulong)parents.Length));
    }

    /// <summary>Consume the exact active parent prefix (including zero) in place.
    /// Return the object count and leave a compact first-occurrence lookup table.</summary>
    public static int CompactLabels(Span<ulong> parents)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        ulong result;
        fixed (ulong* p = parents)
            Check(cp_v1_compact_labels_u64(p, (ulong)parents.Length, &result));
        return checked((int)result);
    }

    /// <summary>Remap nonzero labels in place through map[offset + label].
    /// Use zero offset for local compaction. Discard output after an invalid index.</summary>
    public static void RemapLabels(Span<ulong> labels, ReadOnlySpan<ulong> map, int offset)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        ArgumentOutOfRangeException.ThrowIfNegative(offset);
        fixed (ulong* dst = labels, table = map)
            Check(cp_v1_remap_labels_u64(dst, (ulong)labels.Length, table, (ulong)map.Length, (ulong)offset));
    }
}
