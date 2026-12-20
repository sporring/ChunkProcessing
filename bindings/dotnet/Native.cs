using System;
using System.Runtime.InteropServices;

namespace ChunkProcessing;

// The caller retains the pool rentals. Only ByteLength bytes are active.
public readonly record struct Plane(ulong Z, byte[] Storage, int ByteLength);

public static unsafe partial class Native
{
    private const string Library = "chunkprocessing_ffi";

    [StructLayout(LayoutKind.Sequential)]
    private struct PlaneDescriptor
    {
        public IntPtr Data;
        public ulong Length;
        public ulong Z;
    }

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern uint cp_v1_abi();

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_maximum_u16(ulong depth, ulong height, ulong width, ulong z,
        PlaneDescriptor* planes, ulong count, ushort* output, ulong outputLength);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_threshold(ushort* input, ulong length, ushort level,
        byte inclusive, byte* output, ulong outputLength);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_convolve(ulong depth, ulong height, ulong width, ulong z,
        PlaneDescriptor* planes, ulong count, ulong kz, ulong ky, ulong kx,
        float* weights, ulong weightCount, float* output, ulong outputLength);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_convolve_u16(ulong depth, ulong height, ulong width, ulong z,
        PlaneDescriptor* planes, ulong count, ulong kz, ulong ky, ulong kx,
        float* weights, ulong weightCount, ushort* output, ulong outputLength);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_convolve_u8(ulong depth, ulong height, ulong width, ulong z,
        PlaneDescriptor* planes, ulong count, ulong kz, ulong ky, ulong kx,
        float* weights, ulong weightCount, byte* output, ulong outputLength);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_convolve_i8(ulong depth, ulong height, ulong width, ulong z,
        PlaneDescriptor* planes, ulong count, ulong kz, ulong ky, ulong kx,
        float* weights, ulong weightCount, sbyte* output, ulong outputLength);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_convolve_i16(ulong depth, ulong height, ulong width, ulong z,
        PlaneDescriptor* planes, ulong count, ulong kz, ulong ky, ulong kx,
        float* weights, ulong weightCount, short* output, ulong outputLength);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_convolve_i32(ulong depth, ulong height, ulong width, ulong z,
        PlaneDescriptor* planes, ulong count, ulong kz, ulong ky, ulong kx,
        float* weights, ulong weightCount, int* output, ulong outputLength);

    public static bool IsAvailable { get; } = Probe();

    private static bool Probe()
    {
        if (IntPtr.Size != 8 || sizeof(PlaneDescriptor) != 24) return false;
        try { return cp_v1_abi() == 1; }
        catch (DllNotFoundException) { return false; }
        catch (EntryPointNotFoundException) { return false; }
        catch (BadImageFormatException) { return false; }
    }

    private static void Check(int status)
    {
        switch (status)
        {
            case 0: return;
            case 1: throw new ArgumentException("Invalid span, kernel or plane window.");
            case 2: throw new ArgumentException("Destination overlaps input.");
            case 4: throw new OverflowException("Count overflow. Discard accumulator.");
            default: throw new InvalidOperationException("Native execution failed. Discard output.");
        }
    }

    public static void ThresholdInto(ReadOnlySpan<ushort> input, ushort level, Span<byte> output)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (ushort* src = input)
        fixed (byte* dst = output)
            Check(cp_v1_threshold(src, (ulong)input.Length, level, 1, dst, (ulong)output.Length));
    }

    private static void Pin(ReadOnlySpan<Plane> planes, int elementSize, PlaneDescriptor* table,
        Span<GCHandle> pins, ref int pinned)
    {
        for (int i = 0; i < planes.Length; ++i)
        {
            ref readonly Plane p = ref planes[i];
            if (p.Storage is null || (uint)p.ByteLength > p.Storage.Length ||
                p.ByteLength % elementSize != 0)
                throw new ArgumentException("Invalid active byte length.");
            pins[i] = GCHandle.Alloc(p.Storage, GCHandleType.Pinned);
            ++pinned;
            table[i] = new PlaneDescriptor {
                Data = pins[i].AddrOfPinnedObject(),
                Length = (ulong)(p.ByteLength / elementSize), Z = p.Z
            };
        }
    }

    public static void MaximumPlaneInto(ulong depth, ulong height, ulong width, ulong z,
        ReadOnlySpan<Plane> planes, Span<ushort> output)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        if (planes.Length is < 1 or > 3)
            throw new ArgumentOutOfRangeException(nameof(planes));

        PlaneDescriptor* table = stackalloc PlaneDescriptor[planes.Length];
        Span<GCHandle> pins = stackalloc GCHandle[planes.Length];
        int pinned = 0;
        try
        {
            Pin(planes, sizeof(ushort), table, pins, ref pinned);
            fixed (ushort* dst = output)
                Check(cp_v1_maximum_u16(depth, height, width, z, table, (ulong)planes.Length,
                    dst, (ulong)output.Length));
        }
        finally
        {
            while (pinned > 0) pins[--pinned].Free();
        }
    }

    // One descriptor and handle per real plane. Stack use never scales
    // beyond InlinePlanes. Only the active prefix of a rental is borrowed.
    public static int PlaneWorkspaceBytes(int planeCount)
    {
        if (planeCount < 1) throw new ArgumentOutOfRangeException(nameof(planeCount));
        return TableBytes((ulong)planeCount);
    }

    private static void CheckWorkspaceAlias<T>(Span<byte> table, ReadOnlySpan<T> span) where T : unmanaged
    {
        fixed (byte* start = table)
        fixed (T* p = span)
            if (start < (byte*)(p + span.Length) && (byte*)p < start + table.Length)
                throw new ArgumentException("Overlapping plane workspace.");
    }

    private static Span<byte> PlaneTable<T, U>(ReadOnlySpan<Plane> planes, Span<byte> workspace,
        Span<T> dst, ReadOnlySpan<U> other) where T : unmanaged where U : unmanaged
    {
        int bytes = PlaneWorkspaceBytes(planes.Length);
        if (bytes == 0) return default;
        if (workspace.Length < bytes) throw new ArgumentException("Short plane workspace.");
        Span<byte> table = workspace[..bytes];
        fixed (byte* p = table)
            if (((nuint)p & 7) != 0) throw new ArgumentException("Unaligned plane workspace.");
        CheckTableStorage(table, planes);
        CheckWorkspaceAlias<T>(table, dst);
        CheckWorkspaceAlias(table, other);
        return table;
    }

    public static void ConvolvePlaneInto(ulong depth, ulong height, ulong width, ulong z,
        ReadOnlySpan<Plane> planes, ulong kz, ulong ky, ulong kx,
        ReadOnlySpan<float> weights, Span<byte> output)
        => Convolve(depth, height, width, z, planes, kz, ky, kx, weights, output, default);

    public static void ConvolvePlaneInto(ulong depth, ulong height, ulong width, ulong z,
        ReadOnlySpan<Plane> planes, ulong kz, ulong ky, ulong kx,
        ReadOnlySpan<float> weights, Span<byte> output, Span<byte> planeWorkspace)
        => Convolve(depth, height, width, z, planes, kz, ky, kx, weights, output, planeWorkspace);

    public static void ConvolvePlaneInto(ulong depth, ulong height, ulong width, ulong z,
        ReadOnlySpan<Plane> planes, ulong kz, ulong ky, ulong kx,
        ReadOnlySpan<float> weights, Span<sbyte> output)
        => Convolve(depth, height, width, z, planes, kz, ky, kx, weights, output, default);

    public static void ConvolvePlaneInto(ulong depth, ulong height, ulong width, ulong z,
        ReadOnlySpan<Plane> planes, ulong kz, ulong ky, ulong kx,
        ReadOnlySpan<float> weights, Span<sbyte> output, Span<byte> planeWorkspace)
        => Convolve(depth, height, width, z, planes, kz, ky, kx, weights, output, planeWorkspace);

    public static void ConvolvePlaneInto(ulong depth, ulong height, ulong width, ulong z,
        ReadOnlySpan<Plane> planes, ulong kz, ulong ky, ulong kx,
        ReadOnlySpan<float> weights, Span<ushort> output)
        => Convolve(depth, height, width, z, planes, kz, ky, kx, weights, output, default);

    public static void ConvolvePlaneInto(ulong depth, ulong height, ulong width, ulong z,
        ReadOnlySpan<Plane> planes, ulong kz, ulong ky, ulong kx,
        ReadOnlySpan<float> weights, Span<ushort> output, Span<byte> planeWorkspace)
        => Convolve(depth, height, width, z, planes, kz, ky, kx, weights, output, planeWorkspace);

    public static void ConvolvePlaneInto(ulong depth, ulong height, ulong width, ulong z,
        ReadOnlySpan<Plane> planes, ulong kz, ulong ky, ulong kx,
        ReadOnlySpan<float> weights, Span<short> output)
        => Convolve(depth, height, width, z, planes, kz, ky, kx, weights, output, default);

    public static void ConvolvePlaneInto(ulong depth, ulong height, ulong width, ulong z,
        ReadOnlySpan<Plane> planes, ulong kz, ulong ky, ulong kx,
        ReadOnlySpan<float> weights, Span<short> output, Span<byte> planeWorkspace)
        => Convolve(depth, height, width, z, planes, kz, ky, kx, weights, output, planeWorkspace);

    public static void ConvolvePlaneInto(ulong depth, ulong height, ulong width, ulong z,
        ReadOnlySpan<Plane> planes, ulong kz, ulong ky, ulong kx,
        ReadOnlySpan<float> weights, Span<int> output)
        => Convolve(depth, height, width, z, planes, kz, ky, kx, weights, output, default);

    public static void ConvolvePlaneInto(ulong depth, ulong height, ulong width, ulong z,
        ReadOnlySpan<Plane> planes, ulong kz, ulong ky, ulong kx,
        ReadOnlySpan<float> weights, Span<int> output, Span<byte> planeWorkspace)
        => Convolve(depth, height, width, z, planes, kz, ky, kx, weights, output, planeWorkspace);

    public static void ConvolvePlaneInto(ulong depth, ulong height, ulong width, ulong z,
        ReadOnlySpan<Plane> planes, ulong kz, ulong ky, ulong kx,
        ReadOnlySpan<float> weights, Span<float> output)
        => Convolve(depth, height, width, z, planes, kz, ky, kx, weights, output, default);

    public static void ConvolvePlaneInto(ulong depth, ulong height, ulong width, ulong z,
        ReadOnlySpan<Plane> planes, ulong kz, ulong ky, ulong kx,
        ReadOnlySpan<float> weights, Span<float> output, Span<byte> planeWorkspace)
        => Convolve(depth, height, width, z, planes, kz, ky, kx, weights, output, planeWorkspace);

    private static void Convolve<T>(ulong depth, ulong height, ulong width, ulong z,
        ReadOnlySpan<Plane> planes, ulong kz, ulong ky, ulong kx,
        ReadOnlySpan<float> weights, Span<T> output, Span<byte> planeWorkspace, Axis? axis = null)
        where T : unmanaged
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        Span<byte> extra = PlaneTable(planes, planeWorkspace, output, weights);
        int n = planes.Length;
        Span<PlaneDescriptor> table = extra.IsEmpty ? stackalloc PlaneDescriptor[n]
            : MemoryMarshal.Cast<byte, PlaneDescriptor>(extra[..(n * sizeof(PlaneDescriptor))]);
        Span<GCHandle> pins = extra.IsEmpty ? stackalloc GCHandle[n]
            : MemoryMarshal.Cast<byte, GCHandle>(extra[(n * sizeof(PlaneDescriptor))..]);
        int pinned = 0;
        fixed (PlaneDescriptor* descriptors = table)
        try
        {
            Pin(planes, sizeof(T), descriptors, pins, ref pinned);
            fixed (float* taps = weights)
            fixed (T* dst = output)
            {
                ulong count = (ulong)n, size = (ulong)weights.Length, len = (ulong)output.Length;
                if (typeof(T) == typeof(byte))
                    Check(axis.HasValue
                        ? cp_v1_convolve_axis_u8(depth, height, width, z, descriptors, count,
                            (int)axis.Value, taps, size, (byte*)dst, len)
                        : cp_v1_convolve_u8(depth, height, width, z, descriptors, count,
                            kz, ky, kx, taps, size, (byte*)dst, len));
                else if (typeof(T) == typeof(sbyte))
                    Check(axis.HasValue
                        ? cp_v1_convolve_axis_i8(depth, height, width, z, descriptors, count,
                            (int)axis.Value, taps, size, (sbyte*)dst, len)
                        : cp_v1_convolve_i8(depth, height, width, z, descriptors, count,
                            kz, ky, kx, taps, size, (sbyte*)dst, len));
                else if (typeof(T) == typeof(ushort))
                    Check(axis.HasValue
                        ? cp_v1_convolve_axis_u16(depth, height, width, z, descriptors, count,
                            (int)axis.Value, taps, size, (ushort*)dst, len)
                        : cp_v1_convolve_u16(depth, height, width, z, descriptors, count,
                            kz, ky, kx, taps, size, (ushort*)dst, len));
                else if (typeof(T) == typeof(short))
                    Check(axis.HasValue
                        ? cp_v1_convolve_axis_i16(depth, height, width, z, descriptors, count,
                            (int)axis.Value, taps, size, (short*)dst, len)
                        : cp_v1_convolve_i16(depth, height, width, z, descriptors, count,
                            kz, ky, kx, taps, size, (short*)dst, len));
                else if (typeof(T) == typeof(int))
                    Check(axis.HasValue
                        ? cp_v1_convolve_axis_i32(depth, height, width, z, descriptors, count,
                            (int)axis.Value, taps, size, (int*)dst, len)
                        : cp_v1_convolve_i32(depth, height, width, z, descriptors, count,
                            kz, ky, kx, taps, size, (int*)dst, len));
                else if (typeof(T) == typeof(float))
                    Check(axis.HasValue
                        ? cp_v1_convolve_axis_f32(depth, height, width, z, descriptors, count,
                            (int)axis.Value, taps, size, (float*)dst, len)
                        : cp_v1_convolve(depth, height, width, z, descriptors, count,
                            kz, ky, kx, taps, size, (float*)dst, len));
                else throw new NotSupportedException();
            }
        }
        finally
        {
            while (pinned > 0) pins[--pinned].Free();
            extra.Clear();
        }
    }
}
