using System;
using System.Runtime.InteropServices;

namespace ChunkProcessing;

// The caller retains the pool rentals. Only ByteLength bytes are active.
public readonly record struct Plane(ulong Z, byte[] Storage, int ByteLength);

public static unsafe partial class Native
{
    private const string Library = "chunkprocessing_ffi";
    private const int MaxPlanes = 11;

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

    public static void ConvolvePlaneInto(ulong depth, ulong height, ulong width, ulong z,
        ReadOnlySpan<Plane> planes, ulong kz, ulong ky, ulong kx,
        ReadOnlySpan<float> weights, Span<float> output)
        => Convolve(depth, height, width, z, planes, kz, ky, kx, weights, output);

    public static void ConvolvePlaneInto(ulong depth, ulong height, ulong width, ulong z,
        ReadOnlySpan<Plane> planes, ulong kz, ulong ky, ulong kx,
        ReadOnlySpan<float> weights, Span<ushort> output)
        => Convolve(depth, height, width, z, planes, kz, ky, kx, weights, output);

    private static void Convolve<T>(ulong depth, ulong height, ulong width, ulong z,
        ReadOnlySpan<Plane> planes, ulong kz, ulong ky, ulong kx,
        ReadOnlySpan<float> weights, Span<T> output, Axis? axis = null) where T : unmanaged
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        if (planes.Length < 1 || planes.Length > (axis.HasValue ? MaxAxisTaps : MaxPlanes))
            throw new ArgumentOutOfRangeException(nameof(planes));

        PlaneDescriptor* table = stackalloc PlaneDescriptor[planes.Length];
        Span<GCHandle> pins = stackalloc GCHandle[planes.Length];
        int pinned = 0;
        try
        {
            Pin(planes, sizeof(T), table, pins, ref pinned);
            fixed (float* taps = weights)
            fixed (T* dst = output)
            {
                if (axis.HasValue)
                {
                    if (typeof(T) == typeof(ushort))
                        Check(cp_v1_convolve_axis_u16(depth, height, width, z, table, (ulong)planes.Length,
                            (int)axis.Value, taps, (ulong)weights.Length, (ushort*)dst, (ulong)output.Length));
                    else if (typeof(T) == typeof(float))
                        Check(cp_v1_convolve_axis_f32(depth, height, width, z, table, (ulong)planes.Length,
                            (int)axis.Value, taps, (ulong)weights.Length, (float*)dst, (ulong)output.Length));
                    else
                        throw new NotSupportedException();
                }
                else if (typeof(T) == typeof(ushort))
                    Check(cp_v1_convolve_u16(depth, height, width, z, table, (ulong)planes.Length,
                        kz, ky, kx, taps, (ulong)weights.Length, (ushort*)dst, (ulong)output.Length));
                else if (typeof(T) == typeof(float))
                    Check(cp_v1_convolve(depth, height, width, z, table, (ulong)planes.Length,
                        kz, ky, kx, taps, (ulong)weights.Length, (float*)dst, (ulong)output.Length));
                else
                    throw new NotSupportedException();
            }
        }
        finally
        {
            while (pinned > 0) pins[--pinned].Free();
        }
    }
}
