using System;
using System.Runtime.InteropServices;

namespace ChunkProcessing;

/// <summary>Describe a borrowed XY plane at global index Z. The three-argument constructor starts at byte zero.</summary>
/// <param name="Z">Zero-based global plane coordinate.</param>
/// <param name="Storage">Caller-owned storage, retained until the last consumer finishes.</param>
/// <param name="ByteLength">Active length in bytes, excluding unused pool capacity.</param>
public readonly record struct Plane(ulong Z, byte[] Storage, int ByteLength)
{
    /// <summary>First active byte in the owner, independent of global Z.</summary>
    public int ByteOffset { get; init; }

    /// <summary>Borrow a plane within a larger buffer using ByteOffset and ByteLength to identify its active bytes.</summary>
    /// <param name="Z">Global index of the first plane.</param>
    /// <param name="Storage">Caller-owned array retained until the operation completes.</param>
    /// <param name="ByteOffset">First byte of this plane in Storage.</param>
    /// <param name="ByteLength">Number of active bytes starting at ByteOffset.</param>
    public Plane(ulong Z, byte[] Storage, int ByteOffset, int ByteLength)
        : this(Z, Storage, ByteLength) => this.ByteOffset = ByteOffset;

    internal bool InBounds => Storage is not null && (uint)ByteOffset <= Storage.Length &&
        (uint)ByteLength <= Storage.Length - ByteOffset;
}

/// <summary>Synchronous numerical kernels. Keep active inputs alive and writable spans disjoint until the call returns.</summary>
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
    private static extern uint cp_v1_api_revision();

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_maximum_u16(ulong depth, ulong height, ulong width, ulong z,
        PlaneDescriptor* planes, ulong count, ushort* output, ulong outputLength);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_minimum_i64(ulong depth, ulong height, ulong width, ulong z,
        PlaneDescriptor* planes, ulong count, long* output, ulong outputLength);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_maximum_i64(ulong depth, ulong height, ulong width, ulong z,
        PlaneDescriptor* planes, ulong count, long* output, ulong outputLength);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_minimum_u64(ulong depth, ulong height, ulong width, ulong z,
        PlaneDescriptor* planes, ulong count, ulong* output, ulong outputLength);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_maximum_u64(ulong depth, ulong height, ulong width, ulong z,
        PlaneDescriptor* planes, ulong count, ulong* output, ulong outputLength);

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

    /// <summary>Numerical contract implemented by this managed binding.</summary>
    public static uint ApiRevision => 11;

    /// <summary>Cached initialization failure, or null for a compatible numerical library.</summary>
    public static string? UnavailableReason { get; } = Probe();

    /// <summary>True for ABI 3, a sufficient API revision and all required numerical exports.</summary>
    public static bool IsAvailable => UnavailableReason is null;

    private static string? Probe()
    {
        if (IntPtr.Size != 8 || sizeof(PlaneDescriptor) != 24)
            return "Unsupported native layout.";
        try
        {
            uint abi = cp_v1_abi();
            if (abi != 3) return $"Native ABI {abi}, expected 3.";
            uint revision = cp_v1_api_revision();
            if (revision < ApiRevision)
                return $"Native API revision {revision}, need at least {ApiRevision}.";

            // The runtime holds its own P/Invoke reference. Release only this
            // additional handle after checking the fixed import list.
            IntPtr library = NativeLibrary.Load(Library, typeof(Native).Assembly, null);
            try
            {
                foreach (string name in RequiredExports())
                    if (!NativeLibrary.TryGetExport(library, name, out _))
                        return $"Missing required native export {name}.";
            }
            finally { NativeLibrary.Free(library); }
            return null;
        }
        catch (Exception ex) when (ex is DllNotFoundException or
            EntryPointNotFoundException or BadImageFormatException)
        {
            return ex.Message;
        }
    }

    internal static void Check(int status)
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

    private static void Pin(ReadOnlySpan<Plane> planes, int elementSize, PlaneDescriptor* table,
        Span<GCHandle> pins, ref int pinned)
    {
        for (int i = 0; i < planes.Length; ++i)
        {
            ref readonly Plane p = ref planes[i];
            if (!p.InBounds || p.ByteOffset % elementSize != 0 || p.ByteLength % elementSize != 0)
                throw new ArgumentException("Invalid active byte range or alignment.");
            pins[i] = GCHandle.Alloc(p.Storage, GCHandleType.Pinned);
            ++pinned;
            table[i] = new PlaneDescriptor {
                Data = pins[i].AddrOfPinnedObject() + p.ByteOffset,
                Length = (ulong)(p.ByteLength / elementSize), Z = p.Z
            };
        }
    }

    /// <summary>Write a radius-one UInt16 maximum from borrowed planes at the requested global Z.</summary>
    /// <param name="depth">Depth of the logical stack.</param>
    /// <param name="height">Rows per plane.</param>
    /// <param name="width">Samples per row.</param>
    /// <param name="z">Zero-based output plane within the full stack.</param>
    /// <param name="planes">Consecutive planes from z − 1 through z + 1, clipped at physical boundaries.</param>
    /// <param name="output">Exclusive destination of height times width samples.</param>
    /// <exception cref="ArgumentException">The window, buffer sizes or separation are invalid.</exception>
    public static void MaximumPlaneInto(ulong depth, ulong height, ulong width, ulong z,
        ReadOnlySpan<Plane> planes, Span<ushort> output)
        => ExtremaPlane(depth, height, width, z, planes, output, false);

    /// <summary>Write a reflected 3×3×3 minimum from the clipped planes around global Z.</summary>
    /// <param name="depth">Number of XY planes in the complete stack.</param>
    /// <param name="height">Number of rows per plane.</param>
    /// <param name="width">Logical pixels per row, excluding padding.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="planes">Ordered borrowed XY planes covering the clipped input range. Each Z is global.</param>
    /// <param name="output">Writable result for the active samples.</param>
    public static void MinimumPlaneInto(ulong depth, ulong height, ulong width, ulong z,
        ReadOnlySpan<Plane> planes, Span<long> output)
        => ExtremaPlane(depth, height, width, z, planes, output, true);

    /// <summary>Write a reflected 3×3×3 maximum from the clipped planes around global Z.</summary>
    /// <param name="depth">Number of XY planes in the complete stack.</param>
    /// <param name="height">Number of rows per plane.</param>
    /// <param name="width">Logical pixels per row, excluding padding.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="planes">Ordered borrowed XY planes covering the clipped input range. Each Z is global.</param>
    /// <param name="output">Writable result for the active samples.</param>
    public static void MaximumPlaneInto(ulong depth, ulong height, ulong width, ulong z,
        ReadOnlySpan<Plane> planes, Span<long> output)
        => ExtremaPlane(depth, height, width, z, planes, output, false);

    /// <summary>Write a reflected 3×3×3 minimum from the clipped planes around global Z.</summary>
    /// <param name="depth">Number of XY planes in the complete stack.</param>
    /// <param name="height">Number of rows per plane.</param>
    /// <param name="width">Logical pixels per row, excluding padding.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="planes">Ordered borrowed XY planes covering the clipped input range. Each Z is global.</param>
    /// <param name="output">Writable result for the active samples.</param>
    public static void MinimumPlaneInto(ulong depth, ulong height, ulong width, ulong z,
        ReadOnlySpan<Plane> planes, Span<ulong> output)
        => ExtremaPlane(depth, height, width, z, planes, output, true);

    /// <summary>Write a reflected 3×3×3 maximum from the clipped planes around global Z.</summary>
    /// <param name="depth">Number of XY planes in the complete stack.</param>
    /// <param name="height">Number of rows per plane.</param>
    /// <param name="width">Logical pixels per row, excluding padding.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="planes">Ordered borrowed XY planes covering the clipped input range. Each Z is global.</param>
    /// <param name="output">Writable result for the active samples.</param>
    public static void MaximumPlaneInto(ulong depth, ulong height, ulong width, ulong z,
        ReadOnlySpan<Plane> planes, Span<ulong> output)
        => ExtremaPlane(depth, height, width, z, planes, output, false);

    private static void ExtremaPlane<T>(ulong depth, ulong height, ulong width, ulong z,
        ReadOnlySpan<Plane> planes, Span<T> output, bool minimum) where T : unmanaged
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        if (planes.Length is < 1 or > 3)
            throw new ArgumentOutOfRangeException(nameof(planes));

        PlaneDescriptor* table = stackalloc PlaneDescriptor[planes.Length];
        Span<GCHandle> pins = stackalloc GCHandle[planes.Length];
        int pinned = 0;
        try
        {
            Pin(planes, sizeof(T), table, pins, ref pinned);
            ulong count = (ulong)planes.Length, len = (ulong)output.Length;
            fixed (T* dst = output)
            {
                if (typeof(T) == typeof(ushort) && !minimum)
                    Check(cp_v1_maximum_u16(depth, height, width, z, table, count, (ushort*)dst, len));
                else if (typeof(T) == typeof(long))
                    Check(minimum
                        ? cp_v1_minimum_i64(depth, height, width, z, table, count, (long*)dst, len)
                        : cp_v1_maximum_i64(depth, height, width, z, table, count, (long*)dst, len));
                else if (typeof(T) == typeof(ulong))
                    Check(minimum
                        ? cp_v1_minimum_u64(depth, height, width, z, table, count, (ulong*)dst, len)
                        : cp_v1_maximum_u64(depth, height, width, z, table, count, (ulong*)dst, len));
                else
                    throw new NotSupportedException();
            }
        }
        finally
        {
            while (pinned > 0) pins[--pinned].Free();
        }
    }

    // One descriptor and handle per real plane. Stack use never scales
    // beyond InlinePlanes. Only the active interval of a rental is borrowed.
    /// <summary>Get caller workspace bytes for a plane descriptor table beyond the small-window stack limit.</summary>
    /// <param name="planeCount">Number of independent plane descriptors.</param>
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

    /// <summary>Convolve one XY plane with an odd ZYX kernel, zero exterior and Float32 fused accumulation.</summary>
    /// <param name="depth">Number of XY planes in the complete stack.</param>
    /// <param name="height">Number of rows per plane.</param>
    /// <param name="width">Logical pixels per row, excluding padding.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="planes">Ordered borrowed XY planes covering the clipped input range. Each Z is global.</param>
    /// <param name="kz">Positive odd kernel depth.</param>
    /// <param name="ky">Positive odd kernel height.</param>
    /// <param name="kx">Positive odd kernel width.</param>
    /// <param name="weights">ZYX kernel coefficients. A tap at offset d multiplies the sample at p − d.</param>
    /// <param name="output">Writable result for the active samples.</param>
    public static void ConvolvePlaneInto(ulong depth, ulong height, ulong width, ulong z,
        ReadOnlySpan<Plane> planes, ulong kz, ulong ky, ulong kx,
        ReadOnlySpan<float> weights, Span<byte> output)
        => Convolve(depth, height, width, z, planes, kz, ky, kx, weights, output, default);

    /// <summary>Convolve one XY plane with an odd ZYX kernel, zero exterior and Float32 fused accumulation.</summary>
    /// <param name="depth">Number of XY planes in the complete stack.</param>
    /// <param name="height">Number of rows per plane.</param>
    /// <param name="width">Logical pixels per row, excluding padding.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="planes">Ordered borrowed XY planes covering the clipped input range. Each Z is global.</param>
    /// <param name="kz">Positive odd kernel depth.</param>
    /// <param name="ky">Positive odd kernel height.</param>
    /// <param name="kx">Positive odd kernel width.</param>
    /// <param name="weights">ZYX kernel coefficients. A tap at offset d multiplies the sample at p − d.</param>
    /// <param name="output">Writable result for the active samples.</param>
    /// <param name="planeWorkspace">Aligned bytes from PlaneWorkspaceBytes for the descriptor count. Omit only when the query returns zero.</param>
    public static void ConvolvePlaneInto(ulong depth, ulong height, ulong width, ulong z,
        ReadOnlySpan<Plane> planes, ulong kz, ulong ky, ulong kx,
        ReadOnlySpan<float> weights, Span<byte> output, Span<byte> planeWorkspace)
        => Convolve(depth, height, width, z, planes, kz, ky, kx, weights, output, planeWorkspace);

    /// <summary>Convolve one XY plane with an odd ZYX kernel, zero exterior and Float32 fused accumulation.</summary>
    /// <param name="depth">Number of XY planes in the complete stack.</param>
    /// <param name="height">Number of rows per plane.</param>
    /// <param name="width">Logical pixels per row, excluding padding.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="planes">Ordered borrowed XY planes covering the clipped input range. Each Z is global.</param>
    /// <param name="kz">Positive odd kernel depth.</param>
    /// <param name="ky">Positive odd kernel height.</param>
    /// <param name="kx">Positive odd kernel width.</param>
    /// <param name="weights">ZYX kernel coefficients. A tap at offset d multiplies the sample at p − d.</param>
    /// <param name="output">Writable result for the active samples.</param>
    public static void ConvolvePlaneInto(ulong depth, ulong height, ulong width, ulong z,
        ReadOnlySpan<Plane> planes, ulong kz, ulong ky, ulong kx,
        ReadOnlySpan<float> weights, Span<sbyte> output)
        => Convolve(depth, height, width, z, planes, kz, ky, kx, weights, output, default);

    /// <summary>Convolve one XY plane with an odd ZYX kernel, zero exterior and Float32 fused accumulation.</summary>
    /// <param name="depth">Number of XY planes in the complete stack.</param>
    /// <param name="height">Number of rows per plane.</param>
    /// <param name="width">Logical pixels per row, excluding padding.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="planes">Ordered borrowed XY planes covering the clipped input range. Each Z is global.</param>
    /// <param name="kz">Positive odd kernel depth.</param>
    /// <param name="ky">Positive odd kernel height.</param>
    /// <param name="kx">Positive odd kernel width.</param>
    /// <param name="weights">ZYX kernel coefficients. A tap at offset d multiplies the sample at p − d.</param>
    /// <param name="output">Writable result for the active samples.</param>
    /// <param name="planeWorkspace">Aligned bytes from PlaneWorkspaceBytes for the descriptor count. Omit only when the query returns zero.</param>
    public static void ConvolvePlaneInto(ulong depth, ulong height, ulong width, ulong z,
        ReadOnlySpan<Plane> planes, ulong kz, ulong ky, ulong kx,
        ReadOnlySpan<float> weights, Span<sbyte> output, Span<byte> planeWorkspace)
        => Convolve(depth, height, width, z, planes, kz, ky, kx, weights, output, planeWorkspace);

    /// <summary>Convolve one XY plane with an odd ZYX kernel, zero exterior and Float32 fused accumulation.</summary>
    /// <param name="depth">Number of XY planes in the complete stack.</param>
    /// <param name="height">Number of rows per plane.</param>
    /// <param name="width">Logical pixels per row, excluding padding.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="planes">Ordered borrowed XY planes covering the clipped input range. Each Z is global.</param>
    /// <param name="kz">Positive odd kernel depth.</param>
    /// <param name="ky">Positive odd kernel height.</param>
    /// <param name="kx">Positive odd kernel width.</param>
    /// <param name="weights">ZYX kernel coefficients. A tap at offset d multiplies the sample at p − d.</param>
    /// <param name="output">Writable result for the active samples.</param>
    public static void ConvolvePlaneInto(ulong depth, ulong height, ulong width, ulong z,
        ReadOnlySpan<Plane> planes, ulong kz, ulong ky, ulong kx,
        ReadOnlySpan<float> weights, Span<ushort> output)
        => Convolve(depth, height, width, z, planes, kz, ky, kx, weights, output, default);

    /// <summary>Convolve one XY plane with an odd ZYX kernel, zero exterior and Float32 fused accumulation.</summary>
    /// <param name="depth">Number of XY planes in the complete stack.</param>
    /// <param name="height">Number of rows per plane.</param>
    /// <param name="width">Logical pixels per row, excluding padding.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="planes">Ordered borrowed XY planes covering the clipped input range. Each Z is global.</param>
    /// <param name="kz">Positive odd kernel depth.</param>
    /// <param name="ky">Positive odd kernel height.</param>
    /// <param name="kx">Positive odd kernel width.</param>
    /// <param name="weights">ZYX kernel coefficients. A tap at offset d multiplies the sample at p − d.</param>
    /// <param name="output">Writable result for the active samples.</param>
    /// <param name="planeWorkspace">Aligned bytes from PlaneWorkspaceBytes for the descriptor count. Omit only when the query returns zero.</param>
    public static void ConvolvePlaneInto(ulong depth, ulong height, ulong width, ulong z,
        ReadOnlySpan<Plane> planes, ulong kz, ulong ky, ulong kx,
        ReadOnlySpan<float> weights, Span<ushort> output, Span<byte> planeWorkspace)
        => Convolve(depth, height, width, z, planes, kz, ky, kx, weights, output, planeWorkspace);

    /// <summary>Convolve one XY plane with an odd ZYX kernel, zero exterior and Float32 fused accumulation.</summary>
    /// <param name="depth">Number of XY planes in the complete stack.</param>
    /// <param name="height">Number of rows per plane.</param>
    /// <param name="width">Logical pixels per row, excluding padding.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="planes">Ordered borrowed XY planes covering the clipped input range. Each Z is global.</param>
    /// <param name="kz">Positive odd kernel depth.</param>
    /// <param name="ky">Positive odd kernel height.</param>
    /// <param name="kx">Positive odd kernel width.</param>
    /// <param name="weights">ZYX kernel coefficients. A tap at offset d multiplies the sample at p − d.</param>
    /// <param name="output">Writable result for the active samples.</param>
    public static void ConvolvePlaneInto(ulong depth, ulong height, ulong width, ulong z,
        ReadOnlySpan<Plane> planes, ulong kz, ulong ky, ulong kx,
        ReadOnlySpan<float> weights, Span<short> output)
        => Convolve(depth, height, width, z, planes, kz, ky, kx, weights, output, default);

    /// <summary>Convolve one XY plane with an odd ZYX kernel, zero exterior and Float32 fused accumulation.</summary>
    /// <param name="depth">Number of XY planes in the complete stack.</param>
    /// <param name="height">Number of rows per plane.</param>
    /// <param name="width">Logical pixels per row, excluding padding.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="planes">Ordered borrowed XY planes covering the clipped input range. Each Z is global.</param>
    /// <param name="kz">Positive odd kernel depth.</param>
    /// <param name="ky">Positive odd kernel height.</param>
    /// <param name="kx">Positive odd kernel width.</param>
    /// <param name="weights">ZYX kernel coefficients. A tap at offset d multiplies the sample at p − d.</param>
    /// <param name="output">Writable result for the active samples.</param>
    /// <param name="planeWorkspace">Aligned bytes from PlaneWorkspaceBytes for the descriptor count. Omit only when the query returns zero.</param>
    public static void ConvolvePlaneInto(ulong depth, ulong height, ulong width, ulong z,
        ReadOnlySpan<Plane> planes, ulong kz, ulong ky, ulong kx,
        ReadOnlySpan<float> weights, Span<short> output, Span<byte> planeWorkspace)
        => Convolve(depth, height, width, z, planes, kz, ky, kx, weights, output, planeWorkspace);

    /// <summary>Convolve one XY plane with an odd ZYX kernel, zero exterior and Float32 weights with Float64 fused accumulation.</summary>
    /// <param name="depth">Number of XY planes in the complete stack.</param>
    /// <param name="height">Number of rows per plane.</param>
    /// <param name="width">Logical pixels per row, excluding padding.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="planes">Ordered borrowed XY planes covering the clipped input range. Each Z is global.</param>
    /// <param name="kz">Positive odd kernel depth.</param>
    /// <param name="ky">Positive odd kernel height.</param>
    /// <param name="kx">Positive odd kernel width.</param>
    /// <param name="weights">ZYX kernel coefficients. A tap at offset d multiplies the sample at p − d.</param>
    /// <param name="output">Writable result for the active samples.</param>
    public static void ConvolvePlaneInto(ulong depth, ulong height, ulong width, ulong z,
        ReadOnlySpan<Plane> planes, ulong kz, ulong ky, ulong kx,
        ReadOnlySpan<float> weights, Span<int> output)
        => Convolve(depth, height, width, z, planes, kz, ky, kx, weights, output, default);

    /// <summary>Convolve one XY plane with an odd ZYX kernel, zero exterior and Float32 weights with Float64 fused accumulation.</summary>
    /// <param name="depth">Number of XY planes in the complete stack.</param>
    /// <param name="height">Number of rows per plane.</param>
    /// <param name="width">Logical pixels per row, excluding padding.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="planes">Ordered borrowed XY planes covering the clipped input range. Each Z is global.</param>
    /// <param name="kz">Positive odd kernel depth.</param>
    /// <param name="ky">Positive odd kernel height.</param>
    /// <param name="kx">Positive odd kernel width.</param>
    /// <param name="weights">ZYX kernel coefficients. A tap at offset d multiplies the sample at p − d.</param>
    /// <param name="output">Writable result for the active samples.</param>
    /// <param name="planeWorkspace">Aligned bytes from PlaneWorkspaceBytes for the descriptor count. Omit only when the query returns zero.</param>
    public static void ConvolvePlaneInto(ulong depth, ulong height, ulong width, ulong z,
        ReadOnlySpan<Plane> planes, ulong kz, ulong ky, ulong kx,
        ReadOnlySpan<float> weights, Span<int> output, Span<byte> planeWorkspace)
        => Convolve(depth, height, width, z, planes, kz, ky, kx, weights, output, planeWorkspace);

    /// <summary>Convolve one XY plane with an odd ZYX kernel, zero exterior and Float32 fused accumulation.</summary>
    /// <param name="depth">Number of XY planes in the complete stack.</param>
    /// <param name="height">Number of rows per plane.</param>
    /// <param name="width">Logical pixels per row, excluding padding.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="planes">Ordered borrowed XY planes covering the clipped input range. Each Z is global.</param>
    /// <param name="kz">Positive odd kernel depth.</param>
    /// <param name="ky">Positive odd kernel height.</param>
    /// <param name="kx">Positive odd kernel width.</param>
    /// <param name="weights">ZYX kernel coefficients. A tap at offset d multiplies the sample at p − d.</param>
    /// <param name="output">Writable result for the active samples.</param>
    public static void ConvolvePlaneInto(ulong depth, ulong height, ulong width, ulong z,
        ReadOnlySpan<Plane> planes, ulong kz, ulong ky, ulong kx,
        ReadOnlySpan<float> weights, Span<float> output)
        => Convolve(depth, height, width, z, planes, kz, ky, kx, weights, output, default);

    /// <summary>Convolve one XY plane with an odd ZYX kernel, zero exterior and Float32 fused accumulation.</summary>
    /// <param name="depth">Number of XY planes in the complete stack.</param>
    /// <param name="height">Number of rows per plane.</param>
    /// <param name="width">Logical pixels per row, excluding padding.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="planes">Ordered borrowed XY planes covering the clipped input range. Each Z is global.</param>
    /// <param name="kz">Positive odd kernel depth.</param>
    /// <param name="ky">Positive odd kernel height.</param>
    /// <param name="kx">Positive odd kernel width.</param>
    /// <param name="weights">ZYX kernel coefficients. A tap at offset d multiplies the sample at p − d.</param>
    /// <param name="output">Writable result for the active samples.</param>
    /// <param name="planeWorkspace">Aligned bytes from PlaneWorkspaceBytes for the descriptor count. Omit only when the query returns zero.</param>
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
