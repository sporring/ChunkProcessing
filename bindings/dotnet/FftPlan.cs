using System;
using System.Runtime.InteropServices;
using Microsoft.Win32.SafeHandles;

namespace ChunkProcessing;

/// <summary>Reusable single-precision FFT. Shapes are ZYX, spectra are unshifted
/// real/imaginary float pairs. One complex sample occupies two consecutive
/// floats (eight bytes), compatible with native-endian NumPy complex64.
/// Span lengths count floats. Z columns count complex samples per plane.
/// Forward is unscaled and inverse is normalized.
/// Supply disjoint active spans and independent scratch per concurrent call.</summary>
public sealed class FftPlan : IDisposable
{
    internal sealed class Owner : SafeHandleZeroOrMinusOneIsInvalid
    {
        internal Owner() : base(true) { }
        internal void Initialize(IntPtr ptr) => SetHandle(ptr);
        protected override bool ReleaseHandle() => Native.cp_v1_fft_free(handle) == 0;
    }

    private readonly Owner owner = new();
    private readonly ulong inverseLength;

    /// <summary>Required float elements for a forward call.</summary>
    public int ForwardScratchLength { get; }
    /// <summary>Required float elements for a preserving inverse or in-place inverse Z.
    /// A preserving real inverse includes one packed spectrum.</summary>
    public int InverseScratchLength => checked((int)inverseLength);
    /// <summary>Required float elements for a real inverse that consumes the packed input.</summary>
    public int ConsumeScratchLength { get; }

    private unsafe FftPlan(byte kind, Shape3 shape)
    {
        if (!Native.IsAvailable) throw new PlatformNotSupportedException();
        ulong* lengths = stackalloc ulong[3];
        Native.Check(Native.cp_v1_fft_plan(kind, shape.Depth, shape.Height, shape.Width,
            out IntPtr ptr, lengths));
        owner.Initialize(ptr);
        ForwardScratchLength = checked((int)lengths[0]);
        inverseLength = lengths[1];
        ConsumeScratchLength = checked((int)lengths[2]);
    }

    private static Shape3 XY(int height, int width) =>
        height > 0 && width > 0 ? new Shape3(1, (ulong)height, (ulong)width)
            : throw new ArgumentOutOfRangeException();

    /// <summary>Prepare a Fourier transform between a real XY plane and its packed spectrum of height × (width/2 + 1) complex bins.</summary>
    /// <param name="height">Number of rows per plane.</param>
    /// <param name="width">Logical pixels per row, excluding padding.</param>
    public static FftPlan RealXY(int height, int width) => new(0, XY(height,width));
    /// <summary>Prepare forward and inverse Fourier transforms of a complex XY plane with a full spectrum.</summary>
    /// <param name="height">Number of rows per plane.</param>
    /// <param name="width">Logical pixels per row, excluding padding.</param>
    public static FftPlan ComplexXY(int height, int width) => new(1, XY(height,width));
    /// <summary>Prepare a Fourier transform between a real volume and its complex spectrum packed along X. Supply original spatial dimensions.</summary>
    /// <param name="shape">Logical depth, height and width in pixels, including planes outside this call.</param>
    public static FftPlan RealXYZ(Shape3 shape) => new(0, shape);
    /// <summary>Prepare forward and inverse Fourier transforms of a complex volume with a full spectrum.</summary>
    /// <param name="shape">Logical depth, height and width in pixels, including planes outside this call.</param>
    public static FftPlan ComplexXYZ(Shape3 shape) => new(1, shape);
    /// <summary>Prepare a complex Fourier transform along Z for tiles spanning the full depth.</summary>
    /// <param name="depth">Number of XY planes in the complete stack.</param>
    public static FftPlan ComplexZ(int depth) => depth > 0 ? new(2, new Shape3((ulong)depth,1,1))
        : throw new ArgumentOutOfRangeException(nameof(depth));

    private unsafe void Execute(byte op, ReadOnlySpan<float> src, Span<float> dst, Span<float> scratch)
    {
        fixed (float* input = src)
        fixed (float* output = dst)
        fixed (float* work = scratch)
            Native.Check(Native.cp_v1_fft_execute(owner, op, input, (ulong)src.Length,
                output, (ulong)dst.Length, work, (ulong)scratch.Length));
    }

    /// <summary>Compute the Fourier spectrum of a plane or volume while preserving the spatial input.</summary>
    /// <param name="src">Spatial samples in the real or complex layout of this plan.</param>
    /// <param name="dst">Unshifted complex pairs. For a real transform store width / 2 + 1 pairs per row.</param>
    /// <param name="scratch">Disjoint float workspace of at least ForwardScratchLength elements.</param>
    public void ForwardInto(ReadOnlySpan<float> src, Span<float> dst, Span<float> scratch) =>
        Execute(0, src, dst, scratch);
    /// <summary>Reconstruct the spatial image or volume while preserving the input spectrum. Packed spectra must be Hermitian-compatible.</summary>
    /// <param name="src">Unshifted spectrum in real/imaginary pairs.</param>
    /// <param name="dst">Normalized spatial samples, real or complex according to the plan.</param>
    /// <param name="scratch">Disjoint float workspace of at least InverseScratchLength elements.</param>
    public void InverseInto(ReadOnlySpan<float> src, Span<float> dst, Span<float> scratch) =>
        Execute(1, src, dst, scratch);
    /// <summary>Invert a real XY or XYZ transform, overwriting the packed spectrum.</summary>
    /// <param name="src">Packed spectrum overwritten during inversion.</param>
    /// <param name="dst">Normalized spatial samples, real or complex according to the plan.</param>
    /// <param name="scratch">Disjoint float workspace of at least ConsumeScratchLength elements.</param>
    public void InverseConsume(Span<float> src, Span<float> dst, Span<float> scratch) =>
        Execute(2, src, dst, scratch);
    /// <summary>Transform an exclusive complex XY or XYZ buffer in place.</summary>
    /// <param name="data">Exclusive interleaved pairs of real and imaginary floats, overwritten in place.</param>
    /// <param name="scratch">Disjoint float workspace of at least ForwardScratchLength elements.</param>
    public void ForwardInPlace(Span<float> data, Span<float> scratch) =>
        Execute(5, default, data, scratch);
    /// <summary>Invert an exclusive complex XY or XYZ spectrum in place.</summary>
    /// <param name="data">Exclusive interleaved pairs of real and imaginary floats, overwritten in place.</param>
    /// <param name="scratch">Disjoint float workspace of at least InverseScratchLength elements.</param>
    public void InverseInPlace(Span<float> data, Span<float> scratch) =>
        Execute(6, default, data, scratch);
    /// <summary>Transform a dense depth × columns complex tile in place.</summary>
    /// <param name="data">Exclusive interleaved pairs of real and imaginary floats, overwritten in place.</param>
    /// <param name="scratch">Disjoint float workspace of at least ForwardScratchLength elements.</param>
    public void ForwardZInPlace(Span<float> data, Span<float> scratch) =>
        Execute(3, default, data, scratch);
    /// <summary>Invert a dense depth × columns complex tile in place.</summary>
    /// <param name="data">Exclusive interleaved pairs of real and imaginary floats, overwritten in place.</param>
    /// <param name="scratch">Disjoint float workspace of at least InverseScratchLength elements.</param>
    public void InverseZInPlace(Span<float> data, Span<float> scratch) =>
        Execute(4, default, data, scratch);
    /// <summary>Compute a forward Fourier transform along Z in place across consecutive slabs. Z starts at zero.
    /// ByteLength must be a positive multiple of 8 × columns. Use Native.PlaneWorkspaceBytes for table size.</summary>
    /// <param name="slabs">Exclusive consecutive complex slabs spanning all planned Z positions. The first Z is zero.</param>
    /// <param name="columns">Complex samples per plane. Each column spans the complete Z axis.</param>
    /// <param name="scratch">Disjoint float workspace of at least ForwardScratchLength elements.</param>
    /// <param name="planeWorkspace">Aligned bytes from PlaneWorkspaceBytes for the descriptor count. Omit only when the query returns zero.</param>
    public void ForwardZInPlace(ReadOnlySpan<Plane> slabs, int columns, Span<float> scratch,
        Span<byte> planeWorkspace = default) =>
        Native.FftSlabs(owner, 0, slabs, columns, scratch, planeWorkspace);
    /// <summary>Compute the inverse Fourier transform along Z in place across consecutive slabs, dividing by the planned depth.</summary>
    /// <param name="slabs">Exclusive consecutive complex slabs spanning all planned Z positions. The first Z is zero.</param>
    /// <param name="columns">Complex samples per plane. Each column spans the complete Z axis.</param>
    /// <param name="scratch">Disjoint float workspace of at least InverseScratchLength elements.</param>
    /// <param name="planeWorkspace">Aligned bytes from PlaneWorkspaceBytes for the descriptor count. Omit only when the query returns zero.</param>
    public void InverseZInPlace(ReadOnlySpan<Plane> slabs, int columns, Span<float> scratch,
        Span<byte> planeWorkspace = default) =>
        Native.FftSlabs(owner, 1, slabs, columns, scratch, planeWorkspace);
    /// <summary>Release native planning data after outstanding calls finish.</summary>
    public void Dispose() => owner.Dispose();
}

public static unsafe partial class Native
{
    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    internal static extern int cp_v1_fft_plan(byte kind, ulong d, ulong h, ulong w,
        out IntPtr handle, ulong* lengths);
    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    internal static extern int cp_v1_fft_free(IntPtr handle);
    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    internal static extern int cp_v1_fft_execute(FftPlan.Owner handle, byte op,
        float* src, ulong n, float* dst, ulong m, float* work, ulong len);
    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_fft_z_slabs(FftPlan.Owner handle, byte inverse,
        PlaneDescriptor* table, ulong count, ulong columns, float* work, ulong len);

    internal static void FftSlabs(FftPlan.Owner handle, byte inverse, ReadOnlySpan<Plane> slabs,
        int columns, Span<float> scratch, Span<byte> workspace)
    {
        if (columns <= 0) throw new ArgumentOutOfRangeException(nameof(columns));
        Span<byte> extra = PlaneTable<float,float>(slabs, workspace, scratch, default);
        int n = slabs.Length;
        Span<PlaneDescriptor> table = extra.IsEmpty ? stackalloc PlaneDescriptor[n]
            : MemoryMarshal.Cast<byte, PlaneDescriptor>(extra[..(n * sizeof(PlaneDescriptor))]);
        Span<GCHandle> pins = extra.IsEmpty ? stackalloc GCHandle[n]
            : MemoryMarshal.Cast<byte, GCHandle>(extra[(n * sizeof(PlaneDescriptor))..]);
        int pinned = 0;
        fixed (PlaneDescriptor* descriptors = table)
        try
        {
            Pin(slabs, sizeof(float), descriptors, pins, ref pinned);
            fixed (float* work = scratch)
                Check(cp_v1_fft_z_slabs(handle, inverse, descriptors, (ulong)n,
                    (ulong)columns, work, (ulong)scratch.Length));
        }
        finally
        {
            while (pinned > 0) pins[--pinned].Free();
        }
    }
}
