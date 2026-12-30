using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace ChunkProcessing;

/// <summary>Sampling rule at physical image edges. Interior seams always use real neighbors.</summary>
public enum Boundary : byte
{
    /// <summary>Use exterior zeros.</summary>
    Zero,
    /// <summary>Reflect with the edge repeated.</summary>
    Reflect,
    /// <summary>Reflect without repeating the edge.</summary>
    Mirror,
    /// <summary>Extend the nearest edge sample.</summary>
    Nearest,
    /// <summary>Repeat the image periodically. A wrapped Z halo requires full depth.</summary>
    Periodic,
    /// <summary>Use the supplied constant, or zero when no fill value is specified.</summary>
    Constant,
}

public static unsafe partial class Native
{
    private static byte ArrayBoundary(Boundary boundary) => boundary switch
    {
        Boundary.Zero => 5,
        >= Boundary.Reflect and <= Boundary.Constant => (byte)(boundary - 1),
        _ => throw new ArgumentOutOfRangeException(nameof(boundary)),
    };

    private enum RegionOp : ulong
    {
        Resize = 1,
        Minimum = 2,
        Maximum = 3,
        Median = 4,
        Gaussian = 5,
        Threshold = 6,
        Label = 7,
        Crop = 8,
        Affine = 9,
        Convolve = 10,
        Correlate = 11,
        Derivative = 12,
        Sobel = 13,
        Gradient = 14,
        Hessian = 15,
        Laplacian = 16,
        Tensor = 17,
        Distance = 18,
        Edit = 19,
        TensorLength = 20,
        ConvolveAxis = 21,
        Sobel2 = 25,
        Gradient2 = 26,
        Hessian2 = 27,
        Laplacian2 = 28,
        Tensor2 = 29,
        TensorLength2 = 30,
        Distance2 = 31,
        Edit2 = 32,
        Stationary2 = 33,
        HessianAt2 = 34,
        Fast2 = 35,
        Scale2 = 36,
        Fast3 = 37,
        Scale3 = 38,
        Magnitude2 = 39,
        Squared2 = 40,
        Dot2 = 41,
        Project2 = 42,
        Harris2 = 43,
        Forstner2 = 44,
        Box = 45,
        Edt2 = 46,
        Edt3 = 47,
        Box2 = 48,
        Affine2 = 49,
        Disk = 50,
        Rectangle2 = 51,
        Neighborhood2 = 52,
        Partial2 = 53,
        Boxes2 = 54,
    }

    // Private cp_region layout. Only the slab descriptors use element counts.
    [StructLayout(LayoutKind.Sequential)]
    private struct Loan(void* data, ulong bytes)
    {
        public void* Data = data;
        public ulong Bytes = bytes;
        public static Loan Of<T>(T* data, int length) where T : unmanaged
            => new(data, (ulong)length * (ulong)sizeof(T));
    }

    [InlineArray(6)] private struct Targets { private Loan first; }
    [InlineArray(3)] private struct Scratch { private Loan first; }

    [StructLayout(LayoutKind.Sequential)]
    private struct RegionCall
    {
        public Shape3 Shape;
        public ulong Kind;
        public RegionOp Op;
        public Loan Source;
        public PlaneDescriptor* Owners;
        public ulong Count;
        public Loan Metadata;
        public Shape3 Output;
        public ulong Z;
        public Targets Dst;
        public Scratch Work;
        public Loan Weights;
        public ulong A, B, C;
        public fixed double Real[12];
    }

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern long cp_v1_region(RegionCall* call);
    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern ulong cp_v1_region_bytes(ulong count);

    /// <summary>Return the total workspace in bytes needed to pin a window and describe its slabs to the native library.
    /// Use an eight-byte aligned loan, separate from all samples and scratch.</summary>
    /// <param name="count">Number of independent slab descriptors.</param>
    public static int WindowWorkspaceBytes(int count)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        return checked(PlaneWorkspaceBytes(count) + (int)cp_v1_region_bytes((ulong)count));
    }

    private static ulong ScalarKind<T>() where T : unmanaged =>
        typeof(T) == typeof(byte) ? 1UL : typeof(T) == typeof(sbyte) ? 2UL
            : typeof(T) == typeof(ushort) ? 3UL : typeof(T) == typeof(short) ? 4UL
            : typeof(T) == typeof(uint) ? 5UL : typeof(T) == typeof(int) ? 6UL
            : typeof(T) == typeof(float) ? 7UL : typeof(T) == typeof(double) ? 8UL
            : typeof(T) == typeof(ulong) ? 9UL : typeof(T) == typeof(long) ? 10UL
            : throw new NotSupportedException("Expected an integer or Float32/64.");

    private static RegionCall RegionFor<T>(Shape3 shape, RegionOp op, ulong z = 0) where T : unmanaged
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        ulong kind = ScalarKind<T>();
        return new RegionCall { Shape = shape, Output = shape, Kind = kind, Op = op, Z = z };
    }

    private static int RunRegion(RegionCall* call)
    {
        long result = cp_v1_region(call);
        if (result < 0) Check(checked((int)-result));
        return checked((int)result);
    }

    private static void Separate(Loan a, Loan b)
    {
        if (a.Bytes != 0 && b.Bytes != 0 && (byte*)a.Data < (byte*)b.Data + b.Bytes &&
            (byte*)b.Data < (byte*)a.Data + a.Bytes)
            throw new ArgumentException("Overlapping window workspace.");
    }

    private static int RunWindow<T>(RegionCall* call, ReadOnlySpan<Plane> slabs,
        Span<byte> workspace) where T : unmanaged
    {
        int n = slabs.Length;
        int bytes = WindowWorkspaceBytes(n);
        if (workspace.Length < bytes) throw new ArgumentException("Short window workspace.");
        var loan = workspace[..bytes];
        int tableBytes = PlaneWorkspaceBytes(n);
        Span<PlaneDescriptor> table = tableBytes == 0 ? stackalloc PlaneDescriptor[n]
            : MemoryMarshal.Cast<byte, PlaneDescriptor>(loan[..(n * sizeof(PlaneDescriptor))]);
        Span<GCHandle> pins = tableBytes == 0 ? stackalloc GCHandle[n]
            : MemoryMarshal.Cast<byte, GCHandle>(loan[(n * sizeof(PlaneDescriptor))..tableBytes]);
        fixed (byte* start = loan)
        fixed (PlaneDescriptor* descriptors = table)
        {
            if (bytes != 0)
            {
                if (((nuint)start & 7) != 0) throw new ArgumentException("Unaligned window workspace.");
                CheckTableStorage(loan, slabs);
                var storage = Loan.Of(start, bytes);
                for (int i = 0; i < 6; ++i) Separate(storage, call->Dst[i]);
                for (int i = 0; i < 3; ++i) Separate(storage, call->Work[i]);
                Separate(storage, call->Weights);
            }
            int pinned = 0;
            try
            {
                Pin(slabs, sizeof(T), descriptors, pins, ref pinned);
                call->Count = (ulong)n;
                call->Owners = descriptors;
                call->Metadata = Loan.Of(start + tableBytes, bytes - tableBytes);
                return RunRegion(call);
            }
            finally
            {
                while (pinned > 0) pins[--pinned].Free();
                loan.Clear();
            }
        }
    }

    /// <summary>Resize a Z window. Output is the global shape and z is the first requested output plane.</summary>
    /// <param name="shape">Logical depth, height and width in pixels, including planes outside this call.</param>
    /// <param name="slabs">Consecutive full-XY slabs with global starting Z, including required neighbors.</param>
    /// <param name="output">Global output dimensions. A window writes only its requested Z interval.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="dst">Writable result, disjoint from the inputs and workspace.</param>
    /// <param name="linear">True interpolates adjacent samples. False selects the nearest sample.</param>
    /// <param name="workspace">Eight-byte-aligned bytes from WindowWorkspaceBytes(slabs.Length). Omit only if the result is zero.</param>
    public static void ResizeWindowInto<T>(Shape3 shape, ReadOnlySpan<Plane> slabs, Shape3 output,
        ulong z, Span<T> dst, bool linear = true, Span<byte> workspace = default) where T : unmanaged
    {
        var call = RegionFor<T>(shape, RegionOp.Resize, z);
        call.Output = output;
        call.A = linear ? 1UL : 0;
        fixed (T* p = dst)
        {
            call.Dst[0] = Loan.Of(p, dst.Length);
            RunWindow<T>(&call, slabs, workspace);
        }
    }

    /// <summary>Find the smallest value in each 3×3×3 neighborhood of the requested planes, reflecting at the physical image edges.</summary>
    /// <param name="shape">Logical depth, height and width in pixels, including planes outside this call.</param>
    /// <param name="slabs">Consecutive full-XY slabs with global starting Z, including required neighbors.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="dst">Writable result, disjoint from the inputs and workspace.</param>
    /// <param name="workspace">Eight-byte-aligned bytes from WindowWorkspaceBytes(slabs.Length). Omit only if the result is zero.</param>
    public static void MinimumWindowInto<T>(Shape3 shape, ReadOnlySpan<Plane> slabs, ulong z,
        Span<T> dst, Span<byte> workspace = default) where T : unmanaged
        => ExtremaWindow(shape, slabs, z, dst, workspace, RegionOp.Minimum);

    /// <summary>Find the largest value in each 3×3×3 neighborhood of the requested planes, reflecting at the physical image edges.</summary>
    /// <param name="shape">Logical depth, height and width in pixels, including planes outside this call.</param>
    /// <param name="slabs">Consecutive full-XY slabs with global starting Z, including required neighbors.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="dst">Writable result, disjoint from the inputs and workspace.</param>
    /// <param name="workspace">Eight-byte-aligned bytes from WindowWorkspaceBytes(slabs.Length). Omit only if the result is zero.</param>
    public static void MaximumWindowInto<T>(Shape3 shape, ReadOnlySpan<Plane> slabs, ulong z,
        Span<T> dst, Span<byte> workspace = default) where T : unmanaged
        => ExtremaWindow(shape, slabs, z, dst, workspace, RegionOp.Maximum);

    private static void ExtremaWindow<T>(Shape3 shape, ReadOnlySpan<Plane> slabs, ulong z,
        Span<T> dst, Span<byte> workspace, RegionOp op) where T : unmanaged
    {
        var call = RegionFor<T>(shape, op, z);
        fixed (T* p = dst)
        {
            call.Dst[0] = Loan.Of(p, dst.Length);
            RunWindow<T>(&call, slabs, workspace);
        }
    }

    /// <summary>Filter the requested planes by the neighborhood median, skipping axes of length one in the full volume. Supply typed scratch and optional descriptor bytes.</summary>
    /// <param name="shape">Logical depth, height and width in pixels, including planes outside this call.</param>
    /// <param name="slabs">Consecutive full-XY slabs with global starting Z, including required neighbors.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="radius">Support in samples on either side of the center.</param>
    /// <param name="dst">Writable result, disjoint from the inputs and workspace.</param>
    /// <param name="scratch">Typed selection buffer. Use MedianRequirementsFor for the minimum or MedianPreferredScratchLength for the fast path.</param>
    /// <param name="boundary">Physical edge rule. Supply all Z planes when periodic support crosses an end.</param>
    /// <param name="workspace">Eight-byte-aligned bytes from WindowWorkspaceBytes(slabs.Length). Omit only if the result is zero.</param>
    /// <param name="cval">Exterior sample for constant extension.</param>
    public static void MedianWindowInto<T>(Shape3 shape, ReadOnlySpan<Plane> slabs, ulong z, uint radius,
        Span<T> dst, Span<T> scratch, Boundary boundary = Boundary.Zero, Span<byte> workspace = default, T cval = default) where T : unmanaged
    {
        var call = RegionFor<T>(shape, RegionOp.Median, z);
        call.A = radius;
        call.B = (byte)boundary;
        if (sizeof(T) > sizeof(ulong)) throw new ArgumentException("Invalid sample type.");
        *(T*)&call.C = cval;
        fixed (T* p = dst, w = scratch)
        {
            call.Dst[0] = Loan.Of(p, dst.Length);
            call.Work[0] = Loan.Of(w, scratch.Length);
            RunWindow<T>(&call, slabs, workspace);
        }
    }

    /// <summary>Smooth the requested planes with a Gaussian filter along Z, Y and X, using zero outside the image by default. Supply the same triples and scratch as GaussianZyxInto.</summary>
    /// <param name="shape">Logical depth, height and width in pixels, including planes outside this call.</param>
    /// <param name="slabs">Consecutive full-XY slabs with global starting Z, including required neighbors.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="sigma">Three nonnegative standard deviations in ZYX sample units. Zero skips an axis.</param>
    /// <param name="dst">Writable result, disjoint from the inputs and workspace.</param>
    /// <param name="scratch">One typed XY plane for each active axis after the first.</param>
    /// <param name="radius">ZYX half widths or an empty span for automatic support.</param>
    /// <param name="workspace">Eight-byte-aligned bytes from WindowWorkspaceBytes(slabs.Length). Omit only if the result is zero.</param>
    /// <param name="boundary">Physical edge rule. Supply all Z planes when periodic support crosses an end.</param>
    /// <param name="cval">Finite sample for constant extension.</param>
    public static void GaussianZyxWindowInto<T>(Shape3 shape, ReadOnlySpan<Plane> slabs, ulong z,
        ReadOnlySpan<double> sigma, Span<T> dst, Span<T> scratch, ReadOnlySpan<ulong> radius = default,
        Span<byte> workspace = default, Boundary boundary = Boundary.Zero, double cval = 0) where T : unmanaged
    {
        if (sigma.Length != 3 || radius.Length is not (0 or 3)) throw new ArgumentException("Expected ZYX triples.");
        var call = RegionFor<T>(shape, RegionOp.Gaussian, z);
        call.Real[3] = ArrayBoundary(boundary);
        call.Real[4] = cval;
        for (int i = 0; i < 3; ++i) call.Real[i] = sigma[i];
        call.A = call.B = call.C = ulong.MaxValue;
        if (!radius.IsEmpty) (call.A, call.B, call.C) = (radius[0], radius[1], radius[2]);
        fixed (T* p = dst, w = scratch)
        {
            call.Dst[0] = Loan.Of(p, dst.Length);
            call.Work[0] = Loan.Of(w, scratch.Length);
            RunWindow<T>(&call, slabs, workspace);
        }
    }

    /// <summary>Write byte 1 for samples greater than or equal to level and 0 otherwise.</summary>
    /// <param name="shape">Logical depth, height and width in pixels, including planes outside this call.</param>
    /// <param name="slabs">Consecutive full-XY slabs with global starting Z, including required neighbors.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="level">Inclusive lower bound for foreground in the input type.</param>
    /// <param name="dst">Writable result, disjoint from the inputs and workspace.</param>
    /// <param name="workspace">Eight-byte-aligned bytes from WindowWorkspaceBytes(slabs.Length). Omit only if the result is zero.</param>
    public static void ThresholdWindowInto<T>(Shape3 shape, ReadOnlySpan<Plane> slabs, ulong z,
        T level, Span<byte> dst, Span<byte> workspace = default) where T : unmanaged
    {
        var call = RegionFor<T>(shape, RegionOp.Threshold, z);
        *(T*)&call.A = level;
        call.B = 1;
        fixed (byte* p = dst)
        {
            call.Dst[0] = Loan.Of(p, dst.Length);
            RunWindow<T>(&call, slabs, workspace);
        }
    }

    /// <summary>Label six-connected nonzero voxels in a complete list of byte slabs. Return the component count.</summary>
    /// <param name="shape">Logical depth, height and width in pixels, including planes outside this call.</param>
    /// <param name="slabs">Consecutive full-XY slabs with global starting Z, including required neighbors.</param>
    /// <param name="parents">Mutable union-find table, including entry zero for background.</param>
    /// <param name="dst">Writable result, disjoint from the inputs and workspace.</param>
    /// <param name="workspace">Eight-byte-aligned bytes from WindowWorkspaceBytes(slabs.Length). Omit only if the result is zero.</param>
    public static int ConnectedComponentsWindowInto(Shape3 shape, ReadOnlySpan<Plane> slabs,
        Span<uint> parents, Span<uint> dst, Span<byte> workspace = default)
    {
        var call = RegionFor<byte>(shape, RegionOp.Label);
        call.A = 1;
        call.B = 32;
        fixed (uint* p = dst, w = parents)
        {
            call.Dst[0] = Loan.Of(p, dst.Length);
            call.Work[0] = Loan.Of(w, parents.Length);
            return RunWindow<byte>(&call, slabs, workspace);
        }
    }

    private static void Kernel<T, K>(ref RegionCall call, Shape3 kernel, K* weights, int length)
        where T : unmanaged where K : unmanaged
    {
        if (typeof(K) != (typeof(T) == typeof(double) ? typeof(double) : typeof(float)))
            throw new ArgumentException("Expected Float64 weights for Float64 samples, otherwise Float32.");
        (call.A, call.B, call.C) = (kernel.Depth, kernel.Height, kernel.Width);
        call.Weights = Loan.Of(weights, length);
    }

    private static void Tensor(RegionCall* call, double sigma, uint radius, double rho, uint integrationRadius)
    {
        call->A = radius;
        call->B = integrationRadius;
        call->Real[0] = sigma;
        call->Real[1] = rho;
    }

    /// <summary>Return the number of Float32 scratch elements needed to compute the structure tensor over the requested Z interval.</summary>
    /// <param name="shape">Logical depth, height and width in pixels, including planes outside this call.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="depth">Number of requested output planes starting at z.</param>
    /// <param name="sigma">Gaussian standard deviation in sample units.</param>
    /// <param name="radius">Support in samples on either side of the center.</param>
    /// <param name="rho">Gaussian integration scale for gradient products in sample units.</param>
    /// <param name="integrationRadius">Half width of the integration kernel in samples.</param>
    public static int StructureTensorWorkspaceLength(Shape3 shape, ulong z, ulong depth,
        double sigma, uint radius, double rho, uint integrationRadius)
    {
        var call = RegionFor<float>(shape, RegionOp.TensorLength, z);
        call.Output = new(depth, shape.Height, shape.Width);
        Tensor(&call, sigma, radius, rho, integrationRadius);
        return RunRegion(&call);
    }

    /// <summary>Copy a box starting at the supplied ZYX offset.</summary>
    /// <param name="shape">Logical depth, height and width in pixels, including planes outside this call.</param>
    /// <param name="src">Active input samples in logical order, excluding pool capacity.</param>
    /// <param name="output">Global output dimensions. A window writes only its requested Z interval.</param>
    /// <param name="offsetZ">First input coordinate along Z for the full crop.</param>
    /// <param name="offsetY">First input coordinate along Y for the full crop.</param>
    /// <param name="offsetX">First input coordinate along X for the full crop.</param>
    /// <param name="dst">Writable result, disjoint from the inputs and workspace.</param>
    public static void CropInto<T>(Shape3 shape, ReadOnlySpan<T> src, Shape3 output, ulong offsetZ, ulong offsetY,
        ulong offsetX, Span<T> dst)
        where T : unmanaged
    {
        var call = RegionFor<T>(shape, RegionOp.Crop);
        call.Output = output;
        (call.A, call.B, call.C) = (offsetZ, offsetY, offsetX);
        fixed (T* input = src)
        fixed (T* pdst = dst)
        {
            call.Source = Loan.Of(input, src.Length);
            call.Dst[0] = Loan.Of(pdst, dst.Length);
            RunRegion(&call);
        }
    }

    /// <summary>Copy a box starting at the supplied ZYX offset. Supply full-XY slabs and descriptor workspace as needed.</summary>
    /// <param name="shape">Logical depth, height and width in pixels, including planes outside this call.</param>
    /// <param name="slabs">Consecutive full-XY slabs with global starting Z, including required neighbors.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="output">Global output dimensions. A window writes only its requested Z interval.</param>
    /// <param name="offsetZ">First input coordinate along Z for the full crop.</param>
    /// <param name="offsetY">First input coordinate along Y for the full crop.</param>
    /// <param name="offsetX">First input coordinate along X for the full crop.</param>
    /// <param name="dst">Writable result, disjoint from the inputs and workspace.</param>
    /// <param name="workspace">Eight-byte-aligned bytes from WindowWorkspaceBytes(slabs.Length). Omit only if the result is zero.</param>
    public static void CropWindowInto<T>(Shape3 shape, ReadOnlySpan<Plane> slabs, ulong z, Shape3 output,
        ulong offsetZ, ulong offsetY, ulong offsetX, Span<T> dst, Span<byte> workspace = default)
        where T : unmanaged
    {
        var call = RegionFor<T>(shape, RegionOp.Crop, z);
        call.Output = output;
        (call.A, call.B, call.C) = (offsetZ, offsetY, offsetX);
        fixed (T* pdst = dst)
        {
            call.Dst[0] = Loan.Of(pdst, dst.Length);
            RunWindow<T>(&call, slabs, workspace);
        }
    }

    /// <summary>Resample the volume using an inverse affine transform in XYZ coordinates and a constant background.</summary>
    /// <param name="shape">Logical depth, height and width in pixels, including planes outside this call.</param>
    /// <param name="src">Active input samples in logical order, excluding pool capacity.</param>
    /// <param name="output">Global output dimensions. A window writes only its requested Z interval.</param>
    /// <param name="rows">Three inverse affine rows of four coefficients mapping output XYZ to input XYZ.</param>
    /// <param name="background">Constant sample value outside the input domain.</param>
    /// <param name="dst">Writable result, disjoint from the inputs and workspace.</param>
    public static void AffineInto(Shape3 shape, ReadOnlySpan<float> src, Shape3 output, ReadOnlySpan<double> rows,
        float background, Span<float> dst)
    {
        var call = RegionFor<float>(shape, RegionOp.Affine);
        if (rows.Length != 12) throw new ArgumentException("Expected three inverse XYZ rows.");
        call.Output = output;
        call.A = BitConverter.SingleToUInt32Bits(background);
        for (int i = 0; i < 12; ++i) call.Real[i] = rows[i];
        fixed (float* input = src)
        fixed (float* pdst = dst)
        {
            call.Source = Loan.Of(input, src.Length);
            call.Dst[0] = Loan.Of(pdst, dst.Length);
            RunRegion(&call);
        }
    }

    /// <summary>Resample the volume using an inverse affine transform in XYZ coordinates and a constant background. Supply full-XY slabs and descriptor workspace as needed.</summary>
    /// <param name="shape">Logical depth, height and width in pixels, including planes outside this call.</param>
    /// <param name="slabs">Consecutive full-XY slabs with global starting Z, including required neighbors.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="output">Global output dimensions. A window writes only its requested Z interval.</param>
    /// <param name="rows">Three inverse affine rows of four coefficients mapping output XYZ to input XYZ.</param>
    /// <param name="background">Constant sample value outside the input domain.</param>
    /// <param name="dst">Writable result, disjoint from the inputs and workspace.</param>
    /// <param name="workspace">Eight-byte-aligned bytes from WindowWorkspaceBytes(slabs.Length). Omit only if the result is zero.</param>
    public static void AffineWindowInto(Shape3 shape, ReadOnlySpan<Plane> slabs, ulong z, Shape3 output,
        ReadOnlySpan<double> rows, float background, Span<float> dst, Span<byte> workspace = default)
    {
        var call = RegionFor<float>(shape, RegionOp.Affine, z);
        if (rows.Length != 12) throw new ArgumentException("Expected three inverse XYZ rows.");
        call.Output = output;
        call.A = BitConverter.SingleToUInt32Bits(background);
        for (int i = 0; i < 12; ++i) call.Real[i] = rows[i];
        fixed (float* pdst = dst)
        {
            call.Dst[0] = Loan.Of(pdst, dst.Length);
            RunWindow<float>(&call, slabs, workspace);
        }
    }

    private static void CorrelateBoundary<T, K>(Shape3 shape, ReadOnlySpan<T> src, Shape3 kernel,
        ReadOnlySpan<K> weights, Span<T> dst, Boundary boundary, double cval)
        where T : unmanaged where K : unmanaged
    {
        var call = RegionFor<T>(shape, RegionOp.Correlate);
        call.Real[0] = (byte)boundary;
        call.Real[1] = cval;
        fixed (T* input = src)
        fixed (K* taps = weights)
        fixed (T* pdst = dst)
        {
            call.Source = Loan.Of(input, src.Length);
            Kernel<T, K>(ref call, kernel, taps, weights.Length);
            call.Dst[0] = Loan.Of(pdst, dst.Length);
            RunRegion(&call);
        }
    }

    private static void MedianConstant<T>(Shape3 shape, ReadOnlySpan<T> src, uint radius,
        Span<T> dst, Span<T> scratch, T cval) where T : unmanaged
    {
        var call = RegionFor<T>(shape, RegionOp.Median);
        call.A = radius;
        call.B = (byte)Boundary.Constant;
        if (sizeof(T) > sizeof(ulong)) throw new ArgumentException("Invalid sample type.");
        *(T*)&call.C = cval;
        fixed (T* input = src, p = dst, w = scratch)
        {
            call.Source = Loan.Of(input, src.Length);
            call.Dst[0] = Loan.Of(p, dst.Length);
            call.Work[0] = Loan.Of(w, scratch.Length);
            RunRegion(&call);
        }
    }

    /// <summary>Convolve a volume with a centered 3D kernel using the same precision as ConvolvePlaneInto.</summary>
    /// <param name="shape">Logical depth, height and width in pixels, including planes outside this call.</param>
    /// <param name="src">Active input samples in logical order, excluding pool capacity.</param>
    /// <param name="kernel">Odd depth, height and width of the coefficient array.</param>
    /// <param name="weights">ZYX kernel coefficients. A tap at offset d multiplies the sample at p − d.</param>
    /// <param name="dst">Writable result, disjoint from the inputs and workspace.</param>
    /// <param name="boundary">Physical exterior rule, zero by default.</param>
    /// <param name="cval">Finite sample for constant extension.</param>
    public static void ConvolveInto<T, K>(Shape3 shape, ReadOnlySpan<T> src, Shape3 kernel, ReadOnlySpan<K> weights,
        Span<T> dst, Boundary boundary = Boundary.Zero, double cval = 0)
        where T : unmanaged where K : unmanaged
    {
        var call = RegionFor<T>(shape, RegionOp.Convolve);
        call.Real[0] = (byte)boundary;
        call.Real[1] = cval;
        fixed (T* input = src)
        fixed (K* taps = weights)
        fixed (T* pdst = dst)
        {
            call.Source = Loan.Of(input, src.Length);
            Kernel<T, K>(ref call, kernel, taps, weights.Length);
            call.Dst[0] = Loan.Of(pdst, dst.Length);
            RunRegion(&call);
        }
    }

    /// <summary>Convolve a volume with a centered 3D kernel using the same precision as ConvolvePlaneInto. Supply full-XY slabs and descriptor workspace as needed.</summary>
    /// <param name="shape">Logical depth, height and width in pixels, including planes outside this call.</param>
    /// <param name="slabs">Consecutive full-XY slabs with global starting Z, including required neighbors.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="kernel">Odd depth, height and width of the coefficient array.</param>
    /// <param name="weights">ZYX kernel coefficients. A tap at offset d multiplies the sample at p − d.</param>
    /// <param name="dst">Writable result, disjoint from the inputs and workspace.</param>
    /// <param name="workspace">Eight-byte-aligned bytes from WindowWorkspaceBytes(slabs.Length). Omit only if the result is zero.</param>
    /// <param name="boundary">Physical exterior rule, zero by default.</param>
    /// <param name="cval">Finite sample for constant extension.</param>
    public static void ConvolveWindowInto<T, K>(Shape3 shape, ReadOnlySpan<Plane> slabs, ulong z, Shape3 kernel,
        ReadOnlySpan<K> weights, Span<T> dst, Span<byte> workspace = default, Boundary boundary = Boundary.Zero, double cval = 0)
        where T : unmanaged where K : unmanaged
    {
        var call = RegionFor<T>(shape, RegionOp.Convolve, z);
        call.Real[0] = (byte)boundary;
        call.Real[1] = cval;
        fixed (K* taps = weights)
        fixed (T* pdst = dst)
        {
            Kernel<T, K>(ref call, kernel, taps, weights.Length);
            call.Dst[0] = Loan.Of(pdst, dst.Length);
            RunWindow<T>(&call, slabs, workspace);
        }
    }

    /// <summary>Filter the image by convolving along one axis using the same precision as ConvolvePlaneInto.</summary>
    /// <param name="shape">Logical depth, height and width in pixels, including planes outside this call.</param>
    /// <param name="src">Active input samples in logical order, excluding pool capacity.</param>
    /// <param name="axis">Spatial axis along which to sample.</param>
    /// <param name="weights">Odd-length kernel reversed about its middle tap for convolution.</param>
    /// <param name="dst">Writable result, disjoint from the inputs and workspace.</param>
    /// <param name="boundary">Physical exterior rule, zero by default.</param>
    /// <param name="cval">Finite sample for constant extension.</param>
    public static void ConvolveAxisInto<T, K>(Shape3 shape, ReadOnlySpan<T> src, Axis axis, ReadOnlySpan<K> weights,
        Span<T> dst, Boundary boundary = Boundary.Zero, double cval = 0)
        where T : unmanaged where K : unmanaged
    {
        var call = RegionFor<T>(shape, RegionOp.ConvolveAxis);
        call.Real[0] = (byte)boundary;
        call.Real[1] = cval;
        fixed (T* input = src)
        fixed (K* taps = weights)
        fixed (T* pdst = dst)
        {
            call.Source = Loan.Of(input, src.Length);
            Kernel<T, K>(ref call, default, taps, weights.Length);
            call.A = (ulong)axis;
            call.Dst[0] = Loan.Of(pdst, dst.Length);
            RunRegion(&call);
        }
    }

    /// <summary>Filter the image by convolving along one axis using the same precision as ConvolvePlaneInto. Supply full-XY slabs and descriptor workspace as needed.</summary>
    /// <param name="shape">Logical depth, height and width in pixels, including planes outside this call.</param>
    /// <param name="slabs">Consecutive full-XY slabs with global starting Z, including required neighbors.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="axis">Spatial axis along which to sample.</param>
    /// <param name="weights">Odd-length kernel reversed about its middle tap for convolution.</param>
    /// <param name="dst">Writable result, disjoint from the inputs and workspace.</param>
    /// <param name="workspace">Eight-byte-aligned bytes from WindowWorkspaceBytes(slabs.Length). Omit only if the result is zero.</param>
    /// <param name="boundary">Physical exterior rule, zero by default.</param>
    /// <param name="cval">Finite sample for constant extension.</param>
    public static void ConvolveAxisWindowInto<T, K>(Shape3 shape, ReadOnlySpan<Plane> slabs, ulong z, Axis axis,
        ReadOnlySpan<K> weights, Span<T> dst, Span<byte> workspace = default, Boundary boundary = Boundary.Zero, double cval = 0)
        where T : unmanaged where K : unmanaged
    {
        var call = RegionFor<T>(shape, RegionOp.ConvolveAxis, z);
        call.Real[0] = (byte)boundary;
        call.Real[1] = cval;
        fixed (K* taps = weights)
        fixed (T* pdst = dst)
        {
            Kernel<T, K>(ref call, default, taps, weights.Length);
            call.A = (ulong)axis;
            call.Dst[0] = Loan.Of(pdst, dst.Length);
            RunWindow<T>(&call, slabs, workspace);
        }
    }

    /// <summary>Cross-correlate the requested planes with an odd ZYX kernel in sampling order using the same precision as CorrelateInto. Supply full-XY slabs and descriptor workspace as needed.</summary>
    /// <param name="shape">Logical depth, height and width in pixels, including planes outside this call.</param>
    /// <param name="slabs">Consecutive full-XY slabs with global starting Z, including required neighbors.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="kernel">Odd depth, height and width of the coefficient array.</param>
    /// <param name="weights">Coefficients in ZYX sampling order, centered on the output sample.</param>
    /// <param name="dst">Writable result, disjoint from the inputs and workspace.</param>
    /// <param name="workspace">Eight-byte-aligned bytes from WindowWorkspaceBytes(slabs.Length). Omit only if the result is zero.</param>
    /// <param name="boundary">Physical exterior rule, zero by default.</param>
    /// <param name="cval">Finite sample for constant extension.</param>
    public static void CorrelateWindowInto<T, K>(Shape3 shape, ReadOnlySpan<Plane> slabs, ulong z, Shape3 kernel,
        ReadOnlySpan<K> weights, Span<T> dst, Span<byte> workspace = default, Boundary boundary = Boundary.Zero, double cval = 0)
        where T : unmanaged where K : unmanaged
    {
        var call = RegionFor<T>(shape, RegionOp.Correlate, z);
        call.Real[0] = (byte)boundary;
        call.Real[1] = cval;
        fixed (K* taps = weights)
        fixed (T* pdst = dst)
        {
            Kernel<T, K>(ref call, kernel, taps, weights.Length);
            call.Dst[0] = Loan.Of(pdst, dst.Length);
            RunWindow<T>(&call, slabs, workspace);
        }
    }

    /// <summary>Estimate a first through sixth partial derivative along the selected axis, treating samples outside the volume as zero. A unit ramp has first derivative +1 in the interior.</summary>
    /// <param name="shape">Logical depth, height and width in pixels, including planes outside this call.</param>
    /// <param name="src">Active input samples in logical order, excluding pool capacity.</param>
    /// <param name="axis">Spatial axis along which to sample.</param>
    /// <param name="order">Finite difference order from 1 through 6.</param>
    /// <param name="dst">Writable result, disjoint from the inputs and workspace.</param>
    public static void DerivativeInto(Shape3 shape, ReadOnlySpan<float> src, Axis axis, uint order, Span<float> dst)
    {
        var call = RegionFor<float>(shape, RegionOp.Derivative);
        call.A = (ulong)axis;
        call.B = order;
        fixed (float* input = src)
        fixed (float* pdst = dst)
        {
            call.Source = Loan.Of(input, src.Length);
            call.Dst[0] = Loan.Of(pdst, dst.Length);
            RunRegion(&call);
        }
    }

    /// <summary>Estimate a first through sixth partial derivative along the selected axis, treating samples outside the volume as zero. A unit ramp has first derivative +1 in the interior. Supply full-XY slabs and descriptor workspace as needed.</summary>
    /// <param name="shape">Logical depth, height and width in pixels, including planes outside this call.</param>
    /// <param name="slabs">Consecutive full-XY slabs with global starting Z, including required neighbors.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="axis">Spatial axis along which to sample.</param>
    /// <param name="order">Finite difference order from 1 through 6.</param>
    /// <param name="dst">Writable result, disjoint from the inputs and workspace.</param>
    /// <param name="workspace">Eight-byte-aligned bytes from WindowWorkspaceBytes(slabs.Length). Omit only if the result is zero.</param>
    public static void DerivativeWindowInto(Shape3 shape, ReadOnlySpan<Plane> slabs, ulong z, Axis axis, uint order,
        Span<float> dst, Span<byte> workspace = default)
    {
        var call = RegionFor<float>(shape, RegionOp.Derivative, z);
        call.A = (ulong)axis;
        call.B = order;
        fixed (float* pdst = dst)
        {
            call.Dst[0] = Loan.Of(pdst, dst.Length);
            RunWindow<float>(&call, slabs, workspace);
        }
    }

    /// <summary>Measure edge strength with the 3D Sobel gradient using normalized smoothing weights and zero outside the volume.</summary>
    /// <param name="shape">Logical depth, height and width in pixels, including planes outside this call.</param>
    /// <param name="src">Active input samples in logical order, excluding pool capacity.</param>
    /// <param name="dst">Writable result, disjoint from the inputs and workspace.</param>
    public static void SobelMagnitudeInto(Shape3 shape, ReadOnlySpan<float> src, Span<float> dst)
    {
        var call = RegionFor<float>(shape, RegionOp.Sobel);
        fixed (float* input = src)
        fixed (float* pdst = dst)
        {
            call.Source = Loan.Of(input, src.Length);
            call.Dst[0] = Loan.Of(pdst, dst.Length);
            RunRegion(&call);
        }
    }

    /// <summary>Measure edge strength with the 3D Sobel gradient using normalized smoothing weights and zero outside the volume. Supply full-XY slabs and descriptor workspace as needed.</summary>
    /// <param name="shape">Logical depth, height and width in pixels, including planes outside this call.</param>
    /// <param name="slabs">Consecutive full-XY slabs with global starting Z, including required neighbors.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="dst">Writable result, disjoint from the inputs and workspace.</param>
    /// <param name="workspace">Eight-byte-aligned bytes from WindowWorkspaceBytes(slabs.Length). Omit only if the result is zero.</param>
    public static void SobelMagnitudeWindowInto(Shape3 shape, ReadOnlySpan<Plane> slabs, ulong z, Span<float> dst,
        Span<byte> workspace = default)
    {
        var call = RegionFor<float>(shape, RegionOp.Sobel, z);
        fixed (float* pdst = dst)
        {
            call.Dst[0] = Loan.Of(pdst, dst.Length);
            RunWindow<float>(&call, slabs, workspace);
        }
    }

    /// <summary>Estimate how quickly intensity changes along X, Y and Z at each voxel. Each component uses (next − previous) / 2. The Z exterior is zero.</summary>
    /// <param name="shape">Logical depth, height and width in pixels, including planes outside this call.</param>
    /// <param name="src">Active input samples in logical order, excluding pool capacity.</param>
    /// <param name="dx">Writable X derivative, one value per output sample.</param>
    /// <param name="dy">Writable Y derivative, one value per output sample.</param>
    /// <param name="dz">Writable Z derivative, one value per output sample.</param>
    /// <param name="boundary">How to extend the image at a physical XY edge.</param>
    /// <param name="cval">Finite sample for constant XY extension.</param>
    public static void GradientInto(Shape3 shape, ReadOnlySpan<float> src, Span<float> dx, Span<float> dy,
        Span<float> dz, PlaneBoundary boundary = PlaneBoundary.Zero, float cval = 0)
    {
        var call = RegionFor<float>(shape, RegionOp.Gradient);
        call.A = (ulong)boundary;
        call.Real[0] = cval;
        fixed (float* input = src)
        fixed (float* pdx = dx, pdy = dy, pdz = dz)
        {
            call.Source = Loan.Of(input, src.Length);
            call.Dst[0] = Loan.Of(pdx, dx.Length);
            call.Dst[1] = Loan.Of(pdy, dy.Length);
            call.Dst[2] = Loan.Of(pdz, dz.Length);
            RunRegion(&call);
        }
    }

    /// <summary>Estimate how quickly intensity changes along X, Y and Z at each voxel. Each component uses (next − previous) / 2. The Z exterior is zero. Supply full-XY slabs and descriptor workspace as needed.</summary>
    /// <param name="shape">Logical depth, height and width in pixels, including planes outside this call.</param>
    /// <param name="slabs">Consecutive full-XY slabs with global starting Z, including required neighbors.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="dx">Writable X derivative, one value per output sample.</param>
    /// <param name="dy">Writable Y derivative, one value per output sample.</param>
    /// <param name="dz">Writable Z derivative, one value per output sample.</param>
    /// <param name="boundary">How to extend the image at a physical XY edge.</param>
    /// <param name="workspace">Eight-byte-aligned bytes from WindowWorkspaceBytes(slabs.Length). Omit only if the result is zero.</param>
    /// <param name="cval">Finite sample for constant XY extension.</param>
    public static void GradientWindowInto(Shape3 shape, ReadOnlySpan<Plane> slabs, ulong z, Span<float> dx,
        Span<float> dy, Span<float> dz, PlaneBoundary boundary = PlaneBoundary.Zero, Span<byte> workspace = default, float cval = 0)
    {
        var call = RegionFor<float>(shape, RegionOp.Gradient, z);
        call.A = (ulong)boundary;
        call.Real[0] = cval;
        fixed (float* pdx = dx, pdy = dy, pdz = dz)
        {
            call.Dst[0] = Loan.Of(pdx, dx.Length);
            call.Dst[1] = Loan.Of(pdy, dy.Length);
            call.Dst[2] = Loan.Of(pdz, dz.Length);
            RunWindow<float>(&call, slabs, workspace);
        }
    }

    /// <summary>Compute the Hessian at each voxel. Its six independent second derivatives describe axial curvature and changes in slope across axes. The Z exterior is zero.</summary>
    /// <param name="shape">Logical depth, height and width in pixels, including planes outside this call.</param>
    /// <param name="src">Active input samples in logical order, excluding pool capacity.</param>
    /// <param name="xx">Writable XX component, one entry per symmetric matrix.</param>
    /// <param name="xy">Writable XY component, one entry per symmetric matrix.</param>
    /// <param name="xz">Writable XZ component, one entry per symmetric matrix.</param>
    /// <param name="yy">Writable YY component, one entry per symmetric matrix.</param>
    /// <param name="yz">Writable YZ component, one entry per symmetric matrix.</param>
    /// <param name="zz">Writable ZZ component, one entry per symmetric matrix.</param>
    /// <param name="boundary">How to extend the image at a physical XY edge.</param>
    /// <param name="cval">Finite sample for constant XY extension.</param>
    public static void HessianInto(Shape3 shape, ReadOnlySpan<float> src, Span<float> xx, Span<float> xy,
        Span<float> xz, Span<float> yy, Span<float> yz, Span<float> zz, PlaneBoundary boundary = PlaneBoundary.Zero, float cval = 0)
    {
        var call = RegionFor<float>(shape, RegionOp.Hessian);
        call.A = (ulong)boundary;
        call.Real[0] = cval;
        fixed (float* input = src)
        fixed (float* pxx = xx, pxy = xy, pxz = xz, pyy = yy, pyz = yz, pzz = zz)
        {
            call.Source = Loan.Of(input, src.Length);
            call.Dst[0] = Loan.Of(pxx, xx.Length);
            call.Dst[1] = Loan.Of(pxy, xy.Length);
            call.Dst[2] = Loan.Of(pxz, xz.Length);
            call.Dst[3] = Loan.Of(pyy, yy.Length);
            call.Dst[4] = Loan.Of(pyz, yz.Length);
            call.Dst[5] = Loan.Of(pzz, zz.Length);
            RunRegion(&call);
        }
    }

    /// <summary>Compute the Hessian at each voxel. Its six independent second derivatives describe axial curvature and changes in slope across axes. The Z exterior is zero. Supply full-XY slabs and descriptor workspace as needed.</summary>
    /// <param name="shape">Logical depth, height and width in pixels, including planes outside this call.</param>
    /// <param name="slabs">Consecutive full-XY slabs with global starting Z, including required neighbors.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="xx">Writable XX component, one entry per symmetric matrix.</param>
    /// <param name="xy">Writable XY component, one entry per symmetric matrix.</param>
    /// <param name="xz">Writable XZ component, one entry per symmetric matrix.</param>
    /// <param name="yy">Writable YY component, one entry per symmetric matrix.</param>
    /// <param name="yz">Writable YZ component, one entry per symmetric matrix.</param>
    /// <param name="zz">Writable ZZ component, one entry per symmetric matrix.</param>
    /// <param name="boundary">How to extend the image at a physical XY edge.</param>
    /// <param name="workspace">Eight-byte-aligned bytes from WindowWorkspaceBytes(slabs.Length). Omit only if the result is zero.</param>
    /// <param name="cval">Finite sample for constant XY extension.</param>
    public static void HessianWindowInto(Shape3 shape, ReadOnlySpan<Plane> slabs, ulong z, Span<float> xx,
        Span<float> xy, Span<float> xz, Span<float> yy, Span<float> yz, Span<float> zz,
        PlaneBoundary boundary = PlaneBoundary.Zero, Span<byte> workspace = default, float cval = 0)
    {
        var call = RegionFor<float>(shape, RegionOp.Hessian, z);
        call.A = (ulong)boundary;
        call.Real[0] = cval;
        fixed (float* pxx = xx, pxy = xy, pxz = xz, pyy = yy, pyz = yz, pzz = zz)
        {
            call.Dst[0] = Loan.Of(pxx, xx.Length);
            call.Dst[1] = Loan.Of(pxy, xy.Length);
            call.Dst[2] = Loan.Of(pxz, xz.Length);
            call.Dst[3] = Loan.Of(pyy, yy.Length);
            call.Dst[4] = Loan.Of(pyz, yz.Length);
            call.Dst[5] = Loan.Of(pzz, zz.Length);
            RunWindow<float>(&call, slabs, workspace);
        }
    }

    /// <summary>Compute the Laplacian by summing the three axial second derivatives. Apply the chosen boundary rule in XY and zero outside Z.</summary>
    /// <param name="shape">Logical depth, height and width in pixels, including planes outside this call.</param>
    /// <param name="src">Active input samples in logical order, excluding pool capacity.</param>
    /// <param name="dst">Writable result, disjoint from the inputs and workspace.</param>
    /// <param name="boundary">How to extend the image at a physical XY edge.</param>
    /// <param name="cval">Finite sample for constant XY extension.</param>
    public static void LaplacianInto(Shape3 shape, ReadOnlySpan<float> src, Span<float> dst,
        PlaneBoundary boundary = PlaneBoundary.Zero, float cval = 0)
    {
        var call = RegionFor<float>(shape, RegionOp.Laplacian);
        call.A = (ulong)boundary;
        call.Real[0] = cval;
        fixed (float* input = src)
        fixed (float* pdst = dst)
        {
            call.Source = Loan.Of(input, src.Length);
            call.Dst[0] = Loan.Of(pdst, dst.Length);
            RunRegion(&call);
        }
    }

    /// <summary>Compute the Laplacian by summing the three axial second derivatives. Apply the chosen boundary rule in XY and zero outside Z. Supply full-XY slabs and descriptor workspace as needed.</summary>
    /// <param name="shape">Logical depth, height and width in pixels, including planes outside this call.</param>
    /// <param name="slabs">Consecutive full-XY slabs with global starting Z, including required neighbors.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="dst">Writable result, disjoint from the inputs and workspace.</param>
    /// <param name="boundary">How to extend the image at a physical XY edge.</param>
    /// <param name="workspace">Eight-byte-aligned bytes from WindowWorkspaceBytes(slabs.Length). Omit only if the result is zero.</param>
    /// <param name="cval">Finite sample for constant XY extension.</param>
    public static void LaplacianWindowInto(Shape3 shape, ReadOnlySpan<Plane> slabs, ulong z, Span<float> dst,
        PlaneBoundary boundary = PlaneBoundary.Zero, Span<byte> workspace = default, float cval = 0)
    {
        var call = RegionFor<float>(shape, RegionOp.Laplacian, z);
        call.A = (ulong)boundary;
        call.Real[0] = cval;
        fixed (float* pdst = dst)
        {
            call.Dst[0] = Loan.Of(pdst, dst.Length);
            RunWindow<float>(&call, slabs, workspace);
        }
    }

    /// <summary>Describe local image orientation using the six independent components of the structure tensor. Size scratch with StructureTensorWorkspaceLength.</summary>
    /// <param name="shape">Logical depth, height and width in pixels, including planes outside this call.</param>
    /// <param name="src">Active input samples in logical order, excluding pool capacity.</param>
    /// <param name="sigma">Gaussian standard deviation in sample units.</param>
    /// <param name="radius">Support in samples on either side of the center.</param>
    /// <param name="rho">Gaussian integration scale for gradient products in sample units.</param>
    /// <param name="integrationRadius">Half width of the integration kernel in samples.</param>
    /// <param name="scratch">Disjoint Float32 workspace from StructureTensorWorkspaceLength for this interval.</param>
    /// <param name="xx">Writable XX component, one entry per symmetric matrix.</param>
    /// <param name="xy">Writable XY component, one entry per symmetric matrix.</param>
    /// <param name="xz">Writable XZ component, one entry per symmetric matrix.</param>
    /// <param name="yy">Writable YY component, one entry per symmetric matrix.</param>
    /// <param name="yz">Writable YZ component, one entry per symmetric matrix.</param>
    /// <param name="zz">Writable ZZ component, one entry per symmetric matrix.</param>
    public static void StructureTensorInto(Shape3 shape, ReadOnlySpan<float> src, double sigma, uint radius,
        double rho, uint integrationRadius, Span<float> scratch, Span<float> xx, Span<float> xy, Span<float> xz,
        Span<float> yy, Span<float> yz, Span<float> zz)
    {
        var call = RegionFor<float>(shape, RegionOp.Tensor);
        Tensor(&call, sigma, radius, rho, integrationRadius);
        fixed (float* input = src)
        fixed (float* pscratch = scratch, pxx = xx, pxy = xy, pxz = xz, pyy = yy, pyz = yz, pzz = zz)
        {
            call.Source = Loan.Of(input, src.Length);
            call.Work[0] = Loan.Of(pscratch, scratch.Length);
            call.Dst[0] = Loan.Of(pxx, xx.Length);
            call.Dst[1] = Loan.Of(pxy, xy.Length);
            call.Dst[2] = Loan.Of(pxz, xz.Length);
            call.Dst[3] = Loan.Of(pyy, yy.Length);
            call.Dst[4] = Loan.Of(pyz, yz.Length);
            call.Dst[5] = Loan.Of(pzz, zz.Length);
            RunRegion(&call);
        }
    }

    /// <summary>Describe local image orientation using the six independent components of the structure tensor. Size scratch with StructureTensorWorkspaceLength. Supply full-XY slabs and descriptor workspace as needed.</summary>
    /// <param name="shape">Logical depth, height and width in pixels, including planes outside this call.</param>
    /// <param name="slabs">Consecutive full-XY slabs with global starting Z, including required neighbors.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="sigma">Gaussian standard deviation in sample units.</param>
    /// <param name="radius">Support in samples on either side of the center.</param>
    /// <param name="rho">Gaussian integration scale for gradient products in sample units.</param>
    /// <param name="integrationRadius">Half width of the integration kernel in samples.</param>
    /// <param name="scratch">Disjoint Float32 workspace from StructureTensorWorkspaceLength for this interval.</param>
    /// <param name="xx">Writable XX component, one entry per symmetric matrix.</param>
    /// <param name="xy">Writable XY component, one entry per symmetric matrix.</param>
    /// <param name="xz">Writable XZ component, one entry per symmetric matrix.</param>
    /// <param name="yy">Writable YY component, one entry per symmetric matrix.</param>
    /// <param name="yz">Writable YZ component, one entry per symmetric matrix.</param>
    /// <param name="zz">Writable ZZ component, one entry per symmetric matrix.</param>
    /// <param name="workspace">Eight-byte-aligned bytes from WindowWorkspaceBytes(slabs.Length). Omit only if the result is zero.</param>
    public static void StructureTensorWindowInto(Shape3 shape, ReadOnlySpan<Plane> slabs, ulong z, double sigma,
        uint radius, double rho, uint integrationRadius, Span<float> scratch, Span<float> xx, Span<float> xy,
        Span<float> xz, Span<float> yy, Span<float> yz, Span<float> zz, Span<byte> workspace = default)
    {
        var call = RegionFor<float>(shape, RegionOp.Tensor, z);
        Tensor(&call, sigma, radius, rho, integrationRadius);
        fixed (float* pscratch = scratch, pxx = xx, pxy = xy, pxz = xz, pyy = yy, pyz = yz, pzz = zz)
        {
            call.Work[0] = Loan.Of(pscratch, scratch.Length);
            call.Dst[0] = Loan.Of(pxx, xx.Length);
            call.Dst[1] = Loan.Of(pxy, xy.Length);
            call.Dst[2] = Loan.Of(pxz, xz.Length);
            call.Dst[3] = Loan.Of(pyy, yy.Length);
            call.Dst[4] = Loan.Of(pyz, yz.Length);
            call.Dst[5] = Loan.Of(pzz, zz.Length);
            RunWindow<float>(&call, slabs, workspace);
        }
    }

    /// <summary>Measure the distance to the opposite mask class within a band around the boundary. Foreground distances are negative. Use DistanceScratchFor and supply line storage in doubles.</summary>
    /// <param name="shape">Logical depth, height and width in pixels, including planes outside this call.</param>
    /// <param name="src">Active input samples in logical order, excluding pool capacity.</param>
    /// <param name="radius">Positive band radius. Distances at or beyond this cutoff become NaN.</param>
    /// <param name="field">Reusable Float64 field sized by DistanceScratchFor.</param>
    /// <param name="line">Float64 envelope storage. Convert LineBytes from DistanceScratchFor to double elements.</param>
    /// <param name="dst">Writable result, disjoint from the inputs and workspace.</param>
    public static void SignedDistanceInto(Shape3 shape, ReadOnlySpan<byte> src, uint radius, Span<double> field,
        Span<double> line, Span<float> dst)
    {
        var call = RegionFor<byte>(shape, RegionOp.Distance);
        call.A = radius;
        fixed (byte* input = src)
        fixed (double* pfield = field, pline = line)
        fixed (float* pdst = dst)
        {
            call.Source = Loan.Of(input, src.Length);
            call.Work[0] = Loan.Of(pfield, field.Length);
            call.Work[1] = Loan.Of(pline, line.Length);
            call.Dst[0] = Loan.Of(pdst, dst.Length);
            RunRegion(&call);
        }
    }

    /// <summary>Measure the distance to the opposite mask class within a band around the boundary. Foreground distances are negative. Use DistanceScratchFor and supply line storage in doubles. Supply full-XY slabs and descriptor workspace as needed.</summary>
    /// <param name="shape">Logical depth, height and width in pixels, including planes outside this call.</param>
    /// <param name="slabs">Consecutive full-XY slabs with global starting Z, including required neighbors.</param>
    /// <param name="z">Zero-based global Z of the first output plane.</param>
    /// <param name="radius">Positive band radius. Distances at or beyond this cutoff become NaN.</param>
    /// <param name="field">Reusable Float64 field sized by DistanceScratchFor.</param>
    /// <param name="line">Float64 envelope storage. Convert LineBytes from DistanceScratchFor to double elements.</param>
    /// <param name="dst">Writable result, disjoint from the inputs and workspace.</param>
    /// <param name="workspace">Eight-byte-aligned bytes from WindowWorkspaceBytes(slabs.Length). Omit only if the result is zero.</param>
    public static void SignedDistanceWindowInto(Shape3 shape, ReadOnlySpan<Plane> slabs, ulong z, uint radius,
        Span<double> field, Span<double> line, Span<float> dst, Span<byte> workspace = default)
    {
        var call = RegionFor<byte>(shape, RegionOp.Distance, z);
        call.A = radius;
        fixed (double* pfield = field, pline = line)
        fixed (float* pdst = dst)
        {
            call.Work[0] = Loan.Of(pfield, field.Length);
            call.Work[1] = Loan.Of(pline, line.Length);
            call.Dst[0] = Loan.Of(pdst, dst.Length);
            RunWindow<byte>(&call, slabs, workspace);
        }
    }

    /// <summary>Remove small objects or fill enclosed holes with a nonzero fill byte. Requires full coverage.</summary>
    /// <param name="shape">Logical depth, height and width in pixels, including planes outside this call.</param>
    /// <param name="src">Active input samples in logical order, excluding pool capacity.</param>
    /// <param name="limit">Component size cutoff in voxels.</param>
    /// <param name="labels">Writable label workspace for the complete volume.</param>
    /// <param name="parents">Mutable union-find table, including entry zero for background.</param>
    /// <param name="sizes">Mutable component counts indexed by label.</param>
    /// <param name="dst">Writable result, disjoint from the inputs and workspace.</param>
    /// <param name="fill">Zero selects removal. A nonzero byte fills enclosed holes with that value.</param>
    public static void EditInto(Shape3 shape, ReadOnlySpan<byte> src, uint limit, Span<uint> labels,
        Span<uint> parents, Span<ulong> sizes, Span<byte> dst, byte fill = 0)
    {
        var call = RegionFor<byte>(shape, RegionOp.Edit);
        call.A = limit;
        call.B = fill;
        fixed (byte* input = src)
        fixed (uint* plabels = labels, pparents = parents)
        fixed (ulong* psizes = sizes)
        fixed (byte* pdst = dst)
        {
            call.Source = Loan.Of(input, src.Length);
            call.Work[0] = Loan.Of(plabels, labels.Length);
            call.Work[1] = Loan.Of(pparents, parents.Length);
            call.Work[2] = Loan.Of(psizes, sizes.Length);
            call.Dst[0] = Loan.Of(pdst, dst.Length);
            RunRegion(&call);
        }
    }

    /// <summary>Remove small objects or fill enclosed holes with a nonzero fill byte. Requires full coverage. Supply full-XY slabs and descriptor workspace as needed.</summary>
    /// <param name="shape">Logical depth, height and width in pixels, including planes outside this call.</param>
    /// <param name="slabs">Consecutive full-XY slabs with global starting Z, including required neighbors.</param>
    /// <param name="limit">Component size cutoff in voxels.</param>
    /// <param name="labels">Writable label workspace for the complete volume.</param>
    /// <param name="parents">Mutable union-find table, including entry zero for background.</param>
    /// <param name="sizes">Mutable component counts indexed by label.</param>
    /// <param name="dst">Writable result, disjoint from the inputs and workspace.</param>
    /// <param name="fill">Zero selects removal. A nonzero byte fills enclosed holes with that value.</param>
    /// <param name="workspace">Eight-byte-aligned bytes from WindowWorkspaceBytes(slabs.Length). Omit only if the result is zero.</param>
    public static void EditWindowInto(Shape3 shape, ReadOnlySpan<Plane> slabs, uint limit, Span<uint> labels,
        Span<uint> parents, Span<ulong> sizes, Span<byte> dst, byte fill = 0, Span<byte> workspace = default)
    {
        var call = RegionFor<byte>(shape, RegionOp.Edit);
        call.A = limit;
        call.B = fill;
        fixed (uint* plabels = labels, pparents = parents)
        fixed (ulong* psizes = sizes)
        fixed (byte* pdst = dst)
        {
            call.Work[0] = Loan.Of(plabels, labels.Length);
            call.Work[1] = Loan.Of(pparents, parents.Length);
            call.Work[2] = Loan.Of(psizes, sizes.Length);
            call.Dst[0] = Loan.Of(pdst, dst.Length);
            RunWindow<byte>(&call, slabs, workspace);
        }
    }
}
