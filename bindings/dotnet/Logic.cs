using System;
using System.Runtime.InteropServices;

namespace ChunkProcessing;

// These int32 codes are part of the private C interface.
/// <summary>Byte operations on equal-length inputs.</summary>
public enum Logic
{
    /// <summary>Bitwise intersection.</summary>
    And = 0,
    /// <summary>Bitwise union.</summary>
    Or = 1,
    /// <summary>Bitwise exclusive or.</summary>
    Xor = 2,
    /// <summary>One for a nonzero left sample and a zero right sample.</summary>
    Difference = 3,
}

public static unsafe partial class Native
{
    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_logic_u8(int op, byte* a, ulong na, byte* b, ulong nb,
        byte* dst, ulong len);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_not_u8(byte* src, ulong count, byte* dst, ulong len);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_squared_magnitude_f32(float* x, ulong nx, float* y, ulong ny,
        float* z, ulong nz, float* dst, ulong len);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_project3_f32(float* x, ulong nx, float* y, ulong ny,
        float* z, ulong nz, float* rows, ulong nr, float* a, ulong na,
        float* b, ulong nb, float* c, ulong nc);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_outer_product3_f32(float* gx, ulong nx, float* gy, ulong ny,
        float* gz, ulong nz, float* xx, ulong nxx, float* xy, ulong nxy, float* xz, ulong nxz,
        float* yy, ulong nyy, float* yz, ulong nyz, float* zz, ulong nzz);

    /// <summary>Apply a bitwise operation or directional mask difference into a separate byte span.</summary>
    /// <param name="op">Operation to apply in operand order.</param>
    /// <param name="a">Left operand.</param>
    /// <param name="b">Right operand.</param>
    /// <param name="dst">Writable result, disjoint from the inputs and workspace.</param>
    public static void LogicInto(Logic op, ReadOnlySpan<byte> a, ReadOnlySpan<byte> b, Span<byte> dst)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (byte* x = a, y = b, d = dst)
            Check(cp_v1_logic_u8((int)op, x, (ulong)a.Length, y, (ulong)b.Length, d, (ulong)dst.Length));
    }

    /// <summary>Write 1 where the input byte is zero and 0 elsewhere.</summary>
    /// <param name="src">Active input samples in logical order, excluding pool capacity.</param>
    /// <param name="dst">Writable result, disjoint from the inputs and workspace.</param>
    public static void NotInto(ReadOnlySpan<byte> src, Span<byte> dst)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (byte* s = src, d = dst)
            Check(cp_v1_not_u8(s, (ulong)src.Length, d, (ulong)dst.Length));
    }

    /// <summary>Sum the squares of corresponding XYZ components.</summary>
    /// <param name="x">X components, one per vector.</param>
    /// <param name="y">Y components, one per vector.</param>
    /// <param name="z">Z components, one per vector.</param>
    /// <param name="dst">Writable result, disjoint from the inputs and workspace.</param>
    public static void SquaredMagnitudeInto(ReadOnlySpan<float> x, ReadOnlySpan<float> y,
        ReadOnlySpan<float> z, Span<float> dst)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (float* px = x, py = y, pz = z, d = dst)
            Check(cp_v1_squared_magnitude_f32(px, (ulong)x.Length, py, (ulong)y.Length,
                pz, (ulong)z.Length, d, (ulong)dst.Length));
    }

    /// <summary>Multiply each XYZ vector by the supplied row-major basis into three component spans.</summary>
    /// <param name="x">X components, one per vector.</param>
    /// <param name="y">Y components, one per vector.</param>
    /// <param name="z">Z components, one per vector.</param>
    /// <param name="rows">Nine basis coefficients in row-major XYZ order.</param>
    /// <param name="a">Projection on basis row 1, one output per vector.</param>
    /// <param name="b">Projection on basis row 2, one output per vector.</param>
    /// <param name="c">Projection on basis row 3, one output per vector.</param>
    public static void Project3Into(ReadOnlySpan<float> x, ReadOnlySpan<float> y,
        ReadOnlySpan<float> z, ReadOnlySpan<float> rows, Span<float> a, Span<float> b, Span<float> c)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (float* px = x, py = y, pz = z, matrix = rows, pa = a, pb = b, pc = c)
            Check(cp_v1_project3_f32(px, (ulong)x.Length, py, (ulong)y.Length,
                pz, (ulong)z.Length, matrix, (ulong)rows.Length, pa, (ulong)a.Length,
                pb, (ulong)b.Length, pc, (ulong)c.Length));
    }

    /// <summary>Write the six symmetric products of existing XYZ gradient components.</summary>
    /// <param name="gx">Gradient along X, one value per pixel.</param>
    /// <param name="gy">Gradient along Y, one value per pixel.</param>
    /// <param name="gz">Gradient along Z, one value per pixel.</param>
    /// <param name="xx">Writable XX component, one entry per symmetric matrix.</param>
    /// <param name="xy">Writable XY component, one entry per symmetric matrix.</param>
    /// <param name="xz">Writable XZ component, one entry per symmetric matrix.</param>
    /// <param name="yy">Writable YY component, one entry per symmetric matrix.</param>
    /// <param name="yz">Writable YZ component, one entry per symmetric matrix.</param>
    /// <param name="zz">Writable ZZ component, one entry per symmetric matrix.</param>
    public static void OuterProduct3Into(ReadOnlySpan<float> gx, ReadOnlySpan<float> gy,
        ReadOnlySpan<float> gz, Span<float> xx, Span<float> xy, Span<float> xz,
        Span<float> yy, Span<float> yz, Span<float> zz)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (float* px = gx, py = gy, pz = gz, pxx = xx, pxy = xy, pxz = xz,
            pyy = yy, pyz = yz, pzz = zz)
            Check(cp_v1_outer_product3_f32(px, (ulong)gx.Length, py, (ulong)gy.Length,
                pz, (ulong)gz.Length, pxx, (ulong)xx.Length, pxy, (ulong)xy.Length,
                pxz, (ulong)xz.Length, pyy, (ulong)yy.Length, pyz, (ulong)yz.Length,
                pzz, (ulong)zz.Length));
    }
}
