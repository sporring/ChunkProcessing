using System;
using System.Runtime.InteropServices;

namespace ChunkProcessing;

public enum Arithmetic { Add = 0, Subtract = 1, Multiply = 2, DivideIeee = 3, Minimum = 4, Maximum = 5 }
public enum Unary { Abs = 0, Square = 1, Sqrt = 2, Log = 3 }
public enum Relation { Equal = 0, NotEqual = 1, Less = 2, LessEqual = 3, Greater = 4, GreaterEqual = 5 }

public static unsafe partial class Native
{
    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_arithmetic_f32(int op, float* a, ulong na, float* b, ulong nb, float* dst, ulong len);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_scalar_f32(int op, int left, float value, float* src, ulong n, float* dst, ulong len);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_unary_f32(int op, float* src, ulong n, float p, float q, float* dst, ulong len);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_range_f32(float* src, ulong n, float lo, float hi, byte* dst, ulong len);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_threshold_u8(byte* src, ulong n, byte level, byte* dst, ulong len);

    public static void ArithmeticInto(Arithmetic op, ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> dst)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (float* x = a, y = b, d = dst)
            Check(cp_v1_arithmetic_f32((int)op, x, (ulong)a.Length, y, (ulong)b.Length, d, (ulong)dst.Length));
    }

    public static void ArithmeticInto(Arithmetic op, ReadOnlySpan<float> a, float b, Span<float> dst)
        => ScalarInto(op, 0, b, a, dst);

    public static void ArithmeticInto(Arithmetic op, float a, ReadOnlySpan<float> b, Span<float> dst)
        => ScalarInto(op, 1, a, b, dst);

    private static void ScalarInto(Arithmetic op, int left, float value, ReadOnlySpan<float> src, Span<float> dst)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (float* x = src, d = dst)
            Check(cp_v1_scalar_f32((int)op, left, value, x, (ulong)src.Length, d, (ulong)dst.Length));
    }

    public static void UnaryInto(Unary op, ReadOnlySpan<float> src, Span<float> dst)
    {
        if ((uint)op > (uint)Unary.Log) throw new ArgumentOutOfRangeException(nameof(op));
        TransformInto((int)op, src, 0, 0, dst);
    }

    public static void ShiftScaleInto(ReadOnlySpan<float> src, float shift, float scale, Span<float> dst)
        => TransformInto(4, src, shift, scale, dst);

    public static void ClampInto(ReadOnlySpan<float> src, float lo, float hi, Span<float> dst)
        => TransformInto(5, src, lo, hi, dst);

    private static void TransformInto(int op, ReadOnlySpan<float> src, float p, float q, Span<float> dst)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (float* x = src, d = dst)
            Check(cp_v1_unary_f32(op, x, (ulong)src.Length, p, q, d, (ulong)dst.Length));
    }

    public static void RangeInto(ReadOnlySpan<float> src, float lo, float hi, Span<byte> dst)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (float* x = src)
        fixed (byte* d = dst)
            Check(cp_v1_range_f32(x, (ulong)src.Length, lo, hi, d, (ulong)dst.Length));
    }

    public static void ThresholdInto(ReadOnlySpan<byte> src, byte level, Span<byte> dst)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (byte* x = src, d = dst)
            Check(cp_v1_threshold_u8(x, (ulong)src.Length, level, d, (ulong)dst.Length));
    }

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_compare_f32(int op, float* a, ulong na, float* b, ulong nb, byte* dst, ulong len);

    public static void CompareInto(Relation op, ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<byte> dst)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (float* x = a, y = b)
        fixed (byte* d = dst)
            Check(cp_v1_compare_f32((int)op, x, (ulong)a.Length, y, (ulong)b.Length, d, (ulong)dst.Length));
    }

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_compare_u8(int op, byte* a, ulong na, byte* b, ulong nb, byte* dst, ulong len);

    public static void CompareInto(Relation op, ReadOnlySpan<byte> a, ReadOnlySpan<byte> b, Span<byte> dst)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (byte* x = a, y = b)
        fixed (byte* d = dst)
            Check(cp_v1_compare_u8((int)op, x, (ulong)a.Length, y, (ulong)b.Length, d, (ulong)dst.Length));
    }

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_compare_u16(int op, ushort* a, ulong na, ushort* b, ulong nb, byte* dst, ulong len);

    public static void CompareInto(Relation op, ReadOnlySpan<ushort> a, ReadOnlySpan<ushort> b, Span<byte> dst)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (ushort* x = a, y = b)
        fixed (byte* d = dst)
            Check(cp_v1_compare_u16((int)op, x, (ulong)a.Length, y, (ulong)b.Length, d, (ulong)dst.Length));
    }

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_cast_u8_f32(byte* src, ulong n, float* dst, ulong len);

    public static void CastInto(ReadOnlySpan<byte> src, Span<float> dst)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (byte* x = src)
        fixed (float* d = dst)
            Check(cp_v1_cast_u8_f32(x, (ulong)src.Length, d, (ulong)dst.Length));
    }

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_cast_u16_f32(ushort* src, ulong n, float* dst, ulong len);

    public static void CastInto(ReadOnlySpan<ushort> src, Span<float> dst)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (ushort* x = src)
        fixed (float* d = dst)
            Check(cp_v1_cast_u16_f32(x, (ulong)src.Length, d, (ulong)dst.Length));
    }

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_cast_f32_u8(float* src, ulong n, byte* dst, ulong len);

    public static void CastInto(ReadOnlySpan<float> src, Span<byte> dst)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (float* x = src)
        fixed (byte* d = dst)
            Check(cp_v1_cast_f32_u8(x, (ulong)src.Length, d, (ulong)dst.Length));
    }

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_cast_f32_u16(float* src, ulong n, ushort* dst, ulong len);

    public static void CastInto(ReadOnlySpan<float> src, Span<ushort> dst)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (float* x = src)
        fixed (ushort* d = dst)
            Check(cp_v1_cast_f32_u16(x, (ulong)src.Length, d, (ulong)dst.Length));
    }
}
