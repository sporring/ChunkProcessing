using System;
using System.Runtime.InteropServices;

namespace ChunkProcessing;

/// <summary>Pairwise Float32 arithmetic with optional scalar broadcasting.</summary>
public enum Arithmetic
{
    /// <summary>Sum of both operands.</summary>
    Add = 0,
    /// <summary>Left minus right.</summary>
    Subtract = 1,
    /// <summary>Product of both operands.</summary>
    Multiply = 2,
    /// <summary>IEEE division of left by right.</summary>
    DivideIeee = 3,
    /// <summary>Smaller operand.</summary>
    Minimum = 4,
    /// <summary>Larger operand.</summary>
    Maximum = 5,
}
/// <summary>Pointwise Float32 transform.</summary>
public enum Unary
{
    /// <summary>Absolute value.</summary>
    Abs = 0,
    /// <summary>Square of the sample.</summary>
    Square = 1,
    /// <summary>Square root.</summary>
    Sqrt = 2,
    /// <summary>Natural logarithm.</summary>
    Log = 3,
}
/// <summary>Pairwise comparison for a byte mask.</summary>
public enum Relation
{
    /// <summary>Equal operands.</summary>
    Equal = 0,
    /// <summary>Unequal operands.</summary>
    NotEqual = 1,
    /// <summary>Left is strictly smaller.</summary>
    Less = 2,
    /// <summary>Left is at most right.</summary>
    LessEqual = 3,
    /// <summary>Left is strictly larger.</summary>
    Greater = 4,
    /// <summary>Left is at least right.</summary>
    GreaterEqual = 5,
}

public static unsafe partial class Native
{
    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_arithmetic_f32(int op, float* a, ulong na, float* b, ulong nb, float* dst, ulong len);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_scalar_f32(int op, int left, float value, float* src, ulong n, float* dst, ulong len);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_unary_f32(int op, float* src, ulong n, float p, float q, float* dst, ulong len);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_clamp_extended_f32(float* src, ulong n, float lo, float hi, float* dst, ulong len);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_range_f32(float* src, ulong n, float lo, float hi, byte* dst, ulong len);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_threshold_u8(byte* src, ulong n, byte level, byte* dst, ulong len);

    /// <summary>Evaluate the chosen operation in operand order at every sample.</summary>
    public static void ArithmeticInto(Arithmetic op, ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> dst)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (float* x = a, y = b, d = dst)
            Check(cp_v1_arithmetic_f32((int)op, x, (ulong)a.Length, y, (ulong)b.Length, d, (ulong)dst.Length));
    }

    /// <summary>Evaluate the chosen operation in operand order at every sample.</summary>
    public static void ArithmeticInto(Arithmetic op, ReadOnlySpan<float> a, float b, Span<float> dst)
        => ScalarInto(op, 0, b, a, dst);

    /// <summary>Evaluate the chosen operation in operand order at every sample.</summary>
    public static void ArithmeticInto(Arithmetic op, float a, ReadOnlySpan<float> b, Span<float> dst)
        => ScalarInto(op, 1, a, b, dst);

    private static void ScalarInto(Arithmetic op, int left, float value, ReadOnlySpan<float> src, Span<float> dst)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (float* x = src, d = dst)
            Check(cp_v1_scalar_f32((int)op, left, value, x, (ulong)src.Length, d, (ulong)dst.Length));
    }

    /// <summary>Transform each sample into an equal-length destination.</summary>
    public static void UnaryInto(Unary op, ReadOnlySpan<float> src, Span<float> dst)
    {
        if ((uint)op > (uint)Unary.Log) throw new ArgumentOutOfRangeException(nameof(op));
        TransformInto((int)op, src, 0, 0, dst);
    }

    /// <summary>Add shift and multiply by scale at every sample.</summary>
    public static void ShiftScaleInto(ReadOnlySpan<float> src, float shift, float scale, Span<float> dst)
        => TransformInto(4, src, shift, scale, dst);

    /// <summary>Limit values to the ordered interval from lo through hi.</summary>
    public static void ClampInto(ReadOnlySpan<float> src, float lo, float hi, Span<float> dst)
        => TransformInto(5, src, lo, hi, dst);

    /// <summary>Apply lo first, then hi. Accept all bounds and propagate NaN in any operand.</summary>
    public static void ClampExtendedInto(ReadOnlySpan<float> src, float lo, float hi, Span<float> dst)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (float* x = src, d = dst)
            Check(cp_v1_clamp_extended_f32(x, (ulong)src.Length, lo, hi, d, (ulong)dst.Length));
    }

    private static void TransformInto(int op, ReadOnlySpan<float> src, float p, float q, Span<float> dst)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (float* x = src, d = dst)
            Check(cp_v1_unary_f32(op, x, (ulong)src.Length, p, q, d, (ulong)dst.Length));
    }

    /// <summary>Write a byte mask for the inclusive interval from lo to hi.</summary>
    public static void RangeInto(ReadOnlySpan<float> src, float lo, float hi, Span<byte> dst)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (float* x = src)
        fixed (byte* d = dst)
            Check(cp_v1_range_f32(x, (ulong)src.Length, lo, hi, d, (ulong)dst.Length));
    }

    /// <summary>Write byte 1 for samples greater than or equal to level and 0 otherwise.</summary>
    public static void ThresholdInto(ReadOnlySpan<byte> src, byte level, Span<byte> dst)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (byte* x = src, d = dst)
            Check(cp_v1_threshold_u8(x, (ulong)src.Length, level, d, (ulong)dst.Length));
    }

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_compare_f32(int op, float* a, ulong na, float* b, ulong nb, byte* dst, ulong len);

    /// <summary>Compare corresponding samples and write byte 1 for true and 0 for false.</summary>
    public static void CompareInto(Relation op, ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<byte> dst)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (float* x = a, y = b)
        fixed (byte* d = dst)
            Check(cp_v1_compare_f32((int)op, x, (ulong)a.Length, y, (ulong)b.Length, d, (ulong)dst.Length));
    }

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_compare_u8(int op, byte* a, ulong na, byte* b, ulong nb, byte* dst, ulong len);

    /// <summary>Compare corresponding samples and write byte 1 for true and 0 for false.</summary>
    public static void CompareInto(Relation op, ReadOnlySpan<byte> a, ReadOnlySpan<byte> b, Span<byte> dst)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (byte* x = a, y = b)
        fixed (byte* d = dst)
            Check(cp_v1_compare_u8((int)op, x, (ulong)a.Length, y, (ulong)b.Length, d, (ulong)dst.Length));
    }

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_compare_u16(int op, ushort* a, ulong na, ushort* b, ulong nb, byte* dst, ulong len);

    /// <summary>Compare corresponding samples and write byte 1 for true and 0 for false.</summary>
    public static void CompareInto(Relation op, ReadOnlySpan<ushort> a, ReadOnlySpan<ushort> b, Span<byte> dst)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        fixed (ushort* x = a, y = b)
        fixed (byte* d = dst)
            Check(cp_v1_compare_u16((int)op, x, (ulong)a.Length, y, (ulong)b.Length, d, (ulong)dst.Length));
    }
}
