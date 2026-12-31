using System;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using Microsoft.Win32.SafeHandles;

namespace ChunkProcessing;

/// <summary>Describe the dimensions and native interleaved sample layout of a TIFF page. Format 1 unsigned, 2 signed, 3 IEEE.</summary>
/// <param name="Width">Number of pixel columns.</param>
/// <param name="Height">Number of pixel rows.</param>
/// <param name="Bits">Bits per channel sample.</param>
/// <param name="Format">One for unsigned, two for signed, three for floating point.</param>
/// <param name="Channels">Interleaved samples per pixel.</param>
[StructLayout(LayoutKind.Sequential)]
public readonly record struct TiffLayout(uint Width, uint Height, uint Bits, uint Format, uint Channels);

/// <summary>Specify the horizontal and vertical pixel densities as rational numbers of pixels per unit. A zero denominator means unavailable.</summary>
/// <param name="Xn">X resolution numerator.</param>
/// <param name="Xd">X resolution denominator. Zero means unavailable.</param>
/// <param name="Yn">Y resolution numerator.</param>
/// <param name="Yd">Y resolution denominator. Zero means unavailable.</param>
/// <param name="Unit">TIFF resolution unit code.</param>
[StructLayout(LayoutKind.Sequential)]
public readonly record struct TiffResolution(uint Xn, uint Xd, uint Yn, uint Yd, uint Unit);

/// <summary>Choose the file format, byte order and compression for a new TIFF file. Variant 0 auto, 1 Classic, 2 Big. Byte order 0 native, 1 little, 2 big.
/// Compression 0 or 1 raw, 5 LZW, 8 Deflate. Rows 0 targets 256 KiB strips.
/// DeflateLevel selects 1 through 9, or 0 for the codec default.</summary>
/// <param name="Variant">Zero for automatic, one for Classic or two for BigTIFF.</param>
/// <param name="ByteOrder">Zero for native, one for little endian or two for big endian.</param>
/// <param name="Compression">Compression tag. Use one for raw, five for LZW or eight for Deflate.</param>
/// <param name="Rows">Rows per strip. Zero selects automatic strip sizing on write.</param>
/// <param name="Resolution">Pixels per physical unit on X and Y.</param>
/// <param name="DeflateLevel">Deflate level from 1 to 9 or zero for the codec default.</param>
[StructLayout(LayoutKind.Sequential)]
public readonly record struct TiffOptions(uint Variant, uint ByteOrder, uint Compression, uint Rows,
    TiffResolution Resolution = default, uint DeflateLevel = 0)
{
    /// <summary>Choose TIFF output settings for a file without resolution tags.</summary>
    /// <param name="variant">Zero selects automatically, one forces Classic TIFF and two forces BigTIFF.</param>
    /// <param name="byteOrder">Zero uses native order, one little endian and two big endian.</param>
    /// <param name="compression">Zero or one for raw, five for LZW or eight for Deflate.</param>
    /// <param name="rows">Rows per strip. Zero targets 256 KiB strips.</param>
    public TiffOptions(uint variant, uint byteOrder, uint compression, uint rows)
        : this(variant, byteOrder, compression, rows, default) { }
}

/// <summary>Describe one physical TIFF page, its effective tag values and its eligibility for decoding. See tiff/include/tiff.h for flags.</summary>
/// <param name="Layout">Decoded page dimensions and sample layout.</param>
/// <param name="Resolution">Pixels per physical unit on X and Y.</param>
/// <param name="Big">Nonzero for BigTIFF.</param>
/// <param name="ByteOrder">Zero for native, one for little endian or two for big endian.</param>
/// <param name="Compression">Compression tag. Use one for raw, five for LZW or eight for Deflate.</param>
/// <param name="Photometric">TIFF photometric interpretation code.</param>
/// <param name="Planar">TIFF planar configuration code.</param>
/// <param name="Orientation">TIFF orientation tag for this physical page.</param>
/// <param name="Predictor">TIFF predictor tag applied before compression.</param>
/// <param name="Rows">Rows per strip. Zero selects automatic strip sizing on write.</param>
/// <param name="TileWidth">Tile width in pixels.</param>
/// <param name="TileHeight">Tile height in pixels.</param>
/// <param name="Flags">Bit flags describing the storage layout.</param>
/// <param name="Status">Eligibility code for decoding this page.</param>
/// <param name="Bytes">Byte length of the result.</param>
/// <param name="DescriptionBytes">Length of the image description in bytes.</param>
/// <param name="EncodedMax">Largest encoded block in bytes.</param>
/// <param name="DecodedMax">Largest decoded block in bytes.</param>
/// <param name="Spacing">Reported spacing between planes.</param>
/// <param name="ScaleX">Reported pixel scale along X.</param>
/// <param name="ScaleY">Reported pixel scale along Y.</param>
/// <param name="ScaleZ">Reported pixel scale along Z.</param>
[StructLayout(LayoutKind.Sequential)]
public readonly record struct TiffPageInfo(
    TiffLayout Layout, TiffResolution Resolution, uint Big, uint ByteOrder, uint Compression,
    uint Photometric, uint Planar, uint Orientation, uint Predictor, uint Rows,
    uint TileWidth, uint TileHeight, uint Flags, uint Status, ulong Bytes,
    ulong DescriptionBytes, ulong EncodedMax, ulong DecodedMax, double Spacing,
    double ScaleX, double ScaleY, double ScaleZ);

/// <summary>Report the page count, file length and BigTIFF flag of a completed TIFF file.</summary>
/// <param name="Pages">Number of physical pages written.</param>
/// <param name="Bytes">Byte length of the result.</param>
/// <param name="Big">Nonzero for BigTIFF.</param>
[StructLayout(LayoutKind.Sequential)]
public readonly record struct TiffFinished(ulong Pages, ulong Bytes, ulong Big);

internal sealed unsafe class TiffHandle : SafeHandleZeroOrMinusOneIsInvalid
{
    private const string Lib = "chunkprocessing_tiff";
    private readonly bool writer;
    internal TiffHandle(bool writer) : base(true) => this.writer = writer;
    internal void Init(IntPtr value) => SetHandle(value);
    internal void RequireOpen()
    {
        if (IsClosed || IsInvalid) throw new ObjectDisposedException("TIFF handle");
    }
    protected override bool ReleaseHandle() =>
        (writer ? cp_tiff_v1_abort(handle) : cp_tiff_v1_close(handle)) == 0;

    // Both calls consume the native writer even if the operation fails.
    internal TiffFinished Complete(bool finish)
    {
        RequireOpen();
        TiffFinished result = default;
        int code = finish ? cp_tiff_v1_finish(handle, out result) : cp_tiff_v1_abort(handle);
        SetHandleAsInvalid();
        Check(code);
        return result;
    }

    internal static void Check(int code)
    {
        if (code == 0) return;
        string? text = Marshal.PtrToStringUTF8(cp_tiff_v1_error());
        throw code switch {
            1 => new ArgumentException(text),
            2 => new NotSupportedException(text),
            3 => new ArgumentOutOfRangeException(null, text),
            _ => new IOException(text, code)
        };
    }

    internal static string PathName(string path)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        if (path.Contains('\0')) throw new ArgumentException("NUL in TIFF path");
        _ = new UTF8Encoding(false, true).GetByteCount(path);
        return path;
    }

    [DllImport(Lib)] private static extern IntPtr cp_tiff_v1_error();
    [DllImport(Lib)] internal static extern int cp_tiff_v1_open(
        [MarshalAs(UnmanagedType.LPUTF8Str)] string path, ulong pageBytes, ulong blockBytes,
        uint tiles, out IntPtr reader, out ulong count);
    [DllImport(Lib)] private static extern int cp_tiff_v1_close(IntPtr reader);
    [DllImport(Lib)] internal static extern int cp_tiff_v1_info(TiffHandle reader, ulong index, out TiffPageInfo info);
    [DllImport(Lib)] internal static extern int cp_tiff_v1_description(TiffHandle reader, ulong index, byte* dst, nuint bytes);
    [DllImport(Lib)] internal static extern int cp_tiff_v1_read(TiffHandle reader, ulong index, TiffLayout layout, byte* dst, nuint bytes);
    [DllImport(Lib)] internal static extern int cp_tiff_v1_create(
        [MarshalAs(UnmanagedType.LPUTF8Str)] string path, TiffOptions options, out IntPtr writer);
    [DllImport(Lib)] internal static extern int cp_tiff_v1_create_direct(
        [MarshalAs(UnmanagedType.LPUTF8Str)] string path, TiffOptions options, out IntPtr writer);
    [DllImport(Lib)] internal static extern int cp_tiff_v1_write(TiffHandle writer, TiffLayout layout, byte* src, nuint bytes,
        byte* text, nuint length);
    [DllImport(Lib)] private static extern int cp_tiff_v1_finish(IntPtr writer, out TiffFinished result);
    [DllImport(Lib)] private static extern int cp_tiff_v1_abort(IntPtr writer);
}

/// <summary>One open file. Reads are synchronous and address physical pages.</summary>
public sealed unsafe class TiffReader : IDisposable
{
    private readonly TiffHandle handle = new(false);

    /// <summary>Open a TIFF file for reading with independent limits on page and block sizes. Tiles need an extra page.</summary>
    /// <param name="path">Local filesystem path.</param>
    /// <param name="pageBytes">Maximum decoded page length in bytes.</param>
    /// <param name="blockBytes">Maximum decoded strip or tile size in bytes.</param>
    /// <param name="allowTiles">Permit supported tiled pages when true.</param>
    public TiffReader(string path, ulong pageBytes = 1UL << 30,
        ulong blockBytes = 64UL << 20, bool allowTiles = false)
    {
        TiffHandle.Check(TiffHandle.cp_tiff_v1_open(TiffHandle.PathName(path), pageBytes,
            blockBytes, allowTiles ? 1u : 0u, out var value, out var count));
        handle.Init(value);
        PageCount = count;
    }

    /// <summary>Number of top-level IFDs.</summary>
    public ulong PageCount { get; }

    /// <summary>Inspect tags and read eligibility without decoding pixels.</summary>
    /// <param name="index">Zero-based physical page index.</param>
    public TiffPageInfo PageInfo(ulong index)
    {
        lock (handle)
        {
            handle.RequireOpen();
            TiffHandle.Check(TiffHandle.cp_tiff_v1_info(handle, index, out var result));
            return result;
        }
    }

    /// <summary>Return the optional image description. Allocates only when requested.</summary>
    /// <param name="index">Zero-based physical page index.</param>
    public string? Description(ulong index)
    {
        lock (handle)
        {
            var info = PageInfo(index);
            if ((info.Flags & 8) == 0) return null;
            var text = new byte[checked((int)info.DescriptionBytes)];
            fixed (byte* p = text)
                TiffHandle.Check(TiffHandle.cp_tiff_v1_description(handle, index, p, (nuint)text.Length));
            return Encoding.UTF8.GetString(text);
        }
    }

    /// <summary>Fill exactly one active page. Discard its contents on error.</summary>
    /// <param name="index">Zero-based physical page index.</param>
    /// <param name="layout">Exact dimensions, channels and sample representation for this page.</param>
    /// <param name="active">Exactly one page of packed, interleaved native-order samples.</param>
    public void ReadPageInto(ulong index, TiffLayout layout, Span<byte> active)
    {
        lock (handle)
        {
            handle.RequireOpen();
            fixed (byte* p = active)
                TiffHandle.Check(TiffHandle.cp_tiff_v1_read(handle, index, layout, p, (nuint)active.Length));
        }
    }

    /// <summary>Release the file. Safe to repeat.</summary>
    public void Dispose() { lock (handle) handle.Dispose(); }
}

/// <summary>Exclusive TIFF writer. Always call Finish after the last page.</summary>
public sealed unsafe class TiffWriter : IDisposable
{
    private readonly TiffHandle handle = new(true);

    /// <summary>Create a staged file in the destination directory.</summary>
    /// <param name="path">Local filesystem path.</param>
    /// <param name="options">Creation options applied to the entire file.</param>
    public TiffWriter(string path, TiffOptions options = default) : this(path, options, false) { }

    /// <summary>Create an immediately visible new file in a private directory.</summary>
    /// <remarks>The caller owns cleanup of partial files on any failure, including
    /// creation, abort and disposal. Existing files are never replaced.</remarks>
    /// <param name="path">Local filesystem path.</param>
    /// <param name="options">Creation options applied to the entire file.</param>
    public static TiffWriter CreateDirect(string path, TiffOptions options = default)
        => new(path, options, true);

    private TiffWriter(string path, TiffOptions options, bool direct)
    {
        path = TiffHandle.PathName(path);
        IntPtr value;
        TiffHandle.Check(direct
            ? TiffHandle.cp_tiff_v1_create_direct(path, options, out value)
            : TiffHandle.cp_tiff_v1_create(path, options, out value));
        handle.Init(value);
    }

    /// <summary>Append a complete native-order page without retaining its span.</summary>
    /// <param name="layout">Exact dimensions, channels and sample representation for this page.</param>
    /// <param name="active">Exactly one page of packed, interleaved native-order samples.</param>
    /// <param name="description">Optional image description stored with this page.</param>
    public void WritePage(TiffLayout layout, ReadOnlySpan<byte> active, string description = "")
    {
        lock (handle)
        {
            handle.RequireOpen();
            byte[]? text = string.IsNullOrEmpty(description) ? null : Encoding.UTF8.GetBytes(description);
            fixed (byte* p = active)
            fixed (byte* t = text)
                TiffHandle.Check(TiffHandle.cp_tiff_v1_write(handle, layout, p, (nuint)active.Length,
                    t, (nuint)(text?.Length ?? 0)));
        }
    }

    /// <summary>Finalize and close, installing staged files. Consumes the handle even on error.</summary>
    public TiffFinished Finish() { lock (handle) return handle.Complete(true); }

    /// <summary>Close without finalizing. Only staged files are removed.</summary>
    public void Abort() { lock (handle) if (!handle.IsClosed) handle.Complete(false); }

    /// <summary>Close and discard any staging file. Direct files remain. Safe to repeat.</summary>
    public void Dispose() { lock (handle) handle.Dispose(); }
}
