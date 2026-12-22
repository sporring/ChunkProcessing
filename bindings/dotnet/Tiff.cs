using System;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using Microsoft.Win32.SafeHandles;

namespace ChunkProcessing;

/// <summary>Native interleaved samples. Format 1 unsigned, 2 signed, 3 IEEE.</summary>
[StructLayout(LayoutKind.Sequential)]
public readonly record struct TiffLayout(uint Width, uint Height, uint Bits, uint Format, uint Channels);

/// <summary>Pixels per unit as X and Y rationals. A zero denominator means unavailable.</summary>
[StructLayout(LayoutKind.Sequential)]
public readonly record struct TiffResolution(uint Xn, uint Xd, uint Yn, uint Yd, uint Unit);

/// <summary>Variant 0 auto, 1 Classic, 2 Big. Byte order 0 native, 1 little, 2 big.
/// Compression 0 or 1 raw, 5 LZW, 8 Deflate. Rows 0 targets 256 KiB strips.
/// DeflateLevel selects 1 through 9, or 0 for the codec default.</summary>
[StructLayout(LayoutKind.Sequential)]
public readonly record struct TiffOptions(uint Variant, uint ByteOrder, uint Compression, uint Rows,
    TiffResolution Resolution = default, uint DeflateLevel = 0)
{
    /// <summary>File options without resolution tags.</summary>
    public TiffOptions(uint variant, uint byteOrder, uint compression, uint rows)
        : this(variant, byteOrder, compression, rows, default) { }
}

/// <summary>Physical IFD, effective tag values and eligibility status. See tiff/include/tiff.h for flags.</summary>
[StructLayout(LayoutKind.Sequential)]
public readonly record struct TiffPageInfo(
    TiffLayout Layout, TiffResolution Resolution, uint Big, uint ByteOrder, uint Compression,
    uint Photometric, uint Planar, uint Orientation, uint Predictor, uint Rows,
    uint TileWidth, uint TileHeight, uint Flags, uint Status, ulong Bytes,
    ulong DescriptionBytes, ulong EncodedMax, ulong DecodedMax, double Spacing,
    double ScaleX, double ScaleY, double ScaleZ);

/// <summary>Physical pages, finalized byte count and BigTIFF flag.</summary>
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

    /// <summary>Open with independent page and per-block limits. Tiles need an extra page.</summary>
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
    public TiffWriter(string path, TiffOptions options = default) : this(path, options, false) { }

    /// <summary>Create an immediately visible new file in a private directory.</summary>
    /// <remarks>The caller owns cleanup of partial files on any failure, including
    /// creation, abort and disposal. Existing files are never replaced.</remarks>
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
