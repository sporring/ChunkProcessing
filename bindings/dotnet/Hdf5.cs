using System;
using System.IO;
using System.Runtime.InteropServices;
using Microsoft.Win32.SafeHandles;

namespace ChunkProcessing;

/// <summary>Choose compression, byte shuffling and synchronization for a new HDF5 dataset. Deflate 0 disables compression, 1–9 select a level. Shuffle
/// reorders bytes before compression. Sync requests a file barrier on finish.</summary>
/// <param name="Deflate">Compression level from 1 to 9, or zero to disable.</param>
/// <param name="Shuffle">Reorder sample bytes before compression.</param>
/// <param name="Sync">Request a file synchronization barrier at finish.</param>
public readonly record struct Hdf5Options(int Deflate = 0, bool Shuffle = false, bool Sync = false);

internal sealed unsafe class Hdf5Handle : SafeHandleZeroOrMinusOneIsInvalid
{
    private const string Lib = "chunkprocessing_hdf5";
    private static readonly Type[] Types = [typeof(byte), typeof(sbyte), typeof(ushort), typeof(short),
        typeof(uint), typeof(int), typeof(ulong), typeof(long), typeof(float), typeof(double)];

    [StructLayout(LayoutKind.Sequential)]
    internal struct Dims
    {
        public fixed ulong First[5], Second[5];
        public uint Rank, Code;
        public readonly Type DataType => Types[Code - 1];

        public static Dims Of<T>(ReadOnlySpan<ulong> first, ReadOnlySpan<ulong> second, bool creating = false)
            where T : unmanaged
        {
            if (first.Length is < 1 or > 5 || (second.Length != first.Length && !(creating && second.IsEmpty)))
                throw new ArgumentException("Expected 1–5 dimensions of matching rank");
            if (creating && second.Contains(0UL)) throw new ArgumentException("Zero chunk size");
            int i = Array.IndexOf(Types, typeof(T));
            if (i < 0) throw new NotSupportedException("Unsupported HDF5 scalar");
            Dims d = default;
            d.Rank = (uint)first.Length;
            d.Code = (uint)i + 1;
            first.CopyTo(new Span<ulong>(d.First, 5));
            second.CopyTo(new Span<ulong>(d.Second, 5));
            return d;
        }
    }

    public Hdf5Handle() : base(true) { }
    protected override bool ReleaseHandle() { cp_hdf5_v1_close(handle); return true; }

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Hdf5Handle cp_hdf5_v1_open(
        [MarshalAs(UnmanagedType.LPUTF8Str)] string path, [MarshalAs(UnmanagedType.LPUTF8Str)] string dataset,
        nuint limit, out Dims info);
    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Hdf5Handle cp_hdf5_v1_create(
        [MarshalAs(UnmanagedType.LPUTF8Str)] string path, [MarshalAs(UnmanagedType.LPUTF8Str)] string dataset,
        nuint limit, in Dims info, int deflate, uint shuffle, uint sync);
    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern int cp_hdf5_v1_read(Hdf5Handle handle, in Dims dims, void* dst, nuint bytes);
    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern int cp_hdf5_v1_write(Hdf5Handle handle, in Dims dims, void* src, nuint bytes);
    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern int cp_hdf5_v1_finish(Hdf5Handle handle);
    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    private static extern void cp_hdf5_v1_close(nint handle);
    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    private static extern nint cp_hdf5_v1_error();

    internal static void Check(int status)
    {
        if (status != 0) throw new IOException(Marshal.PtrToStringUTF8(cp_hdf5_v1_error()));
    }

    internal static nuint Validate(string path, string dataset, int limit)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        ArgumentException.ThrowIfNullOrEmpty(dataset);
        if (path.Contains('\0') || dataset.Contains('\0')) throw new ArgumentException("Embedded NUL");
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(limit);
        return (nuint)limit;
    }
}

/// <summary>One read-only numeric dataset in an existing local HDF5 file.</summary>
public sealed unsafe class Hdf5Reader : IDisposable
{
    private readonly Hdf5Handle handle;
    private readonly ulong[] shape, chunks;
    /// <summary>Logical dimensions, last axis fastest.</summary>
    public ReadOnlySpan<ulong> Shape => shape;
    /// <summary>Storage block dimensions, empty for contiguous.</summary>
    public ReadOnlySpan<ulong> Chunks => chunks;
    /// <summary>Exact managed scalar accepted by ReadInto.</summary>
    public Type DataType { get; }

    /// <summary>Open a local dataset such as /entry/data.</summary>
    /// <param name="path">Local filesystem path.</param>
    /// <param name="dataset">Dataset name within the HDF5 file, such as /entry/data.</param>
    /// <param name="maxChunkBytes">Upper bound in bytes for a decoded storage chunk.</param>
    public Hdf5Reader(string path, string dataset, int maxChunkBytes = 64 << 20)
    {
        handle = Hdf5Handle.cp_hdf5_v1_open(path, dataset,
            Hdf5Handle.Validate(path, dataset, maxChunkBytes), out var d);
        if (handle.IsInvalid) Hdf5Handle.Check(-1);
        shape = new ReadOnlySpan<ulong>(d.First, (int)d.Rank).ToArray();
        chunks = d.Second[0] == 0 ? [] : new ReadOnlySpan<ulong>(d.Second, (int)d.Rank).ToArray();
        DataType = d.DataType;
    }

    /// <summary>Read a packed logical region. Discard the destination after I/O errors.</summary>
    /// <param name="origin">Zero-based start on each dataset axis, in storage order.</param>
    /// <param name="count">Positive length along each dataset axis. The product gives the sample count.</param>
    /// <param name="dst">Writable result, disjoint from the inputs and workspace.</param>
    public void ReadInto<T>(ReadOnlySpan<ulong> origin, ReadOnlySpan<ulong> count, Span<T> dst) where T : unmanaged
    {
        var dims = Hdf5Handle.Dims.Of<T>(origin, count);
        fixed (T* p = dst)
            Hdf5Handle.Check(Hdf5Handle.cp_hdf5_v1_read(handle, dims, p, checked((nuint)dst.Length * (nuint)sizeof(T))));
    }

    /// <summary>Release the dataset and file.</summary>
    public void Dispose() => handle.Dispose();
}

/// <summary>Create one staged HDF5 file. Finish explicitly before disposal to keep it.</summary>
public sealed unsafe class Hdf5Writer : IDisposable
{
    private readonly Hdf5Handle handle;
    private Hdf5Writer(Hdf5Handle handle) => this.handle = handle;

    /// <summary>Create a typed dataset with optional chunks. The target must be new.</summary>
    /// <param name="path">Local filesystem path.</param>
    /// <param name="dataset">Dataset name within the HDF5 file, such as /entry/data.</param>
    /// <param name="shape">Dataset lengths in storage order, fastest dimension last.</param>
    /// <param name="chunks">Storage chunk extents in dataset order. Omit for contiguous storage.</param>
    /// <param name="options">Creation options applied to the entire file.</param>
    /// <param name="maxChunkBytes">Upper bound in bytes for a decoded storage chunk.</param>
    public static Hdf5Writer Create<T>(string path, string dataset, ReadOnlySpan<ulong> shape,
        ReadOnlySpan<ulong> chunks = default, Hdf5Options options = default, int maxChunkBytes = 64 << 20)
        where T : unmanaged
    {
        var info = Hdf5Handle.Dims.Of<T>(shape, chunks, true);
        var h = Hdf5Handle.cp_hdf5_v1_create(path, dataset,
            Hdf5Handle.Validate(path, dataset, maxChunkBytes), info, options.Deflate,
            options.Shuffle ? 1u : 0u, options.Sync ? 1u : 0u);
        if (h.IsInvalid) Hdf5Handle.Check(-1);
        return new Hdf5Writer(h);
    }

    /// <summary>Write a packed region, preserving previously written neighbors.</summary>
    /// <param name="origin">Zero-based start on each dataset axis, in storage order.</param>
    /// <param name="count">Positive length along each dataset axis. The product gives the sample count.</param>
    /// <param name="src">Active input samples in logical order, excluding pool capacity.</param>
    public void Write<T>(ReadOnlySpan<ulong> origin, ReadOnlySpan<ulong> count, ReadOnlySpan<T> src) where T : unmanaged
    {
        var dims = Hdf5Handle.Dims.Of<T>(origin, count);
        fixed (T* p = src)
            Hdf5Handle.Check(Hdf5Handle.cp_hdf5_v1_write(handle, dims, p, checked((nuint)src.Length * (nuint)sizeof(T))));
    }

    /// <summary>Finalize and publish without replacing an existing file.</summary>
    public void Finish() => Hdf5Handle.Check(Hdf5Handle.cp_hdf5_v1_finish(handle));
    /// <summary>Abort unfinished output and release the handle.</summary>
    public void Dispose() => handle.Dispose();
}
