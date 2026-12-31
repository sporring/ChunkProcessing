using System;
using System.IO;
using System.Runtime.InteropServices;
using Microsoft.Win32.SafeHandles;

namespace ChunkProcessing;

/// <summary>File policy for full Zarr key replacements. No directory barrier.</summary>
public enum ZarrAccess : uint
{
    /// <summary>Reject writes.</summary>
    ReadOnly,
    /// <summary>Close the staged file before renaming it.</summary>
    Close,
    /// <summary>Sync the staged file before closing and renaming it.</summary>
    SyncAll
}

/// <summary>One existing local Zarr v3 array. Use a separate handle per worker.</summary>
public sealed unsafe class ZarrArray : IDisposable
{
    private const string Lib = "chunkprocessing_zarr";
    [StructLayout(LayoutKind.Sequential)]
    private struct Info
    {
        public fixed ulong Shape[5], Chunks[5];
        public fixed byte Fill[16];
        public uint Rank, ItemBytes, Direct;
        public nuint Bytes;
        public nint Dtype;
        public nuint DtypeLen;
        public nint Json;
        public nuint JsonLen;
    }

    private sealed class Handle : SafeHandleZeroOrMinusOneIsInvalid
    {
        public Handle() : base(true) { }
        protected override bool ReleaseHandle() { cp_zarr_v1_close(handle); return true; }
    }

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    private static extern Handle cp_zarr_v1_open([MarshalAs(UnmanagedType.LPUTF8Str)] string path,
        ZarrAccess access, nuint limit, out Info info);
    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    private static extern void cp_zarr_v1_close(nint handle);
    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    private static extern nint cp_zarr_v1_error();
    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_zarr_v1_read(Handle handle, ulong* key, nuint rank, byte* data, nuint bytes);
    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_zarr_v1_write(Handle handle, ulong* key, nuint rank, byte* data, nuint bytes);

    private static IOException Error() => new(Marshal.PtrToStringUTF8(cp_zarr_v1_error()));
    private readonly Handle handle;
    private readonly ulong[] shape, chunks;
    private readonly byte[] fill;

    /// <summary>Logical dimensions, last axis fastest.</summary>
    public ReadOnlySpan<ulong> Shape => shape;
    /// <summary>Full padded storage block dimensions.</summary>
    public ReadOnlySpan<ulong> Chunks => chunks;
    /// <summary>Native bytes for one absent sample.</summary>
    public ReadOnlySpan<byte> Fill => fill;
    /// <summary>Exact active byte length required per transfer.</summary>
    public int ChunkBytes { get; }
    /// <summary>True for native raw blocks.</summary>
    public bool Direct { get; }
    /// <summary>Zarr data type name.</summary>
    public string DataType { get; }
    /// <summary>Original zarr.json including application attributes.</summary>
    public string Metadata { get; }

    /// <summary>Open the array directory itself, for example scan.zarr/0.</summary>
    /// <param name="path">Local filesystem path.</param>
    /// <param name="access">Open for reading or allow replacement of full chunks.</param>
    /// <param name="maxChunkBytes">Upper bound in bytes for a decoded storage chunk.</param>
    public ZarrArray(string path, ZarrAccess access = ZarrAccess.ReadOnly, int maxChunkBytes = 64 << 20)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        if (path.Contains('\0')) throw new ArgumentException("Embedded NUL", nameof(path));
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maxChunkBytes);
        handle = cp_zarr_v1_open(path, access, (nuint)maxChunkBytes, out Info info);
        if (handle.IsInvalid) throw Error();
        try
        {
            shape = new ReadOnlySpan<ulong>(info.Shape, (int)info.Rank).ToArray();
            chunks = new ReadOnlySpan<ulong>(info.Chunks, (int)info.Rank).ToArray();
            fill = new ReadOnlySpan<byte>(info.Fill, (int)info.ItemBytes).ToArray();
            ChunkBytes = checked((int)info.Bytes);
            Direct = info.Direct != 0;
            DataType = Marshal.PtrToStringUTF8(info.Dtype, checked((int)info.DtypeLen))!;
            Metadata = Marshal.PtrToStringUTF8(info.Json, checked((int)info.JsonLen))!;
            GC.KeepAlive(handle);
        }
        catch { handle.Dispose(); throw; }
    }

    /// <summary>Read a full native-order block including edge padding. Discard on failure.</summary>
    /// <param name="indices">Zero-based storage chunk coordinates in dataset axis order.</param>
    /// <param name="destination">Writable native-order bytes for a complete block including edge padding.</param>
    public void ReadChunkInto(ReadOnlySpan<ulong> indices, Span<byte> destination)
    {
        if (MemoryMarshal.AsBytes(indices).Overlaps(destination))
            throw new ArgumentException("Index overlaps destination");
        fixed (ulong* key = indices)
        fixed (byte* data = destination)
            if (cp_zarr_v1_read(handle, key, (nuint)indices.Length, data, (nuint)destination.Length) != 0)
                throw Error();
    }

    /// <summary>Replace a full key from a native-order block including edge padding.</summary>
    /// <param name="indices">Zero-based storage chunk coordinates in dataset axis order.</param>
    /// <param name="source">Native-order bytes for a complete block including edge padding.</param>
    public void WriteChunk(ReadOnlySpan<ulong> indices, ReadOnlySpan<byte> source)
    {
        fixed (ulong* key = indices)
        fixed (byte* data = source)
            if (cp_zarr_v1_write(handle, key, (nuint)indices.Length, data, (nuint)source.Length) != 0)
                throw Error();
    }

    /// <summary>Release the array plan.</summary>
    public void Dispose() => handle.Dispose();
}
