// One-worker, one-plane calls over the same bounded rolling input ring.
// LOWLEVEL points to an existing StackProcessing native release build.
using System;
using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using ChunkProcessing;

unsafe class Program
{
    static readonly IntPtr Library = NativeLibrary.Load(Environment.GetEnvironmentVariable("LOWLEVEL")
        ?? throw new ArgumentException("Set LOWLEVEL to the native library path."));

    static void Original(IntPtr fn, ReadOnlySpan<Plane> planes, int w, int h, int r, int z, byte[] output)
    {
        var call = (delegate* unmanaged[Cdecl]<byte**, byte*, int, int, int, int, int, int, void>)fn;
        byte** table = stackalloc byte*[planes.Length];
        Span<GCHandle> handles = stackalloc GCHandle[planes.Length];
        int pinned = 0;
        try
        {
            for (int i = 0; i < planes.Length; ++i)
            {
                handles[i] = GCHandle.Alloc(planes[i].Storage, GCHandleType.Pinned);
                ++pinned;
                table[i] = (byte*)handles[i].AddrOfPinnedObject();
            }
            fixed (byte* dst = output)
                call(table, dst, w, h, planes.Length, r, z - (int)planes[0].Z, 1);
        }
        finally
        {
            while (pinned != 0) handles[--pinned].Free();
        }
    }

    static void Candidate(Shape3 shape, ulong z, ReadOnlySpan<Plane> planes, uint r,
        string type, Span<byte> dst, Span<byte> scratch)
    {
        switch (type)
        {
            case "uint8":
                Native.MedianPlaneInto(shape, z, planes, r, dst, scratch);
                break;
            case "uint16":
                Native.MedianPlaneInto(shape, z, planes, r, MemoryMarshal.Cast<byte, ushort>(dst),
                    MemoryMarshal.Cast<byte, ushort>(scratch));
                break;
            case "int32":
                Native.MedianPlaneInto(shape, z, planes, r, MemoryMarshal.Cast<byte, int>(dst),
                    MemoryMarshal.Cast<byte, int>(scratch));
                break;
            case "float32":
                Native.MedianPlaneInto(shape, z, planes, r, MemoryMarshal.Cast<byte, float>(dst),
                    MemoryMarshal.Cast<byte, float>(scratch));
                break;
            default: throw new ArgumentException(type);
        }
    }

    static void Fill(byte[] plane, string type, bool few, ref uint seed)
    {
        // Match the supplied median-comparison.zip UInt16 fixtures.
        int bytes = Size(type);
        for (int i = 0; i < plane.Length; i += bytes)
        {
            seed = unchecked(seed * 1664525u + 1013904223u);
            Span<byte> value = plane.AsSpan(i, bytes);
            switch (type)
            {
                case "uint8": value[0] = (byte)(seed >> (few ? 29 : 24)); break;
                case "uint16": BitConverter.TryWriteBytes(value, (ushort)(seed >> (few ? 29 : 16))); break;
                case "int32": BitConverter.TryWriteBytes(value, unchecked((int)seed)); break;
                case "float32": BitConverter.TryWriteBytes(value, unchecked((int)seed) / 2147483648f); break;
            }
        }
    }

    static int Size(string type) => type switch { "uint8" => 1, "uint16" => 2, _ => 4 };

    // A real 1×2×1 line has two singleton axes. The historical C++ cube
    // sees only two non-padding values, while Rust uses a 1D neighborhood.
    static bool CheckLine<T>(byte[] src, byte[] original, byte[] candidate, int radius)
        where T : unmanaged, IComparable<T>
    {
        var votes = new T[2 * radius + 1];
        MemoryMarshal.Cast<byte, T>(src.AsSpan()).CopyTo(votes);
        Array.Sort(votes);
        var actual = MemoryMarshal.Cast<byte, T>(candidate.AsSpan());
        return original.AsSpan().IndexOfAnyExcept((byte)0) < 0 &&
            actual[0].CompareTo(votes[radius]) == 0 && actual[1].CompareTo(votes[radius]) == 0;
    }

    static void Run(string type, int d, int h, int w, int r, bool few, bool timed)
    {
        int bytes = checked(w * h * Size(type));
        var shape = new Shape3((ulong)d, (ulong)h, (ulong)w);
        var fn = NativeLibrary.GetExport(Library, $"sp_median_{type}_nth_slab");
        int capacity = Math.Min(d, 2 * r + 1);
        var ring = new byte[capacity][];
        for (int j = 0; j < capacity; ++j) ring[j] = new byte[bytes];
        var table = new Plane[capacity];
        var original = new byte[bytes];
        var candidate = new byte[bytes];
        var request = Native.MedianRequirementsFor(shape, 0, (uint)r);
        var scratch = new byte[checked(request.ScratchLength * Size(type))];
        string levels = few ? "eight" : "random";
        for (int trial = 0; trial < (timed ? 6 : 1); ++trial)
        {
            uint seed = 179;
            int next = 0, pins = 0;
            long[] ticks = new long[2], allocations = new long[2];
            for (int z = 0; z < d; ++z)
            {
                // Both kernels see the very same immutable borrowed planes.
                int first = Math.Max(0, z - r), end = Math.Min(d, z + r + 1);
                while (next < end)
                {
                    Fill(ring[next % capacity], type, few, ref seed);
                    ++next;
                }
                pins += end - first;
                Array.Fill(original, (byte)0xab);
                Array.Fill(candidate, (byte)0xcd);
                for (int i = 0; i < 2; ++i)
                {
                    int route = (i + trial) % 2;
                    long before = GC.GetAllocatedBytesForCurrentThread();
                    long start = Stopwatch.GetTimestamp();
                    var (lo, count, _) = Native.MedianRequirementsFor(shape, (ulong)z, (uint)r);
                    for (int k = 0; k < count; ++k)
                    {
                        int index = (int)lo + k;
                        table[k] = new Plane((ulong)index, ring[index % capacity], bytes);
                    }
                    var src = table.AsSpan(0, count);
                    if (route == 0) Original(fn, src, w, h, r, z, original);
                    else Candidate(shape, (ulong)z, src, (uint)r, type, candidate, scratch);
                    ticks[route] += Stopwatch.GetTimestamp() - start;
                    allocations[route] += GC.GetAllocatedBytesForCurrentThread() - before;
                    if ((int)lo != first || count != end - first) throw new Exception("Invalid support");
                }
                bool equal = type == "float32"
                    ? MemoryMarshal.Cast<byte, float>(original.AsSpan()).SequenceEqual(
                        MemoryMarshal.Cast<byte, float>(candidate.AsSpan()))
                    : original.AsSpan().SequenceEqual(candidate);
                if (d == 1 && h == 2 && w == 1 && r > 0)
                    equal = type switch
                    {
                        "uint8" => CheckLine<byte>(ring[0], original, candidate, r),
                        "uint16" => CheckLine<ushort>(ring[0], original, candidate, r),
                        "int32" => CheckLine<int>(ring[0], original, candidate, r),
                        "float32" => CheckLine<float>(ring[0], original, candidate, r),
                        _ => throw new ArgumentException(type)
                    };
                if (!equal) throw new Exception($"Mismatch {type} {w}x{h}x{d} r={r} z={z}");
            }
            if (!timed) continue;
            for (int i = 0; i < 2; ++i)
            {
                string route = i == 0 ? "StackCpp" : "Rust";
                double ms = ticks[i] * 1000.0 / Stopwatch.Frequency;
                Console.WriteLine($"{type},{levels},{d},{h},{w},{r},{route},{trial},{ms:F6},{allocations[i]},{capacity * bytes},{bytes},{scratch.Length},{pins}");
            }
        }
    }

    static void Main()
    {
        CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
        Console.WriteLine("dtype,levels,d,h,w,radius,route,trial,ms,managed_bytes,ring_bytes,output_bytes,scratch_bytes,input_pins");
        foreach (bool few in new[] {false, true})
            foreach (int r in new[] {1, 2, 3})
                Run("uint16", 16, 64, 96, r, few, true);
        foreach (string type in new[] {"uint8", "uint16", "int32", "float32"})
        {
            if (type != "uint16") Run(type, 16, 64, 96, 1, false, true);
            foreach (int r in new[] {0, 1, 2, 3, 6})
            {
                Run(type, 1, 2, 1, r, false, false);
                Run(type, 7, 9, 13, r, false, false);
            }
        }
        Run("uint16", 67, 64, 96, 1, false, true);
    }
}
