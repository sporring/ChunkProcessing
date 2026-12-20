// One-worker XYZ Gaussian chains. Same ring, windows and pin lifetimes for
// all routes. LOWLEVEL names a separately installed StackProcessing library.
using System;
using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using ChunkProcessing;

unsafe class Program
{
    enum Route { NativeAxis, FixedPlane, StackAxis }
    static readonly IntPtr Library = NativeLibrary.Load(Environment.GetEnvironmentVariable("LOWLEVEL")
        ?? throw new ArgumentException("Set LOWLEVEL to the native library path."));

    static float[] Gaussian(int n)
    {
        var taps = new float[n];
        float sum = 0;
        double sigma = Math.Max(1, (n / 2) / 3.0);
        for (int i = 0; i < n; ++i)
        {
            double x = i - n / 2;
            taps[i] = (float)Math.Exp(-x * x / (2 * sigma * sigma));
            sum += taps[i];
        }
        for (int i = 0; i < n; ++i) taps[i] /= sum;
        return taps;
    }

    static void Original(IntPtr fn, int width, int height, int center,
        ReadOnlySpan<Plane> planes, float[] taps, byte[] output)
    {
        var call = (delegate* unmanaged[Cdecl]<byte**, byte**, float*, int, int, int, int, int, int, void>)fn;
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
            fixed (float* weights = taps)
            fixed (byte* dst = output)
            {
                var outPtr = dst;
                call(table, &outPtr, weights, width, height, planes.Length, taps.Length, center, 1);
            }
        }
        finally
        {
            while (pinned != 0) handles[--pinned].Free();
        }
    }

    static void Run(int d, int h, int w, int n, bool u16)
    {
        string type = u16 ? "uint16" : "float32";
        int bytes = w*h*(u16 ? 2 : 4);
        var taps = Gaussian(n);
        var source = new byte[d][];
        var dest = new byte[d][];
        var expected = new byte[d][];
        var scratch = new byte[bytes];
        var ring = new byte[Math.Min(d,n)][];
        var table = new Plane[ring.Length];
        var random = new Random(42);
        var functions = new IntPtr[3];
        for (int k = 0; k < 3; k++)
            functions[k] = NativeLibrary.GetExport(Library, $"sp_convolve_{type}_{"xyz"[k]}_slices");
        for (int k = 0; k < ring.Length; k++) ring[k] = new byte[bytes];
        for (int z = 0; z < d; z++)
        {
            source[z] = new byte[bytes];
            dest[z] = new byte[bytes];
            expected[z] = new byte[bytes];
            if (u16) random.NextBytes(source[z]);
            else
                foreach (ref float x in MemoryMarshal.Cast<byte,float>(source[z].AsSpan()))
                    x = (float)(random.NextDouble()*2-1);
        }

        void Pass(Route route, Axis axis, int z, int count, byte[] output)
        {
            var planes = new ReadOnlySpan<Plane>(table,0,count);
            if (route == Route.StackAxis)
            {
                Original(functions[(int)axis], w, h, z-(int)planes[0].Z, planes, taps, output);
                return;
            }
            ulong depth = (ulong)d, height = (ulong)h, width = (ulong)w, index = (ulong)z;
            if (route == Route.NativeAxis)
            {
                if (u16) Native.ConvolveAxisPlaneInto(depth,height,width,index,planes,axis,taps,
                    MemoryMarshal.Cast<byte,ushort>(output.AsSpan()));
                else Native.ConvolveAxisPlaneInto(depth,height,width,index,planes,axis,taps,
                    MemoryMarshal.Cast<byte,float>(output.AsSpan()));
                return;
            }
            ulong kz = axis == Axis.Z ? (ulong)n : 1;
            ulong ky = axis == Axis.Y ? (ulong)n : 1;
            ulong kx = axis == Axis.X ? (ulong)n : 1;
            if (u16) Native.ConvolvePlaneInto(depth,height,width,index,planes,kz,ky,kx,taps,
                MemoryMarshal.Cast<byte,ushort>(output.AsSpan()));
            else Native.ConvolvePlaneInto(depth,height,width,index,planes,kz,ky,kx,taps,
                MemoryMarshal.Cast<byte,float>(output.AsSpan()));
        }
        void Chain(Route route)
        {
            int next = 0;
            for (int z = 0; z < d; z++)
            {
                var (first, count) = Native.AxisInputRange((ulong)d,(ulong)z,Axis.Z,n);
                while (next < (int)first+count)
                {
                    table[0] = new Plane((ulong)next,source[next],bytes);
                    Pass(route,Axis.X,next,1,scratch);
                    table[0] = new Plane((ulong)next,scratch,bytes);
                    Pass(route,Axis.Y,next,1,ring[next%ring.Length]);
                    ++next;
                }
                for (int j = 0; j < count; ++j)
                {
                    int i = (int)first+j;
                    table[j] = new Plane((ulong)i,ring[i%ring.Length],bytes);
                }
                Pass(route,Axis.Z,z,count,dest[z]);
            }
        }
        // Untimed oracle. One working X plane and a bounded ring of Y planes.
        Chain(Route.StackAxis);
        for (int z = 0; z < d; ++z) dest[z].CopyTo(expected[z],0);
        Route[] routes = n <= 11 ? [Route.StackAxis,Route.NativeAxis,Route.FixedPlane]
                                  : [Route.StackAxis,Route.NativeAxis];
        for (int trial = 0; trial < 8; ++trial)
        for (int i = 0; i < routes.Length; ++i)
        {
            var route = routes[(i+trial)%routes.Length];
            foreach (var plane in dest) Array.Fill(plane,(byte)255);
            long startBytes = GC.GetAllocatedBytesForCurrentThread();
            long start = Stopwatch.GetTimestamp();
            Chain(route);
            double ms = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
            long allocated = GC.GetAllocatedBytesForCurrentThread()-startBytes;
            int misses = 0;
            for (int z = 0; z < d; ++z)
            {
                if (u16)
                {
                    var x = MemoryMarshal.Cast<byte,ushort>(expected[z].AsSpan());
                    var y = MemoryMarshal.Cast<byte,ushort>(dest[z].AsSpan());
                    for (int k = 0; k < x.Length; ++k)
                        if (x[k] != y[k]) ++misses;
                }
                else
                {
                    var x = MemoryMarshal.Cast<byte,float>(expected[z].AsSpan());
                    var y = MemoryMarshal.Cast<byte,float>(dest[z].AsSpan());
                    for (int k = 0; k < x.Length; ++k)
                        if (!(MathF.Abs(x[k]-y[k]) <= 1e-6f*(1+MathF.Abs(x[k])))) ++misses;
                }
            }
            if (route != Route.FixedPlane && misses != 0) throw new Exception($"Invalid {route} {misses}");
            Console.WriteLine($"{type},{d},{h},{w},{n},{route},{trial},{ms:F6},{allocated},{(ring.Length+1)*bytes},{misses}");
        }
    }

    static void Main()
    {
        CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
        Console.WriteLine("dtype,d,h,w,taps,route,trial,ms,allocated,intermediate_bytes,misses");
        foreach (bool u16 in new[] {true,false})
        foreach (int n in new[] {3,7,13})
        {
            Run(15,97,131,n,u16);
            Run(32,256,512,n,u16);
        }
    }
}
