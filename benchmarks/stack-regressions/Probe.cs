using ChunkProcessing;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Security.Cryptography;

class Probe
{
    const int W = 1024, N = W*W, D = 1024, Z = 512;
    const int Calls = 9;

    // Direct scalar sum indexed by centre phase and the two clipping classes.
    static float[,,] Oracle(int k)
    {
        int r = k/2;
        float weight = k == 0 ? 0 : 1f/(k*k*k);
        var table = new float[2*r+1, 2*r+1, 256];
        for (int y = -r; y <= r; y++)
        for (int x = -r; x <= r; x++)
        for (int v = 0; v < 256; v++)
        {
            float s = 0;
            for (int dz = -r; dz <= r; dz++)
            for (int dy = -r + Math.Max(0,-y); dy <= r - Math.Max(0,y); dy++)
            for (int dx = -r + Math.Max(0,-x); dx <= r - Math.Max(0,x); dx++)
                s = MathF.FusedMultiplyAdd((v+3*dx+5*dy+11*dz)&255, weight, s);
            table[y+r,x+r,v] = k == 0 ? (v >= 128 ? 1 : 0) : s;
        }
        return table;
    }

    static void Run(int bytes, int k, bool slide)
    {
        int r = k/2;
        var planes = new Plane[2*r+(slide ? Calls : 1)];
        for (int i = 0; i < planes.Length; ++i)
        {
            int z = Z-r+i;
            var data = new byte[bytes*N];
            planes[i] = new Plane((ulong)z, data, data.Length);
            for (int j = 0; j < N; ++j)
            {
                byte v = (byte)(3*(j%W)+5*(j/W)+11*z);
                if (bytes == 1) data[j] = v;
                if (bytes == 2) MemoryMarshal.Cast<byte,ushort>(data.AsSpan())[j] = v;
                if (bytes == 4) MemoryMarshal.Cast<byte,float>(data.AsSpan())[j] = v;
            }
        }
        var weights = k == 0 ? Array.Empty<float>() : Enumerable.Repeat(1f/(k*k*k), k*k*k).ToArray();
        var workspace = new byte[Native.PlaneWorkspaceBytes(2*r+1)];
        var oracle = Oracle(k);
        var dst = new byte[N*bytes];
        var results = new (long ticks,long allocated)[Calls];
        ulong size = (ulong)k;
        for (int t = 0; t < Calls; ++t)
        {
            int first = slide ? t : 0;
            ulong z = (ulong)(Z+first);
            var src = planes.AsSpan(first,2*r+1);
            long before = GC.GetAllocatedBytesForCurrentThread();
            long start = Stopwatch.GetTimestamp();
            if (k == 0) Native.ThresholdInto(src[0].Storage,(byte)128,dst);
            else if (bytes == 1) Native.ConvolvePlaneInto(D,W,W,z,src,size,size,size,weights,dst,workspace);
            else if (bytes == 2) Native.ConvolvePlaneInto(D,W,W,z,src,size,size,size,weights,MemoryMarshal.Cast<byte,ushort>(dst.AsSpan()),workspace);
            else Native.ConvolvePlaneInto(D,W,W,z,src,size,size,size,weights,MemoryMarshal.Cast<byte,float>(dst.AsSpan()),workspace);
            long elapsed = Stopwatch.GetTimestamp()-start;
            results[t] = (elapsed,GC.GetAllocatedBytesForCurrentThread()-before);
            for (int j = 0; j < N; ++j)
            {
                int x = j%W, y = j/W;
                int phase = (3*x+5*y+11*(int)z)&255;
                float s = oracle[Math.Min(r,y)+Math.Max(0,y+r+1-W),Math.Min(r,x)+Math.Max(0,x+r+1-W),phase];
                bool ok = bytes switch {
                    1 => dst[j] == MathF.Round(s),
                    2 => MemoryMarshal.Cast<byte,ushort>(dst.AsSpan())[j] == MathF.Round(s),
                    _ => MemoryMarshal.Cast<byte,int>(dst.AsSpan())[j] == BitConverter.SingleToInt32Bits(s)
                };
                if (!ok) throw new Exception($"oracle mismatch at {bytes},{k},{z},{y},{x} expected {s}");
            }
        }
        for (int i=0; i<Calls; i++)
            Console.WriteLine($"{bytes},{k},{(slide ? "slide" : "fixed")},{i},{results[i].ticks},{Stopwatch.Frequency},{results[i].allocated}");
    }

    // Diagnostic only. Three persistent callers share read-only halo planes.
    // Time the envelope of each group of adjacent calls, excluding the barrier.
    static void Three(int k)
    {
        const int P = 3;
        var planes = new Plane[P*Calls+k-1];
        for (int i=0; i<planes.Length; i++)
        {
            int z = Z-k/2+i;
            var data = new byte[N];
            planes[i] = new Plane((ulong)z, data, N);
            for (int j=0; j<N; j++) data[j] = (byte)(3*(j%W)+5*(j/W)+11*z);
        }
        var weights = Enumerable.Repeat(1f/(k*k*k), k*k*k).ToArray();
        var oracle = Oracle(k);
        using var barrier = new Barrier(P);
        var results = new (long start,long stop,long bytes)[Calls,P];
        var threads = Enumerable.Range(0,P).Select(worker => new Thread(() =>
        {
            var dst = new byte[N];
            var scratch = new byte[Native.PlaneWorkspaceBytes(k)];
            ulong size = (ulong)k;
            for (int t=0; t<Calls; t++)
            {
                int first = t*P+worker;
                int z = Z+first;
                var src = planes.AsSpan(first,k);
                barrier.SignalAndWait();
                long before = GC.GetAllocatedBytesForCurrentThread();
                long start = Stopwatch.GetTimestamp();
                Native.ConvolvePlaneInto(D,W,W,(ulong)z,src,size,size,size,weights,dst,scratch);
                long stop = Stopwatch.GetTimestamp();
                results[t,worker] = (start,stop,GC.GetAllocatedBytesForCurrentThread()-before);
                barrier.SignalAndWait();
                int r = k/2;
                for (int j=0; j<N; j++)
                {
                    int x = j%W, y = j/W, phase = (3*x+5*y+11*z)&255;
                    float s = oracle[Math.Min(r,y)+Math.Max(0,y+r+1-W),Math.Min(r,x)+Math.Max(0,x+r+1-W),phase];
                    if (dst[j] != MathF.Round(s)) throw new Exception($"oracle mismatch at {k},{z},{y},{x}");
                }
            }
        })).ToArray();
        foreach (var thread in threads) thread.Start();
        foreach (var thread in threads) thread.Join();
        for (int t=0; t<Calls; t++)
        {
            var group = Enumerable.Range(0,P).Select(i => results[t,i]).ToArray();
            long ticks = group.Max(x => x.stop)-group.Min(x => x.start);
            Console.WriteLine($"1,{k},three,{t},{ticks},{Stopwatch.Frequency},{group.Sum(x => x.bytes)}");
        }
    }

    [DllImport("libSystem")] static extern uint _dyld_image_count();
    [DllImport("libSystem")] static extern IntPtr _dyld_get_image_name(uint i);
    static void Main(string[] args)
    {
        int pair = int.Parse(args[0]);
        string dir = AppContext.BaseDirectory;
        string library = Path.Combine(dir, "libchunkprocessing_ffi.dylib");
        var assembly = typeof(Native).Assembly;
        NativeLibrary.SetDllImportResolver(assembly, (name,_,_) =>
            name == "chunkprocessing_ffi" ? NativeLibrary.Load(library) : IntPtr.Zero);
        if (!Native.IsAvailable) throw new Exception("native library missing");
        var loaded = Enumerable.Range(0,(int)_dyld_image_count()).Select(i =>
            Marshal.PtrToStringUTF8(_dyld_get_image_name((uint)i))).Single(s => s.EndsWith("libchunkprocessing_ffi.dylib"));
        foreach (var path in new[]{assembly.Location, loaded})
            Console.Error.WriteLine($"{path} {Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(path)))}");
        if (args.Length == 2 && args[1] == "three")
        {
            for (int i=0; i<3; i++) Three(3+2*((pair+i)%3));
            return;
        }
        var cases = (from k in new[]{3,5,7,1,0} from bytes in new[]{1,2,4}
                     from slide in new[]{false,true}
                     where (k != 0 || bytes == 1) && (k > 1 || !slide)
                     select (bytes,k,slide)).ToArray();
        for (int i=0; i<cases.Length; i++)
        {
            var c = cases[(i+pair*5)%cases.Length];
            Run(c.bytes,c.k,c.slide);
        }
    }
}
