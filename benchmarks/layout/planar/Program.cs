using ChunkProcessing;
using System.Diagnostics;
using System.Runtime.InteropServices;

// The runner stages one matching numerical DLL alongside this process.
string op = args[0];
int n = int.Parse(args[1]);
int count = n*n;
var shape = new Shape2((ulong)n, (ulong)n);
if (!Native.IsAvailable || Native.ApiRevision < 11) throw new Exception("native library");
[DllImport("libSystem.B.dylib")] static extern uint _dyld_image_count();
[DllImport("libSystem.B.dylib")] static extern IntPtr _dyld_get_image_name(uint i);
IEnumerable<string> Libraries() {
    if (OperatingSystem.IsMacOS()) {
        for (uint i = 0; i < _dyld_image_count(); ++i)
            yield return Marshal.PtrToStringUTF8(_dyld_get_image_name(i));
    } else {
        foreach (ProcessModule m in Process.GetCurrentProcess().Modules) yield return m.FileName;
    }
}
string image = Libraries().Single(path => Path.GetFileNameWithoutExtension(path)
    is "chunkprocessing_ffi" or "libchunkprocessing_ffi");
Console.WriteLine($"native {image}");
Console.WriteLine($"managed {typeof(Native).Assembly.Location} {Environment.Version}");
using var log = new StreamWriter("times");
using var alloc = new StreamWriter("allocations");
T[] Read<T>() where T:unmanaged {
    var a = new T[count];
    using var file = File.OpenRead("input");
    file.ReadExactly(MemoryMarshal.AsBytes(a.AsSpan()));
    return a;
}
void Write<T>(T[] a,string name="output") where T:unmanaged {
    using var file = File.Create(name);
    file.Write(MemoryMarshal.AsBytes(a.AsSpan()));
}
long Ns(long ticks) => (long)Math.Round(ticks*(1e9/Stopwatch.Frequency));
void Run(int visits,Action fn) {
    for (int i=0;i<visits;i++) {
        long before = GC.GetAllocatedBytesForCurrentThread();
        long t = Stopwatch.GetTimestamp();
        fn();
        long elapsed = Stopwatch.GetTimestamp()-t;
        long bytes = GC.GetAllocatedBytesForCurrentThread()-before;
        alloc.WriteLine(bytes);
        log.WriteLine(Ns(elapsed));
    }
}
if (op=="fft") {
    var a = Read<float>();
    using var p = FftPlan.RealXY(n,n);
    var spec = new float[2*n*(n/2+1)];
    var dst = new float[count];
    var work = new float[Math.Max(p.ForwardScratchLength,p.InverseScratchLength)];
    for(int i=1;i<=4;i++) {
        long before = GC.GetAllocatedBytesForCurrentThread();
        long t = Stopwatch.GetTimestamp();
        p.ForwardInto(a,spec,work);
        long mid = Stopwatch.GetTimestamp();
        p.InverseInto(spec,dst,work);
        long end = Stopwatch.GetTimestamp();
        long bytes = GC.GetAllocatedBytesForCurrentThread()-before;
        alloc.WriteLine(bytes);
        log.WriteLine($"{Ns(mid-t)} {Ns(end-mid)}");
        Write(dst,"back"+i);
    }
    Write(spec);
} else if (op.StartsWith("labels")) {
    var a=Read<byte>();
    var dst=new uint[count];
    var parents=new uint[(count+1)/2+1];
    Run(7,()=>Native.LabelInto(shape,a,1,parents,dst));
    Write(dst);
} else if (op=="disk") {
    var a=Read<byte>();
    var dst=new byte[count];
    var work=new byte[Native.DiskWorkspaceLength<byte>(shape,NeighborhoodOp.Dilation,1)];
    Run(10,()=>Native.DiskInto<byte>(shape,a,NeighborhoodOp.Dilation,1,work,dst));
    Write(dst);
} else if (op.StartsWith("u16")) {
    var a=Read<ushort>();
    var dst=new byte[count];
    Run(10,()=>Native.ThresholdInto(a,(ushort)128,dst));
    Write(dst);
} else if (op.StartsWith("threshold")) {
    var a=Read<float>();
    var level=MathF.BitIncrement(op.EndsWith("ramp") ? 127f : .125f);
    var dst=new byte[count];
    Run(7,()=>Native.ThresholdInto(a,level,dst));
    Write(dst);
} else {
    var a=Read<float>();
    var dst=new float[count];
    if(op=="conv") {
        var k=Enumerable.Repeat(1f/32,9).ToArray();
        k[4]=6f/32;
        var size=new Shape2(3,3);
        Run(10,()=>Native.ConvolveInto<float,float>(shape,a,size,k,dst));
    } else {
        var work=new float[25];
        Run(7,()=>Native.MedianInto<float>(shape,a,2,dst,work));
    }
    Write(dst);
}
