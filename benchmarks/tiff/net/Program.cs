using ChunkProcessing;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text.Json;

const int area = 512 * 512;
var layout = new TiffLayout(512,512,16,1,1);
var maskLayout = layout with { Bits = 8 };
int depth = int.Parse(args[0]), group = int.Parse(args[1]);
uint codec = uint.Parse(args[2]);
var options = new TiffOptions(2,1,codec,64);
var input = new ushort[area * group];
var mask = new byte[area * group];
var folder = Directory.CreateTempSubdirectory();
var source = Path.Combine(folder.FullName, "source.tif");
var target = Path.Combine(folder.FullName, "output.tif");
ushort Value(int z,int x) => (ushort)(z * 17 + x);
void Fill(int page,int z) {
    for (int i=0;i<area;i++) input[page*area+i] = Value(z,i);
}
void Verify(string mode) {
    using var file = new TiffReader(mode=="read" ? source : target);
    if (file.PageCount != (ulong)depth) throw new InvalidDataException();
    for (int z=0;z<depth;z++) {
        if (mode=="threshold") file.ReadPageInto((ulong)z, maskLayout, mask.AsSpan(0,area));
        else file.ReadPageInto((ulong)z,layout,MemoryMarshal.AsBytes(input.AsSpan(0,area)));
        for (int i=0;i<area;i++) {
            int v = Value(mode=="write" ? z%group : z,i);
            if (mode=="threshold" ? mask[i]!=(v>32767 ? 1:0) : input[i]!=v)
                throw new InvalidDataException();
        }
    }
}
try {
    using (var w = new TiffWriter(source,options)) {
        for (int z=0;z<depth;z++) {
            Fill(0,z);
            w.WritePage(layout,MemoryMarshal.AsBytes(input.AsSpan(0,area)));
        }
        w.Finish();
    }
    foreach (string mode in new[]{"read","write","copy","threshold"}) {
        var samples = new List<object>();
        for (int pass=0;pass<5;pass++) {
            if (mode=="write") for(int j=0;j<group;j++) Fill(j,j);
            var timer = Stopwatch.StartNew();
            using var r = mode=="write" ? null : new TiffReader(source);
            using var w = mode=="read" ? null : new TiffWriter(target,options);
            var open = timer.Elapsed.TotalMilliseconds;
            var alloc = GC.GetAllocatedBytesForCurrentThread();
            for(int z=0;z<depth;z+=group) {
                int n = Math.Min(group,depth-z);
                var pixels = input.AsSpan(0,area*n);
                if (r!=null) for(int j=0;j<n;j++)
                    r.ReadPageInto((ulong)(z+j),layout,MemoryMarshal.AsBytes(pixels.Slice(j*area,area)));
                // The .NET comparison is inclusive. Match Python > 32767 exactly.
                if (mode=="threshold") Native.ThresholdInto(pixels,(ushort)32768,mask.AsSpan(0,n*area));
                if (w!=null) for(int j=0;j<n;j++) {
                    if (mode=="threshold") w.WritePage(maskLayout, mask.AsSpan(j*area,area));
                    else w.WritePage(layout, MemoryMarshal.AsBytes(pixels.Slice(j*area,area)));
                }
            }
            long allocated = GC.GetAllocatedBytesForCurrentThread()-alloc;
            var body = timer.Elapsed.TotalMilliseconds;
            r?.Dispose();
            w?.Finish();
            double total = timer.Elapsed.TotalMilliseconds;
            samples.Add(new{open,body=body-open,close=total-body,total,allocated});
            if(pass==0 || pass==4) Verify(mode);
            if(w!=null) File.Delete(target);
            if(pass>=2 && allocated!=0) throw new Exception($"Warmed loop allocated {allocated} bytes");
        }
        Console.WriteLine(JsonSerializer.Serialize(new{mode,depth,group,codec,samples,
            peak=Process.GetCurrentProcess().PeakWorkingSet64}));
    }
} finally {
    folder.Delete(true);
}
