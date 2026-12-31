using System;
using ChunkProcessing;

bool missing = args.Length >= 1 && args[0] == "--missing";
if (Native.ApiRevision != 11 || Native.IsAvailable == missing ||
    (Native.UnavailableReason != null) != missing)
    throw new Exception(Native.UnavailableReason ?? "Unexpected numerical contract");
if (missing && args.Length == 2 && !Native.UnavailableReason!.Contains(args[1]))
    throw new Exception($"Expected {args[1]}, got {Native.UnavailableReason}");
var shape = new Shape3(3, 5, 7);
var input = new ushort[105];
input[52] = 100;
var output = new ushort[105];
Array.Fill(output, (ushort)123);
try
{
    Native.MaximumInto(shape, input, output);
    if (missing) throw new Exception("Missing library accepted");
}
catch (PlatformNotSupportedException) when (missing) { }
for (int i = 0; i < input.Length; ++i)
{
    int y = i / 7 % 5, x = i % 7;
    int expected = missing ? 123 : y >= 1 && y <= 3 && x >= 2 && x <= 4 ? 100 : 0;
    if (input[i] != (i == 52 ? 100 : 0) || output[i] != expected)
        throw new Exception($"Incorrect sample {i}");
}
Console.WriteLine($"Verified numerical package, native={Native.IsAvailable}");
if (!missing)
{
    using var plan = FftPlan.RealXYZ(shape);
    var data = new float[105];
    data[0] = 1;
    var spectrum = new float[3 * 5 * 4 * 2];
    var scratch = new float[Math.Max(plan.ForwardScratchLength, plan.ConsumeScratchLength)];
    plan.ForwardInto(data, spectrum, scratch);
    for (int i = 0; i < spectrum.Length; i++)
        if (spectrum[i] != 1 - i % 2) throw new Exception("Unexpected spectrum");
    var restored = new float[105];
    plan.InverseConsume(spectrum, restored, scratch);
    for (int i = 0; i < data.Length; i++)
        if (!(Math.Abs(restored[i] - data[i]) <= 1e-5f)) throw new Exception("Incorrect inverse");
}

// Exercise the actual runtime resolver with each add-on and their combination.
if (args.Length == 1 && !missing)
{
    var pixels = new byte[] { 1, 2, 3, 5, 8, 13 };
    var dst = new byte[6];
    string path = System.IO.Path.Combine(System.IO.Path.GetTempPath(), Guid.NewGuid().ToString());
    System.IO.Directory.CreateDirectory(path);
    try
    {
        if (args[0] is "tiff" or "all")
        {
            string file = System.IO.Path.Combine(path, "probe.tif");
            var layout = new TiffLayout(3, 2, 8, 1, 1);
            using (var w = new TiffWriter(file)) { w.WritePage(layout, pixels); w.Finish(); }
            using var r = new TiffReader(file);
            r.ReadPageInto(0, layout, dst);
            if (!dst.AsSpan().SequenceEqual(pixels)) throw new Exception("TIFF pixels");
        }
        if (args[0] is "zarr" or "all")
        {
            Array.Clear(dst);
            System.IO.File.WriteAllText(System.IO.Path.Combine(path, "zarr.json"), """
            {"zarr_format":3,"node_type":"array","shape":[2,3],"data_type":"uint8",
             "chunk_grid":{"name":"regular","configuration":{"chunk_shape":[2,3]}},
             "chunk_key_encoding":{"name":"default"},"fill_value":0,
             "codecs":[{"name":"bytes","configuration":{"endian":"little"}}]}
            """);
            using var a = new ZarrArray(path, ZarrAccess.Close);
            a.WriteChunk([0,0], pixels);
            a.ReadChunkInto([0,0], dst);
            if (!dst.AsSpan().SequenceEqual(pixels)) throw new Exception("Zarr pixels");
        }
        if (args[0] is "hdf5" or "all")
        {
            Array.Clear(dst);
            string file = System.IO.Path.Combine(path, "probe.h5");
            using (var w = Hdf5Writer.Create<byte>(file, "image", [2,3], [2,3]))
            {
                w.Write<byte>([0,0], [2,3], pixels);
                w.Finish();
            }
            using var r = new Hdf5Reader(file, "image");
            r.ReadInto<byte>([0,0], [2,3], dst);
            if (!dst.AsSpan().SequenceEqual(pixels)) throw new Exception("HDF5 pixels");
        }
    }
    finally { System.IO.Directory.Delete(path, true); }
    Console.WriteLine($"Verified installed {args[0]}");
}
