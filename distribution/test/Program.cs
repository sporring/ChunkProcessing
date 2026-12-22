using System;
using ChunkProcessing;

bool missing = args.Length == 1 && args[0] == "--missing";
if (Native.IsAvailable == missing) throw new Exception("Unexpected availability");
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
