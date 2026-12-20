// SPDX-License-Identifier: MPL-2.0
using System;
using System.Diagnostics;
using System.Globalization;
using ChunkProcessing;

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
Console.Error.WriteLine($".NET {Environment.Version}");
bool strictOnly = Array.Exists(args, v => v == "--strict-only");
bool reverse = Array.Exists(args, v => v == "--reverse");
Clamp[] calls = strictOnly ? [Native.ClampInto] : [Native.ClampInto, Native.ClampExtendedInto];
Console.WriteLine("elements,method,calls_per_batch,first_ns,warmup_ns,median_ns,Msamples_s,warm_managed_bytes");
foreach (int length in new[] { 256, 4096, 65536, 513 * 257, 1024 * 1024 })
{
    const float lo = -0.5f, hi = 0.75f;
    var rng = new Random(42);
    var src = new float[length];
    var dst = new float[length];
    for (int i = 0; i < length; ++i) src[i] = 2 * rng.NextSingle() - 1;
    int batch = 4194304 / length;
    double[][] times = [new double[11], new double[11]];
    for (int trial = 0; trial < 11; ++trial)
    {
        int count = trial == 0 ? 1 : batch;
        for (int j = 0; j < calls.Length; ++j)
        {
            int k = (j + trial + (reverse ? 1 : 0)) % calls.Length;
            var run = calls[k];
            Array.Fill(dst, float.NaN);
            long before = GC.GetAllocatedBytesForCurrentThread();
            long start = Stopwatch.GetTimestamp();
            for (int i = 0; i < count; ++i) run(src, lo, hi, dst);
            long elapsed = Stopwatch.GetTimestamp() - start;
            long bytes = GC.GetAllocatedBytesForCurrentThread() - before;
            if (trial > 0 && bytes != 0) throw new Exception($"Allocated {bytes} bytes");
            times[k][trial] = 1e9 * elapsed / Stopwatch.Frequency / count;
            for (int i = 0; i < length; ++i)
            {
                float expected = Math.Clamp(src[i], lo, hi);
                if (BitConverter.SingleToInt32Bits(expected) != BitConverter.SingleToInt32Bits(dst[i]))
                    throw new Exception($"Mismatch at {i}");
            }
        }
    }
    for (int k = 0; k < calls.Length; ++k)
    {
        var t = times[k];
        Array.Sort(t, 2, 9);
        Console.WriteLine($"{length},{calls[k].Method.Name},{batch},{t[0]:F2},{t[1]:F2},{t[6]:F2},{length * 1000 / t[6]:F1},0");
    }
}

delegate void Clamp(ReadOnlySpan<float> src, float lo, float hi, Span<float> dst);
