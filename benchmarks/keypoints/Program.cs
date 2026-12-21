using System;
using System.Diagnostics;
using System.IO;
using System.Linq;
using ChunkProcessing;

Verify.Check();
ScaleChecks.Verify();
if (args is ["--verify"]) return;
ScaleChecks.Measure();
const int h = 64, w = 64;
var plan = Native.PlanTensorKeypoints(3, 1.5);
foreach (int depth in new[] { 16, 32 })
    foreach (bool zeros in new[] { true, false })
        foreach (var edge in Enum.GetValues<PlaneBoundary>())
        {
            if (edge == PlaneBoundary.Zero && (zeros || depth != 16)) continue;
            var source = Enumerable.Range(0, depth).Select(z => Enumerable.Range(0, h * w)
                .Select(i => zeros ? 0f : (float)((z * 71 + i * 29 + z * i * 5 + (i / 64) * 53) % 251)).ToArray()).ToArray();
            var pipeline = new Streaming(h, w, plan, edge);
            float k = zeros ? 0.04f : 0.005f;
            foreach (var kind in Enum.GetValues<TensorResponse>())
            {
                Capture baseline = null;
                foreach (bool fused in new[] { false, true })
                {
                    int Run() => pipeline.Run(source, 0, depth, kind, k, 0.1, fused);
                    long start = Stopwatch.GetTimestamp();
                    int n = Run();
                    double warmup = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
                    var capture = new Capture(depth);
                    pipeline.Run(source, 0, depth, kind, k, 0.1, fused, capture);
                    baseline?.Compare(capture);
                    baseline = capture;
                    var samples = new double[11];
                    long before = GC.GetAllocatedBytesForCurrentThread();
                    for (int j = 0; j < samples.Length; ++j)
                    {
                        start = Stopwatch.GetTimestamp();
                        if (Run() != n) throw new Exception("Point count drift");
                        samples[j] = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
                    }
                    long allocated = GC.GetAllocatedBytesForCurrentThread() - before;
                    Array.Sort(samples);
                    Console.WriteLine($"{depth} {(zeros ? "zero" : "pattern")} {edge} {kind} " +
                        $"{(fused ? "fused" : "separate")} warm={warmup:F3} median={samples[5]:F3} ms " +
                        $"allocated={allocated} count={n}");
                    if (allocated != 0) throw new Exception("Managed allocation in hot loop");
                    if (args is ["--write", var path] && edge == PlaneBoundary.Zero && fused && kind == TensorResponse.Harris)
                    {
                        using var writer = new BinaryWriter(File.Create(path));
                        foreach (var field in capture.Fields)
                            foreach (var channel in field)
                                foreach (float v in channel) writer.Write(v);
                        foreach ((int z, int i) in capture.Points) { writer.Write(z); writer.Write(i); }
                    }
                }
            }
        }
