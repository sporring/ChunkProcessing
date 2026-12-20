# Single-worker XYZ Gaussian chains through .NET

These measurements predate [uniform fused accumulation](../spec/numerics.md) for integer and Float32 planes. See the [updated numerical comparison](../reference/README.md#float32-axis-probe) and [M1 kernel timings](../docs/CPU.md#float32-fma-spot-check-on-apple-m1). Remeasure full chains on the current build before using these ratios.

On one Apple M1, the [dedicated axis call](../spec/operations/axis-pass.md) matched StackProcessing's C++ chain at the specified tolerances and ran **3.14–5.72× faster for UInt16** and **2.41–4.05× faster for Float32** after warm-up. These ratios cover three separable passes with pinning. They exclude scheduling, file I/O and pool rental. They do not predict the speedup of a complete StackProcessing pipeline or a dense 3D kernel.

## Results

Times in milliseconds are **first measured / warm median** per volume. Small is 15 × 97 × 131 and large is 32 × 256 × 512 in ZYX order. Speedup divides warm C++ time by warm Rust axis time. [Raw samples](results/m1-axis.csv) include allocation counts in bytes, active intermediate bytes and the number of incorrect samples.

| Type | Volume | Taps per axis | StackProcessing C++ | Rust axis | Rust fixed plane | Speedup |
|---|---|---:|---:|---:|---:|---:|
| UInt16 | Small | 3 | 1.603 / 1.605 | 2.048 / 0.374 | 0.539 / 0.528 | 4.29× |
| UInt16 | Large | 3 | 35.052 / 35.159 | 6.128 / 6.145 | 8.144 / 8.103 | 5.72× |
| UInt16 | Small | 7 | 2.849 / 2.848 | 0.728 / 0.726 | 1.014 / 1.008 **fails** | 3.92× |
| UInt16 | Large | 7 | 63.425 / 63.476 | 12.303 / 12.300 | 16.072 / 16.130 **fails** | 5.16× |
| UInt16 | Small | 13 | 4.101 / 4.110 | 1.313 / 1.311 | — | 3.14× |
| UInt16 | Large | 13 | 98.793 / 99.510 | 23.233 / 23.404 | — | 4.25× |
| Float32 | Small | 3 | 0.963 / 0.965 | 1.765 / 0.401 | 0.340 / 0.336 | 2.41× |
| Float32 | Large | 3 | 22.705 / 21.003 | 7.837 / 7.172 | 6.120 / 6.258 | 2.93× |
| Float32 | Small | 7 | 2.401 / 2.401 | 0.747 / 0.734 | 0.673 / 0.673 | 3.27× |
| Float32 | Large | 7 | 53.694 / 53.713 | 14.093 / 13.259 | 12.330 / 12.253 | 4.05× |
| Float32 | Small | 13 | 3.515 / 3.525 | 1.278 / 1.254 | — | 2.81× |
| Float32 | Large | 13 | 88.906 / 89.255 | 24.214 / 24.067 | — | 3.71× |

The measured fixed plane had a Z limit of 11. For UInt16 with seven taps it differed from the axis reference at 80 small and 1,956 large voxels per trial. Current fixed and axis kernels now share a [numerical contract](../spec/numerics.md). For the tested Float32 Gaussian cases it passed and was faster than the dedicated call. That observation does not extend to [sixth derivatives](../reference/README.md#float32-axis-probe). Choose by numerical compatibility first.

## Method and memory

The [runner](axis/Program.cs) uses .NET 10 SDK 10.0.203 with tiered compilation disabled, macOS 26.7.4 arm64, rustc 1.100.1 release, and the StackProcessing cfdd1b93 checkout's available release library (SHA-256 `d8feaeb1524a8f2ad698d6f75e65e86d2dbca1f9aed1532e25a92cc83f8f1f18`). It calls the C++ axis exports directly and the Rust routes through the matching wrapper. Each route uses the same range query, preallocated caller outputs, independently pinned input planes, random seed 42, X → Y → Z order, typed intermediates and normalized Float32 Gaussian weights with σ = max(1, radius/3).

A preliminary C++ run supplies the oracle. The first timed run can include JIT costs and the C++ route is already warm. Rotate route order for eight trials, retain trials 0 and 1 for warm-up analysis, and report the median of trials 2–7. Validate every output after each trial with exact UInt16 comparison and Float32 tolerance 10⁻⁶ × (1 + |reference|). The [separate reference check](../reference/README.md#axis-and-pointwise-compatibility) also compares intermediate passes.

One X plane plus min(depth, taps) Y planes holds all intermediate pixels. At seven taps on the large shape this is 2 MiB for UInt16 or 4 MiB for Float32. No halo image is assembled. The benchmark also holds the entire input, destination and reference in memory for reuse and comparison. The table excludes those from intermediate storage. The measured thread allocated zero managed bytes in every warm trial. This counter excludes native memory, pin table capacity and process RSS.

## Reproduce

From the repository root, use the [local release setup](../bindings/README.md#reproduce) for `out` and `CHUNKPROCESSING_LIB`. Set `LOWLEVEL` to the absolute path of a compatible StackProcessing native library. Use a fresh directory for each run.

```sh
export LOWLEVEL="$tests/liblowlevel.dylib"  # macOS release assets
dotnet build benchmarks/axis/AxisBench.csproj -c Release --artifacts-path "$out/axis-net"
bench="$out/axis-net/bin/AxisBench/release"
cp "$CHUNKPROCESSING_LIB" "$bench/"
DOTNET_TieredCompilation=0 dotnet "$bench/AxisBench.dll" > "$out/axis.csv"
```

Record CPU, OS, compiler flags and native build identity on refresh. Rerun compatibility before using another target's results to select a route.
