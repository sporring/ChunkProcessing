# StackProcessing plane and slab comparisons

Local observations on Apple M1, macOS arm64, one calling worker, Rust 1.100.1 release, .NET SDK 10.0.203, Python 3.12.16 and NumPy 2.5.5. ChunkProcessing working tree based on 34aff6c. StackProcessing reference source at 0bc45a1e and the locally installed release binaries. No file I/O or scheduler timing. Timing is optional and separate from CI. See the [function contracts](../spec/operations/stack-planes.md).

## Geometry and signed distance

The [native export benchmark](planes.py) uses the same inputs and active lengths, disjoint reusable destinations and prebuilt descriptors. Both routes use ctypes, without managed pinning. Execute C++, Rust, Rust, C++ in blocks of six. Record the first call of each block separately and take the median of ten remaining samples. The first call for a case may share initialized code with earlier cases. Verify full output including NaN locations. [Raw timings and memory](results/m1-stack-planes.csv) include all sizes.

| Operation | XY | C++ first ms | Rust first ms | C++ median ms | Rust median ms | Ratio C++ / Rust |
|---|---:|---:|---:|---:|---:|---:|
| Linear resample | 1024² | 3.918 | 3.545 | 3.808 | 3.526 | 1.08× |
| Linear resize pair | 1024² | 6.276 | 5.777 | 6.249 | 5.791 | 1.08× |
| Inverse Euler | 1024² | 7.211 | 5.351 | 7.004 | 5.428 | 1.29× |
| Distance, B=1, r=2 | 64² | 3.492 | 2.009 | 4.180 | 2.217 | 1.89× |
| Distance, B=4, r=4 | 128² | 24.696 | 20.104 | 24.794 | 19.469 | 1.27× |
| Distance, B=8, r=4 | 256² | 137.215 | 110.083 | 135.201 | 108.899 | 1.24× |

Geometry uses UInt16 planes, spacing (0.8,0.9), Z fraction 0.4 for paired resize and angle 0.31 radians for Euler. Kernel scratch is constant. The [reference driver](../reference/stackprocessing/planes.py) passed 2,040 geometry cases across all six native pixel types and 624 distance comparisons including short tails. UInt32 and Float64 geometry have local checks only. The M1 library uses fused binary64 operations. Verify rotation and rounding on each target before dispatch.

Distance uses random binary masks and emits the central B planes of B+2r. C++ allocates two Float32 fields internally on each call. Rust reuses caller storage. For the 256² case both use 8 MiB of principal field storage, plus 6 KiB of numerical line storage in Rust. Fresh processes recorded peak RSS rising from 37.0 to 47.1 MiB for C++ and 36.6 to 46.7 MiB for Rust. These peaks include interpreter, libraries and touched image data. They are consistent with comparable memory consumption. The advantage for StackProcessing is explicit per-worker budgeting and reuse. Multiply by worker count and include input and output rentals before selecting stride.

## Stencils and accumulating histograms

The [F# benchmark](stencils.fsx) loads the actual Chunk.Core assembly. The StackProcessing route includes the F# entry point, C++ axis calls, temporary rentals, reference counting and pinning. The Rust axis and fused routes use preallocated buffers and include managed calls and pinning. All three use the same source chunks. No timing includes Gaussian preprocessing. Verify every component before timing, including clipped Z support and singleton planes. Run routes in forward and reverse order, excluding one warm-up batch per route per direction. Each sample is total batch time divided by the number of calls. Report the median of ten samples. See [tiered JIT results](results/m1-stencils-tiered.csv) and [tiering disabled](results/m1-stencils-fixed.csv) for warm-ups, batch counts and managed allocation measurements.

| Float32, 512², tiered | StackProcessing ms | Rust axes ms | Fused first ms | Fused median ms | Axes / fused |
|---|---:|---:|---:|---:|---:|
| Gradient | 2.527 | 0.441 | 0.192 | 0.176 | 2.50× |
| Hessian | 10.316 | 1.926 | 0.466 | 0.462 | 4.17× |
| Laplacian | 2.738 | 0.797 | 0.164 | 0.160 | 4.99× |
| Sobel magnitude | 10.583 | 2.414 | 1.156 | 1.151 | 2.10× |

Use the axes comparison to judge fusion. The StackProcessing comparison includes differences in wrapper and pooling cost. Hessian replaces 13 calls with one, writing six final planes. The fused operations require no temporary image planes. Both preallocated Rust routes measured zero managed allocation in the timed calls. The 512² stencil timings cover an interior Z plane. Measure workloads dominated by physical edges separately.

For histograms the benchmark calls ChunkFunctions.addDenseChunkInto and Native.AccumulateHistogramInto on the same chunk repeatedly, using separate seeded-by-repetition counters. Each type gets a preparatory 8,192-sample exercise. Verify all counters after both routes finish. The 16-bit tables each occupy 512 KiB. No clearing, per-call partial histogram or measured managed allocation.

| Samples per UInt16 call | F# tiered µs | Rust tiered µs | F# fixed µs | Rust fixed µs |
|---:|---:|---:|---:|---:|
| 64 | 0.059 | 0.053 | 0.189 | 0.077 |
| 256 | 0.206 | 0.187 | 0.550 | 0.206 |
| 1,024 | 0.745 | 0.634 | 2.118 | 0.655 |
| 4,096 | 5.493 | 4.880 | 10.919 | 4.966 |
| 65,536 | 119.092 | 80.411 | 177.116 | 80.300 |

The tiered F# results are sensitive to compilation during the run, especially for the first large inputs. Avoid a blanket switch. For example, on 1,024 Int16 samples the tiered F# loop took 0.810 µs and Rust took 0.987 µs. Rust also checks count overflow. Keep the existing F# route where it performs better, and retest on realistic chunk distributions and target CPUs.

## Reproduce

Build the [matching release assets](../bindings/README.md#reproduce) first. Use an existing StackProcessing release directory. Set LOWLEVEL to the platform's installed native asset. Example on macOS with the same managed output directory and CHUNKPROCESSING_LIB as the binding checks.

```sh
stack="$PWD/../stackProcessing/src/StackProcessing/bin/Release/net10.0"
export LOWLEVEL="$stack/liblowlevel.dylib"
python -B reference/stackprocessing/planes.py
python -B benchmarks/planes.py
for tier in 0 1; do
  DOTNET_TieredCompilation=$tier STACKPROCESSING_BACKEND=stack dotnet fsi --optimize+ \
    --lib:"$managed" --lib:"$stack" --reference:"$managed/ChunkProcessing.dll" \
    --exec benchmarks/stencils.fsx
done
```

The Python driver reports peak RSS on macOS and Linux where resource is available. The managed driver uses the calling thread allocation counter. Neither measures full file-to-file throughput. No platform-specific performance threshold is enabled in CI.
