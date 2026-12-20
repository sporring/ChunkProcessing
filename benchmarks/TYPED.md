# Typed span measurements

Apple M1, macOS arm64, Rust 1.100.1 release, .NET SDK 10.0.203, one worker. Compared [typed spans](../spec/operations/typed-spans.md) in the working tree based on ChunkProcessing `68f9e20` with StackProcessing `37b8a8a7`. Two independent FSI processes used the same deterministic inputs. [First run](results/m1-typed.csv) and [repeat](results/m1-typed-repeat.csv) include a warm-up batch and all ten timed batches for both 257 and 262,144 active samples. The [driver](typed.fsx) alternates route order and checks all results after each batch, outside timing.

## 262,144 samples

Times are milliseconds per call. Warm-up is the first batch average, including any first-use costs. It is not a cold process start. Both timing columns show the first process. The speedup range covers both processes' medians. Last column measures managed bytes allocated per baseline call on the worker thread, rounded down. All typed routes measured zero managed bytes per warmed call.

| Operation | Baseline warm | Typed warm | Baseline median | Typed median | Speedup | Baseline bytes |
|---|---:|---:|---:|---:|---:|---:|
| UInt8 statistics | 0.0656 | 0.0396 | 0.0586 | 0.0391 | 1.50–1.52× | 400 |
| UInt16 statistics | 0.1159 | 0.0368 | 0.1158 | 0.0365 | 3.16–3.17× | 336 |
| UInt8 to Float32 | 0.1520 | 0.0340 | 0.1270 | 0.0267 | 4.59–4.76× | 1,310,720 |
| UInt16 square projection | 0.2028 | 0.0303 | 0.2010 | 0.0301 | 6.68–6.69× | 0 |
| UInt16 histogram, 16 bins | 7.9403 | 0.6835 | 7.8742 | 0.6710 | 11.57–11.74× | 336 |
| UInt16 histogram, 4,096 bins | 21.4803 | 2.6801 | 21.2179 | 2.6852 | 7.90–8.00× | 65,616 |
| UInt16 stretch | 0.1639 | 0.0859 | 0.1019 | 0.0871 | 1.16–1.17× | 358 |

## What was measured

* Statistics and widening call the host's actual SIMD helpers in Chunk.Core. The byte widening helper allocates inside the measured path, so this comparison includes that cost. Scalar typed integer statistics use exact block sums for 8/16-bit samples and center each block before merging. The statistics comparison requires exact counts, extrema and sum, then checks mean, standard deviation and variance within the contract.
* Histograms compare the host's per-chunk left-edge helper plus merge into an existing histogram with one native update of the same counters. For 257 samples with 4,096 edges, a typed call still costs about 5.4 µs compared with 0.68 µs for 16 edges. Validation and search costs depend on the bin count. Group contiguous samples where possible without copying.
* Projection uses an equivalent local Float64 square and Float32 accumulation loop as the baseline. Stretch compares three matched Rust calls (cast, Float32 stretch, cast back) with one typed call, including two pooled Float32 rentals in the baseline. The fused call avoids 2 MiB of live intermediate pixel storage at this size. Managed allocations exclude reused pool capacity. The initial typed version widened the final Float32 value to Float64 before rounding. That scalarized M1 integer stores and took 0.175 ms. Rounding directly from Float32 retained the results and reduced the time to 0.087 ms.
* Timings cover synchronous calls with resident buffers. They exclude I/O, full stage scheduling and peak process RSS. Test those separately when integrating. The [Rust allocation test](../crates/chunkprocessing/tests/window_allocations.rs) and [F# probe](../bindings/dotnet/typed.fsx) check hot loops separately. No speedup is assumed on other processors.

## Reproduce

Use the [matched release host](../bindings/README.md#reproduce) and run from the repository root. Disable tiered compilation for consistent optimized code on small chunks.

```sh
DOTNET_TieredCompilation=0 dotnet fsi --optimize+ --lib:"$host" --exec benchmarks/typed.fsx > "$out/typed.csv"
```
