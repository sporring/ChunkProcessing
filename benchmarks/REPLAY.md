# Ordered equalization and seeded noise

These are the original fully checked replay measurements. For the
short-span fix in issue #3, see the [same-run comparison of prepared
replay, checked replay and F#](batched/README.md#prepared-dense-replay).

Two independent runs on Apple M1, macOS arm64, one worker, Rust 1.100.1 release, .NET SDK 10.0.203 with tiered compilation disabled. [Driver](replay.fsx), [first run](results/m1-replay.csv) and [repeat](results/m1-replay-repeat.csv). The host is StackProcessing `b9f7a42b` and the new bindings were built together in the ChunkProcessing working tree based on `4df8344`.

Each case uses random UInt16 input and includes renting the final pooled destination. The driver alternates route order, checks every output element and verifies unchanged input. It measures the first call for each case separately from the next ten. Warm-up includes any first-use costs and pool effects. All times are milliseconds. The tables show the first process and the range of speedups from both processes where the methods are comparable. The unusually high first calls for large dense replay (also 33.58 ms on repeat) and normal noise (9.39 ms on repeat) are included. Their cause was not isolated.

## Equalization, second sweep only

| Model | Samples | Host warm | Rust warm | Host median | Rust median | Host / Rust |
|---|---:|---:|---:|---:|---:|---:|
| Dense | 257 | 1.1921 | 0.8904 | 0.00090 | 0.03695 | 0.024–0.026× |
| Dense | 65,536 | 0.2549 | 0.1837 | 0.1627 | 0.1625 | 1.00–1.01× |
| Dense | 262,144 | 0.6903 | 39.9400 | 0.6583 | 0.5366 | 1.17–1.23× |
| Sparse keys | 262,144 | 42.3931 | 4.2122 | 48.5606 | 4.4317 | 10.18–10.96× |
| Left edges | 262,144 | 15.0687 | 2.6397 | 15.1466 | 2.5378 | 5.97–5.98× |

StackProcessing uses its existing direct F# mapper factories. Both routes prepare the model outside the timer and continue occurrence ranks in order. The dense model has 65,536 bins with 16 occupied. The sparse and binned models have 256 coordinates, four counts each. Most sparse samples require interpolation. All models agreed exactly on these inputs. The [numerical specification](../spec/operations/equalization-noise.md) covers the intentional dense rounding change near half ties.

**Use large contiguous calls for full UInt16 dense models.** The checked span API validates every prefix and rank before updating any sample. StackProcessing's mapper retains private state and avoids this scan. Independent validation checks reduced the 257-sample Rust median from 155 µs in the initial trial to 29–37 µs, still substantially slower than the host on small spans. Keep a faster small-span path until a representative pipeline benefits. Never concatenate separately owned chunks solely to meet this benchmark size. A histogram returned as a sparse map needs the key operation even if accumulated with dense counters.

The Rust model uses 24B+8 bytes for B counts, ranks and prefixes, plus keys or edges. At full UInt16 support that is 1,572,872 bytes. A 262,144-pixel source and destination add 1 MiB active. The comparison retains an additional result for verification. The host sparse route allocated about 12.56 MB per call on the worker thread compared with 176 bytes for the Rust route including the host rental. The other large replay cases measured 176 bytes per call on both routes. Reused pool capacity, live bytes and RSS differ from thread allocations. Peak RSS and end-to-end file pipelines were not measured.

## Noise, 262,144 samples

| Operation | Whole warm | Split warm | Whole median | Split median |
|---|---:|---:|---:|---:|
| Add normal | 55.8750 | 22.3857 | 9.7060 | 9.6218 |
| Salt and pepper | 2.9485 | 2.9119 | 2.8489 | 2.8554 |
| Add Poisson, λ = 2 | 12.6389 | 12.6237 | 12.5147 | 12.6967 |
| Add Poisson, λ = 30 | 15.7183 | 15.8549 | 15.1697 | 15.1832 |
| Add Poisson, λ = 10,000 | 9.3542 | 9.2755 | 9.3052 | 9.3028 |

These archived timings used explicit seed and position arguments. The current driver creates a seeded generator for each route outside timing and reuses it across visits. A single span and 251-element blocks with a short tail produced identical images. There is no comparison with Random.Shared or the host Gaussian approximation at high lambda. The [Rust tests](../crates/chunkprocessing/tests/replay.rs) also check sequential generators, indexed replay in reverse order, splits crossing 2^32, exhaustion and distribution moments on Float64 samples. The [allocation test](../crates/chunkprocessing/tests/window_allocations.rs) and [managed probe](../bindings/dotnet/replay.fsx) check calls with preallocated outputs.

## Caller-owned generators on Apple M1

[First process](results/m1-generator-1.csv) and [second process](results/m1-generator-2.csv)
on 2026-12-27, macOS 26.7.4, AC power, Low Power Mode off, Rust 1.100.1
release, .NET SDK 10.0.203 with tiering disabled and FSI optimization
enabled. Development tree based on d9f8f28. The same locally cached
Chunk.Core assembly supplied the chunk pool to both paths (SHA-256
`be246d5152837213d905ac30bb6ce37564d24631e10aa8d3094f7ffbbc9b6a32`).
Only noise rows are included. Each route reused a separate generator
seeded with 27. The whole and split routes had identical outputs on
every visit for 257, 65,536 and 262,144 UInt16 samples. The input stayed
unchanged. For 262,144 samples, the range of warm process medians was

| Operation | Whole span (ms) | 251-sample blocks (ms) |
|---|---:|---:|
| Normal | 9.238–9.361 | 9.261–9.402 |
| Salt and pepper | 2.818–2.819 | 2.840–2.841 |
| Poisson λ = 2 | 12.513–12.534 | 12.531–12.579 |
| Poisson λ = 30 | 14.910–14.970 | 14.955–14.982 |
| Poisson λ = 10,000 | 9.347–9.363 | 9.379–9.395 |

Both routes measured 176 managed bytes per timed 262,144-sample operation
including the rented destination wrapper. The separate preallocated
binding test measured zero managed allocation in the noise calls.
No speed comparison with the older indexed runs is implied.

## Reproduce

Use the [matched release host](../bindings/README.md#reproduce) and run from the repository root before changing the host's mapper dispatch.

```sh
DOTNET_TieredCompilation=0 dotnet fsi --optimize+ --lib:"$host" --exec benchmarks/replay.fsx > "$out/replay.csv"
```
