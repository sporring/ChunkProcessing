# Additional CPU operations on Apple M1

These are single-worker measurements on macOS 26.7.4 arm64, rustc 1.100.1, LLVM 23.1.5, release defaults and .NET SDK 10.0.203. The working tree extends ChunkProcessing d85121d. Tests used existing release assemblies alongside StackProcessing 597b5a66. The sibling was under active development and the assembly revision was not independently verified. Repeat on each target before dispatch.

Time columns show **first measured / median of the next five**, in ms. For managed paths a second process disabled .NET tiered compilation to reduce shifts during short trials. The “no tiers” column gives **F# median / native median** in ms for that process. Each driver alternates which implementation goes first and checks the entire result outside timing. First measurements can include JIT, loader, pool and page costs. Later cases in the same process reuse earlier setup. There is no file I/O.

## Complete binary chains

[Driver](morphology.fsx) · [samples](results/m1-morphology.csv) · [no tiers](results/m1-morphology-no-tier.csv)

A 47 × 97 × 129 seeded byte mask contains alternating 3D blocks and sparse bit flips. The baseline uses the public StackProcessing asynchronous stages with one worker. The candidate uses a synchronous F# pull loop over the .NET line calls with the same chunk pool. Each run includes destination rentals. Plans are built before timing. A separate interrupted run exercises rental cleanup before the first measurement. All 72 comparisons in each process matched byte for byte.

| Filter | Radius | F# ms | Native ms | No tiers ms | Intermediate planes | Reserved KiB | Native Mvox/s, no tiers |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dilate | 1 | 32.4905 / 5.8009 | 0.6726 / 0.1715 | 0.8697 / 0.1442 | 3 | 48 | 4078 |
| Erode | 1 | 6.8010 / 5.6433 | 0.2614 / 0.2557 | 0.9327 / 0.2217 | 3 | 48 | 2653 |
| Open | 1 | 11.1303 / 11.2151 | 0.4536 / 0.4301 | 1.7681 / 0.3776 | 7 | 112 | 1557 |
| Close | 1 | 11.0320 / 11.1256 | 0.4285 / 0.4320 | 1.7547 / 0.3745 | 7 | 112 | 1570 |
| Dilate | 3 | 15.4302 / 15.1735 | 0.5488 / 0.4550 | 1.9932 / 0.4031 | 12 | 192 | 1459 |
| Erode | 3 | 15.7504 / 17.4920 | 0.7214 / 0.6941 | 2.1250 / 0.6208 | 12 | 192 | 947 |
| Open | 3 | 36.3525 / 14.0040 | 1.7348 / 1.1777 | 4.1094 / 1.0427 | 25 | 400 | 564 |
| Close | 3 | 13.8878 / 13.9941 | 1.1605 / 1.1455 | 4.0114 / 1.0040 | 25 | 400 | 586 |
| Dilate | 5 | 21.0430 / 21.1433 | 0.8252 / 0.8284 | 3.3084 / 0.6670 | 22 | 352 | 882 |
| Erode | 5 | 3.3767 / 3.2188 | 1.2072 / 1.1655 | 3.6651 / 1.0283 | 22 | 352 | 572 |
| Open | 5 | 25.8610 / 30.0147 | 2.0376 / 2.3200 | 7.3703 / 1.7042 | 45 | 720 | 345 |
| Close | 5 | 30.3582 / 28.6588 | 4.1143 / 1.9089 | 7.3763 / 1.6654 | 45 | 720 | 353 |

The comparison includes different scheduling and allocation costs. Do not attribute the entire gap to the line kernel. In particular, short runs with tiered compilation can change relative timings even within one series. Validate candidate passes inside the same StackProcessing pipeline before selecting a default.

The driver retains full input and final output for validation. Each intermediate ring holds at most the next pass's clipped Z support, with no center or halo pixel copies. A live plane here has 12,513 active bytes and 16,384 bytes of rented capacity. The table counts only the simultaneously leased intermediate arrays in the candidate. At radius 5, opening and closing need 45 of them. The CSV also records process-wide managed bytes allocated during the call, including harness costs. Neither metric measures process RSS or idle pool capacity. The allocation tests cover the Rust kernel separately.

## Color and vectors through .NET

[Driver](components.fsx) · [samples](results/m1-components.csv) · [no tiers](results/m1-components-no-tier.csv)

| Operation | Pixels | F# ms | Native ms | No tiers ms |
|---|---:|---:|---:|---:|
| rgb_map | 4096 | 0.0060 / 0.0060 | 2.7306 / 0.0035 | 0.0075 / 0.0035 |
| magnitude | 4096 | 1.5599 / 0.0263 | 0.3597 / 0.0011 | 0.0085 / 0.0010 |
| rgb_map | 1048576 | 1.5824 / 1.5288 | 0.8765 / 0.8789 | 1.8688 / 0.8490 |
| magnitude | 1048576 | 3.4388 / 2.5730 | 0.6078 / 0.2367 | 1.9199 / 0.2182 |

The RGB baseline is an explicit F# lookup loop using three channel tables. Both paths use caller-owned packed RGB8 storage and a guarded output. The magnitude baseline is StackProcessing's Chunk.vectorMagnitudeFloat32. Both paths borrow three separate Float32 chunks and rent one scalar result. All 24 comparisons per process matched exactly. Warm calls allocated zero managed bytes for RGB and 208 versus 176 bytes for magnitude on this thread, including destination rental bookkeeping. Initial calls can allocate pool storage. Tiny calls are sensitive to timer resolution and initialization. These inputs establish layout compatibility for the tested calls only.

## Rust timing baselines

[Driver](extensions.rs) · [samples](results/m1-extensions.csv)

One resident 32 × 64 × 128 volume per case, except for 32 translated registration points. Setup, planning and output verification are outside timing. The data are synthetic, including a ramp, alternating mask planes along X, identity resizing and an unsmoothed tensor. Distance uses radius three and four-plane slabs. The FFT timing includes both transforms of a real 3D volume. Use these cases for regression investigation. They do not establish parity with client libraries.

| Operation | First / warm ms |
|---|---:|
| `rgb_map` | 0.7817 / 0.6581 |
| `magnitude` | 0.3921 / 0.1137 |
| `subtract` | 0.0890 / 0.0544 |
| `minimum` | 0.4410 / 0.3728 |
| `box` | 1.0725 / 1.0312 |
| `derivative_x` | 0.1446 / 0.1223 |
| `sobel` | 11.3219 / 7.8435 |
| `median` | 31.4386 / 30.8225 |
| `histogram` | 0.1027 / 0.0899 |
| `resize` | 1.2286 / 1.2315 |
| `tensor_no_smoothing` | 3.1292 / 2.3881 |
| `labels` | 0.9175 / 0.8383 |
| `distance` | 12.2914 / 11.8404 |
| `packed_fft_roundtrip` | 6.2499 / 6.1632 |
| `registration` | 2.4936 / 2.4905 |

See the [CPU contracts](../spec/operations/cpu-extension.md) for workspace sizes. Global labels need the destination and an equivalence table for the entire domain. Unequal point populations can require quadratic matching storage. A host should cap these operations before allocating. The [allocation tests](../crates/chunkprocessing/tests/window_allocations.rs) count heap allocations only within the listed calls after setup.

## Reproduce

Run the Rust driver independently from the root. Redirect CSV output to a new file to retain previous evidence.

```sh
cargo run --manifest-path benchmarks/Cargo.toml --release --locked --bin cp-extensions
```

For .NET follow the [binding setup](../bindings/README.md#reproduce) through the native copy, keeping the managed directory variable. Use matching [release assemblies](../reference/README.md#public-stages). The following macOS example keeps output in the temporary directory.

```sh
stack="$PWD/../stackProcessing/src/StackProcessing/bin/Release/net10.0"
asyncseq="$HOME/.nuget/packages/fsharp.control.asyncseq/4.15.0/lib/netstandard2.1"
export DYLD_LIBRARY_PATH="$stack"
for probe in morphology components; do
  for tiers in 1 0; do
    DOTNET_TieredCompilation=$tiers dotnet fsi --optimize+ --lib:"$stack" --lib:"$asyncseq" \
      --reference:"$managed/ChunkProcessing.dll" --exec "benchmarks/$probe.fsx" \
      > "$out/$probe-$tiers.csv"
  done
done
```
