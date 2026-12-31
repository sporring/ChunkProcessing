# FFT backend and memory layout for ChunkProcessing

**Recommendation for evaluation, 20 December 2026.** Benchmark RealFFT for real X transforms and RustFFT for complex Y and Z transforms. Keep streaming, scheduling and temporary storage in StackProcessing. The most promising memory improvement is to write XY spectra directly into independently owned output planes and reuse them for Z. This needs no new FFT-specific chunk type.

**Implementation update.** See the [reusable plans](../spec/operations/fft-plans.md)
and [M1 measurements](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/fft/README.md) for the first integration.
The archive below describes the earlier experiment.

## What the archive measured

The original benchmark archive (not distributed here) contains the source, locked dependencies, three runs and a summary. It compares RustFFT 6.4.1 and RealFFT 3.5.1 together against single-precision FFTW 3.3.10 on a virtualized AMD EPYC 9V74 running Linux x86-64. All paths use one thread, dense Float32 input and packed complex output. The Rust timings include copying each X row to preserve input and gathering and scattering up to eight Y or Z lines at a time.

Each process ran three warm-up rounds and nine timed rounds, rotating execution order. Times below are medians of the three process medians, in milliseconds per forward transform. Planning was timed separately. Dimensions are X × Y × Z.

| Dimensions | RustFFT + RealFFT (ms) | FFTW Estimate (ms) | FFTW Measure (ms) | Rust workspace (KiB) |
|---|---:|---:|---:|---:|
| 512² | 0.468 | 0.633 | **0.444** | 38 |
| 1000² | 3.094 | 4.202 | **2.952** | 74.2 |
| 1024² | **2.163** | 3.752 | 2.385 | 76 |
| 2048² | **14.876** | 24.641 | 15.462 | 152 |
| 1009² | **7.175** | 29.904 | 26.217 | 82.8 |
| 128³ | **5.065** | 7.116 | 5.210 | 9.5 |
| 512 × 512 × 32 | **25.292** | 32.259 | 30.014 | 38 |
| 256³ | **46.869** | 287.069 | 58.555 | 19 |

The Rust pair had the lowest median for all three 3D cases. FFTW Measure was faster for 512², 1000² and all three 1D cases in the archive. Across all eleven shapes the largest relative L2 discrepancy was 4.367 × 10⁻⁷. At 256³, planning took 0.026 ms for Rust, 0.811 ms for Estimate and 836.038 ms for Measure.

Rust workspace counts the row, column and FFT scratch buffers. It excludes inputs, outputs, plans, validation storage and runtime overhead. FFTW workspace and process peak RSS were unmeasured. The archive uses direct multidimensional FFTW plans. StackProcessing [plans XY and Z separately](https://github.com/sporring/stackProcessing/blob/cfdd1b93b53743f1f16fc892d7f8c05ab64e3688/lowlevel/lowlevel.cpp#L1516-L1574) with FFTW Estimate. The table therefore cannot establish a speedup over the StackProcessing pipeline or predict M1 performance.

## Where a batch-sized allocation could disappear

In StackProcessing at `cfdd1b93`, the [packed forward plan cache](https://github.com/sporring/stackProcessing/blob/cfdd1b93b53743f1f16fc892d7f8c05ab64e3688/src/Chunk/ChunkFunctions.fs#L937-L1058) rents and pins a contiguous spectral batch. It writes each XY transform into that buffer, transforms Z in place, then copies the packed planes into separate output chunks. The [stage](https://github.com/sporring/stackProcessing/blob/cfdd1b93b53743f1f16fc892d7f8c05ab64e3688/src/StackProcessing.Core/StackFFT.fs#L504-L548) retains the input batch through that call.

The proposed forward path has three steps.

1. StackProcessing rents the final packed planes. ChunkProcessing transforms X and Y directly into each destination. [RealFFT uses its input as scratch](https://docs.rs/realfft/latest/realfft/trait.RealToComplex.html), so preserve borrowed real data with one reusable row buffer.
2. Borrow the independently allocated output planes exclusively. Gather a small group of complete Z columns into reusable scratch, transform them with [RustFFT](https://docs.rs/rustfft/6.4.1/rustfft/trait.Fft.html) and scatter the results back into those planes. Tune the group size per target.
3. Return the completed planes to StackProcessing for publication. The host can release each real input after its last XY use if downstream ownership permits.

For width W, height H and batch depth B, packed width K = floor(W/2) + 1. Real samples occupy 4WHB bytes and each packed batch occupies 8KHB bytes. With all inputs retained, a 256³ batch gives the following **calculated logical storage**.

| Live pixel storage | Current forward path | Proposed forward path |
|---|---:|---:|
| Real inputs | 64 MiB | 64 MiB |
| Contiguous packed intermediate | 64.5 MiB | 0 MiB |
| Packed output planes | 64.5 MiB | 64.5 MiB |
| **Total** | **193 MiB** | **128.5 MiB** |

This would save 64.5 MiB, about 33%, plus the final batch copy. Actual peak memory depends on pool capacity, scratch, plan storage, pinning and concurrent work. The inverse needs separate measurement. In-place inverse Z requires exclusive writable ownership. When callers need the original spectrum preserved, budget for that explicitly.

## Proposed division of responsibility

| StackProcessing | ChunkProcessing |
|---|---|
| Select batch depth, partitioning and worker count | Execute synchronous XY and Z transforms |
| Allocate, retain and release chunks | Borrow active buffers for each call |
| Budget memory and supply scratch per worker | Report exact scratch size and alignment for each plan |
| Manage temporary Zarr storage and reorganize tiles | Gather and scatter bounded groups of complete columns |
| Preserve logical dimensions and spectral metadata | Validate packing, original real width and normalization |

Four conceptual calls would cover the initial packed path. Each would use a reusable plan and caller-provided scratch.

```text
ForwardRealXYInto(source, packedDestination)
InverseRealXYInto(packedSource, destination)
ForwardZInPlace(planes)
InverseZInPlace(planes)
```

Keep the [spectral conventions](../spec/operations/spectra.md), including the actual depth of a short final batch. **A whole-depth FFT requires complete Z columns.** Independent window transforms produce different spectra. For data beyond RAM, StackProcessing can reorganize the XY spectra into bounded tiles spanning the required depth. Spatial halos cannot replace that step.

## Next experiment on Apple M1

Compare the existing StackProcessing FFTW stages, the [current ChunkProcessing FFT](../crates/chunkprocessing/src/fft/spectra.rs), and RustFFT plus RealFFT with both contiguous and independently allocated planes. Keep the candidate dependencies isolated in a benchmark until the comparison justifies adoption. Retain FFTW as a reference and review [distribution terms](REVIEW.md#licensing-and-attribution) before any bundling.

Use the same worker budget, batch partitions, input-preservation rules and output ownership. Test odd and even widths, prime sizes, non-cubic batches and short tails. Verify forward spectra, normalized inverses and round trips. Record planning, first call, warm execution, pinning, bytes copied, live and reserved memory, peak RSS and temporary I/O separately. The decision turns on whether independent planes remove the intermediate batch while sustaining throughput in the real pipeline.
