# Wide correlation and reflected Gaussian

On Apple M1, most of the gain for Float64 3³ correlation came from reusing contiguous input rows. The [wide kernel](../crates/chunkprocessing/src/filters/convolution/mod.rs) now locates each source span once per output block and kernel row. If a contiguous span covers a three-tap row, adjacent outputs use overlapping triples. At chunk seams, spans contribute in increasing X order. This preserves the ZYX tap order for each output without copying a halo.

## Measurements

One worker on macOS arm64, Rust 1.100.1 release, NumPy 2.5.5, 64 × 96 × 128 ZYX. Times in milliseconds include Python validation and dispatch. The first timed call follows an untimed output check. Each median excludes two warm-ups. [All samples](results/m1-wide.csv) include two more wide-row shapes and the uneven 31 × 65 × 97 volume.

| Operation | Baseline median | FMA only median | Final warm-up 1 | Final median | Baseline / final |
|---|---:|---:|---:|---:|---:|
| Float64 3³ correlation | 9.057 | 8.713 | 5.473 | 5.205 | 1.74× |
| Float64 7³ correlation | 101.741 | 97.783 | 83.632 | 83.453 | 1.22× |
| UInt16 3³ correlation | 9.323 | 8.435 | 6.838 | 6.724 | 1.39× |
| UInt16 7³ correlation | 102.507 | 90.891 | 78.820 | 76.981 | 1.33× |
| UInt16 Gaussian σ = 1 | 6.551 | 6.726 | 6.476 | 6.589 | 0.99× |
| UInt16 Gaussian σ = 3 | 18.676 | 17.693 | 16.911 | 16.962 | 1.10× |

All three matching builds came from the working tree based on 0ec7362. Baseline uses separate binary64 correlation products and the historical mixed Gaussian rule. FMA only changes those arithmetic rules. Final adds correlation row reuse and the three-tap loop. The latter two builds share the same Gaussian code. Treat their timing differences as variability. At σ = 1 the previous Gaussian already fused all pairs.

The UInt16 cases here measure the **dense binary64 correlation** API. StackProcessing's Float32-accumulating plane API has separate [measurements](AXIS.md). The reflected Gaussian runs three separable Z → Y → X passes. Z first allows reuse of two caller-owned XY planes (48 KiB at this size) independent of sigma. Both operations still use at most 64 Float64 partial sums per block (512 bytes). Memory figures describe workspace bounds. This run did not measure RSS.

## Repeat

Use the [driver](wide.py) with matching native release libraries. The optional third build isolates the arithmetic change.

```sh
python -B benchmarks/wide.py "$baseline" "$candidate" --fma-only "$fma_only" > "$out/wide.csv"
```

The driver rotates and reverses the order of the builds over 14 calls per case using shared preallocated arrays. It verifies all outputs before and after timing. Correlation uses small integers and exact multiples of 1/32 so a separate NumPy calculation gives exact results under either arithmetic rule. The two seeded Gaussian volumes agree across these builds. See the [rounding fixtures](../spec/operations/gaussian-3d.md#evidence) for inputs where historical results differ. Recheck other processors and release targets before generalizing these timings.
