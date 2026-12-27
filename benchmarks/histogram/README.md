# Borrowed histogram queries and one-off selection

Apple M1, macOS 26.7.4 arm64, 2026-12-27. Rust 1.100.1, LLVM 23.1.5,
default target, one computational worker, AC power and Low Power Mode off.
The core was at bfd0311. Compare with 5a3bbe8 using the same inputs and
compiler settings. Use a checkout with both revisions in its history.

```sh
sh benchmarks/histogram/compare.sh target/histogram-run
```

The script requires a fresh output directory, Git, tar, rustc and Python 3.
It builds both versions with rustc -O and links them into one executable.
Each experiment has four fresh launches with rotated method order.
Visit 0 checks the first batch and visit 1 warms up the method.
Report the median of four process medians over visits 2–8, in µs per
query. Each batch checks outputs and counts Rust heap allocations. All
2,592 batches across both experiments reported zero allocations.
Explicit input arrays and reusable scratch are allocated outside timing.

## Existing histogram

[Raw visits and result bits](../results/histogram/m1-bfd0311/raw.csv).
All methods had identical results for every tested histogram. The previous
API and the new explicit view both use already materialized Float64 keys.
The implicit column includes construction and validation on every query.
The reuse column measures just the query on an already validated Rust view.
The .NET adapter revalidates per call. These Rust measurements exclude interop.

| Input | Query | Previous µs | Explicit µs | Implicit µs | Reuse µs |
|---|---|---:|---:|---:|---:|
| UInt8 | Otsu | 1.177 | 1.195 | 0.838 | 0.726 |
| UInt8 | Moments | 1.611 | 0.728 | 0.511 | 0.408 |
| UInt8 | Lower median | 0.416 | 0.413 | 0.230 | 0.113 |
| Int16 | Otsu | 294.391 | 290.422 | 202.586 | 181.510 |
| Int16 | Moments | 431.961 | 168.620 | 122.268 | 100.685 |
| Int16 | Lower median | 92.909 | 92.792 | 54.096 | 32.492 |
| Int16 with gaps | Otsu | 204.510 | 208.214 | 71.117 | 49.198 |
| Int16 with gaps | Moments | 410.664 | 110.193 | 60.380 | 38.396 |
| Int16 with gaps | Lower median | 84.307 | 84.763 | 34.323 | 12.487 |
| Uniform | Otsu | 299.240 | 299.773 | 267.904 | 206.875 |
| Uniform | Moments | 434.075 | 170.109 | 158.388 | 100.776 |
| Uniform | Lower median | 93.529 | 93.362 | 73.831 | 16.406 |

UInt8 uses 256 bins. Other cases use 65,536. Gaps retain only every
257th count. Uniform uses spacing 0.25 starting at −32,768.
Implicit coordinates remove the separate 2 KiB or 512 KiB key array.
Moment estimation combines three traversals into one while retaining the
order of each sum. Small explicit-key timing differences varied by case.

## Lower median from raw samples

[Raw selection visits](../results/histogram/m1-bfd0311/selection.csv).
For deterministic uniform pseudorandom samples, compare Rust
`select_nth_unstable` on a mutable input, copying into caller scratch then
selecting, and building a dense histogram then querying its lower median.
All methods select zero-based rank (N−1)/2 using integer division.
Each output was checked against a sorted copy. Restore the unsorted
mutable input outside timing. Only the copy-and-select path times the
sample copy. Histogram timing includes clearing counts and validating mass.

| Type | Samples | In place µs | Copy and select µs | Build and query µs |
|---|---:|---:|---:|---:|
| UInt8 | 125 | 0.259 | 0.243 | 0.571 |
| UInt16 | 125 | 0.316 | 0.389 | 78.180 |
| UInt8 | 4,096 | 4.577 | 4.398 | 1.544 |
| UInt16 | 4,096 | 4.387 | 4.378 | 77.414 |
| UInt8 | 65,536 | 66.073 | 67.760 | 24.287 |
| UInt16 | 65,536 | 61.766 | 67.698 | 197.151 |
| UInt8 | 1,048,576 | 1,075.562 | 1,166.646 | 330.084 |
| UInt16 | 1,048,576 | 997.688 | 1,063.375 | 1,107.104 |

In-place selection mutates its input. Preserving it costs one sample
buffer for copy and select. Histogram storage is 2 KiB for UInt8 or
512 KiB for UInt16, independent of sample count. Selection was faster
for both 125-sample cases. For UInt8 at 4,096 and above the histogram
won here. This experiment measures independent queries. A rolling
neighborhood filter reuses counts across adjacent positions. These
numbers do not establish its crossover or justify changing its dispatch.
