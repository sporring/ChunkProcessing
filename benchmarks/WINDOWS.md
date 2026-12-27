# Borrowed windows on Apple M1

Local macOS arm64 release measurements, 19 December 2026. Rust 1.100.1, no native CPU flags. [Reproduction commands](README.md#borrowed-windows) use only ChunkProcessing and the benchmark host. External clients were not retimed.

## Cost of the window interface

One worker, 64 × 96 × 128 resident Float32 samples, independently allocated XY planes. Both routes process a single output plane at a time with the same asymmetric 3D weights and clipped input list. The window route includes constructing and validating the views, slab table and destination. The initial general row lookup took 33–61% longer than the plane control. The current implementation resolves full contiguous planes outside the row loops and shares the plane computation for kernel depths up to 11. Wider supports, subregions and split rows still have a general implementation.

Each [sweep](results/m1-windows.csv) used fresh processes per case. Five sweeps alternated backend order starting with the plane control. The table shows medians across the five processes, in milliseconds. Warm-up is the sum of two calls after the first. Steady timings use each process's median of seven further calls.

| Kernel | Plane first | Window first | Plane warm-up | Window warm-up | Plane steady | Window steady | Window time change |
|---|---:|---:|---:|---:|---:|---:|---:|
| 3³ | 3.349 | 3.302 | 6.019 | 6.163 | 2.953 | 2.975 | +0.7% |
| 5³ | 13.693 | 13.774 | 25.902 | 27.437 | 13.194 | 13.523 | +2.5% |
| 7³ | 34.788 | 34.845 | 69.460 | 69.522 | 34.246 | 34.572 | +1.0% |
| 11³ | 128.643 | 130.201 | 255.914 | 255.635 | 127.175 | 126.956 | −0.2% |

All 40 outputs matched the [stored Rust hashes](results/m1-sweep.csv) for the corresponding input and weights. Maximum absolute error against the independent Float64 oracle was below 1.41 × 10⁻⁷. Peak process RSS reached 7.62 MiB. The 5³ control ranged from 12.837 to 31.867 ms across process medians. These data support keeping the common interface for plane workloads. Small differences are within observed run variability. This experiment leaves the cost of grids, partial destinations, I/O and additional bindings open.

## Maximum with host workers

The [maximum host](maximum.rs) partitions a resident UInt16 volume into disjoint Z ranges, each borrowing its clipped halo from the same separate XY allocations. The single-worker case is a direct call. Multiple workers include fresh scoped threads and joining. The library itself starts no threads. A direct 3³ oracle checks the entire final output for every worker count. Input creation, output allocation and the oracle are outside timing.

One [run](results/m1-maximum.csv) per shape and worker count in ascending order. Milliseconds use the same first, warm-up and seven-call median convention.

| Workers | 24×32×64 first | Warm-up | Median | 96×256×320 first | Warm-up | Median |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.674 | 1.322 | 0.659 | 27.519 | 53.392 | 26.148 |
| 2 | 0.473 | 0.879 | 0.326 | 13.002 | 24.284 | 12.078 |
| 3 | 0.279 | 0.536 | 0.252 | 8.469 | 16.377 | 8.140 |
| 4 | 0.246 | 0.391 | 0.178 | 6.234 | 11.296 | 5.865 |
| 6 | 0.174 | 0.378 | 0.178 | 5.442 | 10.250 | 4.845 |
| 8 | 0.189 | 0.376 | 0.215 | 3.484 | 8.433 | 5.082 |

Input plus output occupies 192 KiB or 30 MiB respectively. The benchmark also holds an oracle output. The [allocation test](../crates/chunkprocessing/tests/window_allocations.rs) counts Rust heap calls during window construction and application separately. Gaussian coefficient planning, host allocations, thread stacks, live pooled capacity and peak process memory are separate costs. Worker scaling here gives no fixed worker-count recommendation for StackProcessing.

## Traversal across operations

See [the matched crop, Gaussian, resize and affine experiments](layout/README.md#traversal-across-operations)
for measurements with independent allocations and with cuts along X.
The [control results](layout/retention.csv) measure the effect of those
changes on threshold and maximum.

## Threshold and maximum owner lookup

On Apple M1, replacing row-by-row slab searches reduced the time for
a list of 32 independently allocated 128² planes by **6.28× for UInt16
threshold and 2.78× for UInt16 maximum**. The baseline is the Rust core
at `d5d67cd`. The candidate uses the same public APIs and scratch contract.

Threshold finds the first overlapping slab once, visits the intersecting
owners in order and compares contiguous runs directly. A run can span
many rows. If either side has gaps the kernel restricts each row to the
intersection. The new path eliminates both row searches and many short
comparisons. The dense Python and .NET threshold bindings already call
the flat slice implementation. These gains apply to `threshold_windowed_into`.

For full-width extrema on leading-axis slabs in rank 3 or 4, a cursor
tracks the center owner. At most three borrowed references resolve its
radius-one support. The row loop keeps the original reduction order and
vectorization opportunities. Minimum shares the implementation. No
client changes, halo image, heap workspace or global cache. General
extrema for fragmented X, partial rows and grids still resolve row spans.

### Results

Microseconds per complete 32 × W × W sweep, one worker. For each
build take the median of four process medians, each from eleven sweeps
after one excluded trial. Alternate launch order by pair. Each route
occupies each position once per process. See the [process data](layout/owners.csv).

| W | Layout | Threshold before | After | Speedup | Maximum before | After | Speedup |
|---:|---|---:|---:|---:|---:|---:|---:|
| 128 | Dense | 30.17 | 15.21 | 1.98× | 327.10 | 291.65 | 1.12× |
| 128 | Singleton | 30.08 | 15.52 | 1.94× | 326.52 | 289.54 | 1.13× |
| 128 | 32 views of one buffer | 110.58 | 16.15 | 6.85× | 853.75 | 306.08 | 2.79× |
| 128 | 32 allocations | 110.54 | 17.60 | 6.28× | 858.15 | 308.27 | 2.78× |
| 128 | Clipped per plane | 31.27 | 17.98 | 1.74× | 543.62 | 308.35 | 1.76× |
| 128 | Packed per plane | 48.19 | 30.29 | 1.59× | 394.27 | 359.83 | 1.10× |
| 128 | Split X | 83.60 | 34.10 | 2.45× | 1006.54 | 1036.06 | 0.97× |
| 512 | Dense | 404.42 | 397.98 | 1.02× | 2998.50 | 2768.44 | 1.08× |
| 512 | Singleton | 392.65 | 388.60 | 1.01× | 2993.08 | 2766.65 | 1.08× |
| 512 | 32 views of one buffer | 853.00 | 386.50 | 2.21× | 5226.71 | 2860.06 | 1.83× |
| 512 | 32 allocations | 851.04 | 389.67 | 2.18× | 5214.08 | 2864.38 | 1.82× |
| 512 | Clipped per plane | 398.54 | 385.48 | 1.03× | 3988.50 | 2848.94 | 1.40× |
| 512 | Packed per plane | 586.96 | 555.33 | 1.06× | 4055.71 | 3821.44 | 1.06× |
| 512 | Split X | 777.62 | 502.67 | 1.55× | 7776.50 | 7584.46 | 1.03× |

The fixed-address control presents one volume as 1, 2, 4, 8, 16 or
32 equal Z slabs. At width 128, changing from one descriptor to 32
increased maximum time by 161% before and 6% after the change.
Separate allocations use the same values. Clipped borrows a local list
per output plane. Packed first copies the same inputs into a reusable
slab and includes that copy in timing. For maximum with W = 128, packed
previously beat clipped. Clipped is now about 14% faster and avoids the
96 KiB staging buffer. For W = 512 the staging buffer is 1.5 MiB.
Split X divides each row across two views. The general maximum case
was 2.9% slower at W = 128 and 2.5% faster at W = 512. Treat small
differences as host-specific. The timings exclude language bindings,
allocation of source and output, I/O, scheduling and output checks.

[Driver](layout/owners.rs) and [paired runner](layout/owners.py). Rust 1.100.1, macOS
arm64, default target, optimization level 3. Each timed sweep includes
window validation and destination construction. Input views are prepared
once. Every result is checked against a scalar inclusive comparison at
32768 or a direct clipped 3³ maximum. The workspace allocation test
separately checks both extrema and threshold.

Run from the root with a local copy of the baseline revision.

```sh
work=$(mktemp -d)
git archive d5d67cd crates/chunkprocessing/src | tar -xf - -C "$work"
for build in base candidate; do
    src=crates/chunkprocessing/src/lib.rs
    if [ "$build" = base ]; then src="$work/$src"; fi
    rustc --edition=2021 -C opt-level=3 --crate-name chunkprocessing --crate-type rlib \
        "$src" -o "$work/lib$build.rlib"
    rustc --edition=2021 -C opt-level=3 --extern chunkprocessing="$work/lib$build.rlib" \
        benchmarks/layout/owners.rs -o "$work/driver-$build"
done
python3 -B benchmarks/layout/owners.py "$work/driver-base" "$work/driver-candidate" > "$work/owners.csv"
```

For the current library alone, run
`cargo run --manifest-path benchmarks/Cargo.toml --release --locked --bin cp-owners`.
