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
