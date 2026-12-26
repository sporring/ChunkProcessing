# Encoded buffer reuse in Zarr volume reads

On an Apple M1, reusing one buffer per compressed array read reduced
cumulative Rust allocation requests by **87–97% in bytes**. The mixed
32 KiB grid went from 256 encoded allocations to one. The smooth
Blosc-LZ4 grid needed three successive sizes. Key and path allocations
remain. Raw and independent block controls requested exactly the same
counts and bytes in both builds.

**Peak memory stayed similar.** The largest increase in measured live
Rust requests was 192 bytes as the retained frame overlapped subsequent
path construction. Median process peak RSS changed by less than 0.4 MiB
per comparison. Account for the largest frame seen so far until return,
even if the remaining keys are tiny or absent. On a clipped grid its
lifetime can overlap a decoded edge buffer that was unnecessary earlier.
Increasing frame sizes can still require one allocation per key.
Growth releases the previous frame first.

**Timing is inconclusive.** Every paired range included ratios on both
sides of one. Keep the change for its lower allocation traffic. The
results give no reason to change worker counts or host dispatch.

## Per 8 MiB read

Each arrow shows baseline → reuse. Times are medians of six process
medians. Speedup is the median and range of six paired baseline/reuse
time ratios, so it can differ from the ratio of the two time columns.
Allocation and peak columns use Rust allocator bytes, including paths.
RSS includes the destination, reference image, codecs and runtime.

| Grid | Codec | Time (ms) | Speedup (×) [range] | Requests | Total (KiB) | Live peak (KiB) | RSS (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|
| packed32 | raw | 5.727 → 5.838 | 0.996 [0.969–1.040] | 1536 | 87.9 | 0.2 | 20.22 → 20.20 |
| packed32 | zstd | 10.597 → 10.451 | 1.018 [0.990–1.042] | 1792 → 1537 | 4705.0 → 120.7 | 32.0 → 32.2 | 20.42 → 20.38 |
| packed32 | blosc-lz4 | 5.711 → 5.551 | 1.031 [0.964–1.488] | 1792 → 1537 | 4465.5 → 124.4 | 32.0 → 32.2 | 20.36 → 20.30 |
| packed32 | blosc-zstd | 10.332 → 10.200 | 1.016 [0.998–1.115] | 1792 → 1537 | 4713.1 → 125.2 | 32.0 → 32.2 | 20.52 → 20.43 |
| packed256 | raw | 1.632 → 1.617 | 1.001 [0.891–1.080] | 192 | 11.1 | 0.2 | 20.21 → 20.23 |
| packed256 | zstd | 6.269 → 6.181 | 1.016 [0.991–1.122] | 224 → 193 | 4621.9 → 267.2 | 256.0 → 256.2 | 20.37 → 20.36 |
| packed256 | blosc-lz4 | 1.521 → 1.288 | 1.134 [0.887–1.228] | 224 → 193 | 4253.9 → 267.6 | 256.0 → 256.2 | 20.34 → 20.31 |
| packed256 | blosc-zstd | 5.686 → 5.735 | 1.012 [0.963–1.107] | 224 → 193 | 4623.4 → 267.7 | 256.0 → 256.2 | 20.61 → 20.52 |
| tiled256 | raw | 1.724 → 1.723 | 1.019 [0.889–1.171] | 193 | 266.9 | 256.2 | 20.22 → 20.26 |
| tiled256 | zstd | 6.696 → 6.894 | 0.985 [0.917–1.109] | 225 → 194 | 4879.1 → 523.1 | 512.0 → 512.2 | 20.88 → 20.66 |
| tiled256 | blosc-lz4 | 1.705 → 1.694 | 1.024 [0.974–1.203] | 225 → 194 | 4446.5 → 523.5 | 512.0 → 512.2 | 20.83 → 20.52 |
| tiled256 | blosc-zstd | 6.492 → 6.185 | 1.035 [0.980–1.131] | 225 → 194 | 4880.5 → 523.6 | 512.0 → 512.2 | 20.72 → 20.76 |
| smooth256 | raw | 1.655 → 1.663 | 1.013 [0.852–1.175] | 192 | 11.1 | 0.2 | 20.21 |
| smooth256 | zstd | 10.242 → 10.062 | 1.018 [0.974–1.111] | 224 → 193 | 1040.1 → 43.3 | 32.2 → 32.3 | 20.42 → 20.35 |
| smooth256 | blosc-lz4 | 1.034 → 1.028 | 1.015 [0.924–1.334] | 224 → 195 | 303.7 → 39.2 | 9.2 → 9.4 | 20.31 → 20.33 |
| smooth256 | blosc-zstd | 9.907 → 9.812 | 1.025 [0.996–1.036] | 224 → 193 | 1042.6 → 43.9 | 32.2 → 32.4 | 20.53 → 20.51 |
| blocks256 | raw | 1.819 → 1.640 | 1.084 [0.959–1.354] | 192 | 11.1 | 0.2 | 20.23 → 20.22 |
| blocks256 | zstd | 6.181 → 6.060 | 1.030 [0.976–1.201] | 224 | 4621.9 | 256.0 | 20.63 → 20.66 |
| blocks256 | blosc-lz4 | 1.281 → 1.291 | 0.982 [0.912–1.232] | 224 | 4253.9 | 256.0 | 20.48 → 20.34 |
| blocks256 | blosc-zstd | 5.551 → 5.585 | 0.995 [0.947–1.083] | 224 | 4623.4 | 256.0 | 20.41 |

Single entries indicate equal rounded values. The [observations](reuse-m1.csv)
include first calls, all nine measured durations and exact allocation counts.

## Reproduce

Run `python3 -B benchmarks/zarr/reuse.py` from the repository root with Git,
Rust and the [Zarr build prerequisites](../../zarr/README.md) on macOS or
Linux. The [runner](reuse.py) builds [the same driver](reuse.rs) against
the Zarr sources and lockfiles from `ceaf0e2` and the working tree, in a
temporary directory. It writes `target/zarr-reuse/reads.csv`. Measurements
here used macOS 26.7.4 arm64, AC power, rustc 1.100.1, release defaults,
one synchronous reader and cached local files.

* The baseline writes each UInt8 2048 × 4096 array once. Both builds
  read the same files. Packed grids use 8 or 64 whole rows per key.
  Tiled keys span 128 × 2048 samples. Numbers in grid names give KiB
  per decoded key. Alternate deterministic xorshift noise and a smooth
  diagonal ramp by key in a checkerboard. Smooth256 uses only the ramp.
  Blocks256 uses the packed256 data pattern with independent block calls.
  Compression level is 3 with checksum for standalone Zstd and no
  shuffling for either Blosc codec.
* Alternate the first build between pairs. In each fresh process, open
  once, warm up once, time nine reads and count allocations on a separate
  eleventh read. Reset the destination and check every byte against
  the generated input outside each timed interval. All 2,640 reads passed.
* The counting allocator forwards to System. Timing runs disable counting
  but retain the flag check. Peak records simultaneously live Rust requests
  within the counted call, treating reallocations as replacements. It
  excludes allocator rounding and C codec heaps. Process peak RSS comes
  from wait4 and includes setup. Filesystem cache and machine activity
  can affect timings. The tests cover this machine and these layouts only.
