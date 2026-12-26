# Zarr block I/O in StackProcessing

See also [qim3d resident arrays, compression and concurrency](VOLUME.md)
and [encoded buffer reuse during reads](REUSE.md).

Apple M1, macOS 26.7.4 arm64, .NET SDK 10.0.203, Rust 1.100.1 release,
Python 3.12, NumPy 2.5.5 and Zarr 3.4.2. The [runner](run.py) builds
a temporary variant of StackProcessing's ZarrPathBench at `d3ff6041`.
It switches the prototype calls to the public .NET handle and keeps
the original pipeline traversal, pool, threshold, timers and independent
Python verifier. Host assemblies were already built. The ZarrNET.dll
SHA-256 was `41a631876da2725a47de8107f2e97c409364a955e8b4f772fdb53fdfc7e5875f`.

## Warm results

Cells show ChunkProcessing median milliseconds and speedup relative to
the default Zarr.NET path. The unit of work is the **whole dataset**.
One first pass followed by five warm passes per process. Writes use
ordinary close with staged rename in ChunkProcessing. SyncAll is a
separate control. Cached local I/O and other machine activity affect
these results. Treat close timings as workload-specific.

| Input and block size | Read | Write template | Copy | Threshold ≥128 |
|---|---:|---:|---:|---:|
| Raw 32 KiB | 0.85 (6.56×) | 14.79 (1.69×) | 16.52 (1.97×) | 22.64 (1.64×) |
| Raw 256 KiB | 1.83 (6.71×) | 28.16 (2.76×) | 52.28 (1.38×) | 20.47 (2.56×) |
| Raw 1 MiB | 0.94 (1.74×) | 7.07 (2.01×) | 8.60 (1.49×) | 8.14 (1.18×) |
| Raw 4 MiB | 16.56 (1.05×) | 61.23 (1.37×) | 94.63 (1.08×) | 62.45 (1.25×) |
| Zstd 256 KiB | 1.49 (11.50×) | 26.92 (1.88×) | 20.92 (4.22×) | 65.80 (0.78×) |
| Zstd noisy 256 KiB | 2.35 (15.20×) | 52.41 (2.15×) | 41.17 (2.37×) | 27.19 (2.98×) |
| Blosc-LZ4 256 KiB | 7.73 (4.37×) | 24.87 (2.36×) | 25.55 (3.50×) | 30.14 (1.47×) |

[Pass timings and memory](m1.csv) include first-call time, all warm
times, median throughput in logical UInt16 MiB/s, median managed bytes,
process peak RSS, pool peaks and physical payloads. `net` is Zarr.NET,
`direct` is its small-stream-buffer control. `zarrs` means the real
ChunkProcessing reader or SyncAll writer. `close` uses the same reader
and Close writer. Blosc rows were remeasured after eliminating the decoded
copy. The last four rows are separate reversed-order repeats with 11 warm
passes, retained alongside the original observations.

* **Large raw.** The 128 MiB input took 16.56 vs 17.47 ms to read.
  The repeat gave 10.97 vs 13.35 ms (1.22×). Direct reads remove a
  decoded allocation and copy. The evidence supports near parity or a
  modest gain here. It does not isolate a cause for the earlier prototype
  result of 0.74×.
* **Zstd threshold.** The first comparison took 65.80 vs 51.49 ms.
  The repeat gave 31.70 vs 45.19 ms (1.43×). No reliable advantage
  established. Separate storage, kernel and system load before switching.
  Managed allocations fell from 54.94 MiB to 0.077 MiB per warm pass.
* **Durability.** SyncAll raised Zstd copy from 20.92 to 256.65 ms
  and raw 4 MiB copy from 94.63 to 432.33 ms. Pick the required policy
  at open. Neither policy provides dataset-level durability.
* **Memory.** Across the 105 main configurations all 22,800 timed
  rentals were returned. Peak was one live block for read, write or copy
  and two for threshold. The separate F# test measured zero managed bytes
  for 128 warmed reads of each tested codec. On constant 4 MiB blocks,
  the isolated Rust allocator test measured a largest request of 152
  bytes for raw and Zstd reads and 17,616 bytes for Blosc (previously
  4,194,304). Encoded scratch depends on compressibility. This probe
  excludes native C allocations, kernel cache and the caller's block.
  A separate Python process with psutil went from 1 to 9 threads on
  first open and stayed at 9 after repeated closes. zarrs defaults consult
  `rayon::current_num_threads()`. The extra workers are idle during these
  serial transfers. Avoid changing the host's global Rayon configuration.

## Reproduce

Use the [source build](../../zarr/README.md), a prebuilt matching host
benchmark at `../stackProcessing/tmp/fft/bin/ZarrPathBench/release`
(or set `ZARR_HOST`) and a local scratch disk. From ChunkProcessing root
with the same Cargo target directory for both builds, or both defaults,
run the following commands. The runner only reads the host checkout.

```sh
cargo build --release --locked -p chunkprocessing-ffi
cargo build --release --locked --manifest-path zarr/Cargo.toml
python -B benchmarks/zarr/run.py --cases edges fill7 --backends close zarrs --repeat 1
python -B benchmarks/zarr/run.py --cases small medium large thick zstd blosc noisy --backends net direct zarrs close --repeat 5 > main.jsonl
python -B benchmarks/zarr/run.py --cases zstd --ops threshold --backends close net --repeat 11
python -B benchmarks/zarr/run.py --cases thick --ops read --backends zarrs net --repeat 11
```

The host generates TCZYX arrays with singleton T and C. ZYX is 16×128×256
for small, 64×1024×1024 for thick, otherwise 16×512×512. Blocks range
from 4×64×64 to 8×512×512. The runner verifies the read digest on a
separate traversal and all written arrays outside measurement. It also
checks dimensions, dtype, active counts and pool balance. The untimed
edge and fill checks use 7×39×67 with 3×17×29 blocks. These trials do
not establish sustained throughput beyond RAM or on another platform.
