# Integer stretch and byte reductions

## Linux motivation

The [EPYC 7643 measurements](../linux-epyc7643-20e3c88/summary.csv) at
20e3c88 predate these changes. Median time in µs for 512 × 1024 samples,
one worker, Rust 1.101.0. Both AVX2 controls used explicit compiler flags
with runtime dispatch disabled.

| Operation | Portable | Shipping at 20e3c88 | AVX2 without FMA | AVX2 with FMA | Native |
|---|---:|---:|---:|---:|---:|
| UInt16 → UInt8 stretch | 2151.12 | 2313.44 | 1350.20 | 549.84 | 549.64 |
| UInt8 statistics | 79.05 | 78.66 | 37.39 | 37.71 | 36.88 |
| Byte threshold and count | 226.45 | 226.05 | 88.23 | 86.82 | 87.62 |
| Packed threshold and count | 52.16 | 49.61 | 41.75 | 43.28 | 41.64 |

Stretch benefits from both extensions. Statistics improves with AVX2 alone.
The combined mask timings include creation and validation. They cannot
establish a gain from POPCNT or from counting alone. The updated
[probe](../../../cpu/README.md) measures these reductions independently.
Repeat the shipping profile on real x86-64 hosts before attributing a
speedup to the new dispatch.

## Apple M1 preservation check

[Raw batches](paired.csv) from 2026-12-27. Apple M1, macOS 26.7.4 arm64,
AC power, Low Power Mode off, rustc 1.100.1, LLVM 23.1.5. Compare the
core at c168a6f with the working tree including x86-64 stretch, statistics
and count dispatch. Compile both rlibs with `rustc --edition=2021 -O` and
`--cfg 'feature="cpu-dispatch"'`. Link the same updated CPU probe against
each with the same compiler and optimization level. Use one worker.

Two series of six paired launches each, original first on odd launches
and updated first on even ones. Each process checked 38 cases. All
8,208 batches reported zero heap allocations and all matched cases had
identical fingerprints and scratch sizes. The file retains the 21 stretch,
statistics, mask and short X cases including first and warm-up visits.
For each launch take the median of seven sample elapsed_ns/calls values.
The table gives the median paired change in time, 100 × (updated/original − 1).

| 512 × 1024 | Series 1 | Series 2 |
|---|---:|---:|
| UInt16 → UInt8 stretch | +0.33% | −0.17% |
| UInt8 statistics | +1.02% | +0.02% |
| Byte count | −0.28% | +0.57% |
| Packed count | −1.23% | +0.26% |
| Byte threshold and count | −0.45% | +0.58% |
| Packed threshold and count | −1.16% | +2.54% |

At 2048 × 4096 the first series showed +10.25% for packed threshold and
count and −14.46% for stretch. A repeat with the same executables gave
+1.11% and −0.01% respectively. The short X controls stayed within 1.5%
in both series. These observations show timing variability. On arm64 the
new dispatch is compiled out. Disassembly of the probe showed identical
count, statistics and X loops. Stretch differed in a diagnostic address.

## Cross-target checks

Release assembly for x86-64 Linux GNU, Windows MSVC and macOS showed
vector fused arithmetic in the specialized stretch loop, AVX2 byte
reductions and POPCNT for packed words. The existing short X FMA path
retains its own guard. Rosetta reported POPCNT and lacked AVX2 and FMA.
The optimized x86-64 operator tests and quick probe therefore exercised
the packed specialization and vector fallbacks. Native x86-64 timing and
execution of the new AVX2 paths remain outstanding.
