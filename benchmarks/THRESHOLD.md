# UInt16 threshold SIMD on Apple M1

The [threshold kernel](../crates/chunkprocessing/src/intensity/threshold.rs) chooses strict or inclusive comparison once per slice. The former loop at `639aeeb` selected the comparison inside the sample loop. Both versions use safe Rust, caller storage and a single pass.

## Code generation

Inspecting the release library with `otool -tvV` on macOS arm64 (Rust 1.100.1, LLVM 23.1.5, default release flags) showed NEON in both builds. In the baseline, each group of 16 samples incurred two `cmhi.8h` and two `cmhs.8h` comparisons, two packs and a mask selection. In the revised kernel a branch selects one of two loops. Each processes 64 samples per main iteration, using just the requested comparison, one pack per 16 samples and a mask for canonical 0/1 bytes. Short tails retain the same contract. Other compilers and CPUs can generate different instructions.

## Reused output

[Run the comparison](README.md#threshold-simd) with a baseline and candidate library built on the same host. The [raw samples](results/m1-threshold-simd.csv) include five fresh Python processes. Each shuffled the three routes for each of ten batches per shape and comparison. Values below are microseconds per call, taking the median of the final seven batch means in each process, then the median across processes.

Each route uses the same read-only C-order UInt16 input and preallocated Boolean output, level 32767, seed 20261219. The driver checks every output byte against NumPy before and after timing. Python 3.12.16 and NumPy 2.5.5. Rust times include the ctypes call with prepared pointers. Public dispatch and output allocation are excluded.

| Z×Y×X | Old > | New > | NumPy > | Old ≥ | New ≥ | NumPy ≥ |
|---|---:|---:|---:|---:|---:|---:|
| 32×64×64 | 6.565 | 4.767 | 4.835 | 6.527 | 4.760 | 4.837 |
| 64×96×128 | 36.454 | 24.967 | 25.473 | 36.392 | 20.837 | 23.562 |
| 31×65×97 | 9.483 | 6.775 | 6.923 | 9.466 | 5.867 | 6.275 |
| 128×256×256 | 461.266 | 428.078 | 428.865 | 446.307 | 456.755 | 471.802 |
| 256×512×512 | 3852.125 | 3806.062 | 3745.208 | 3860.479 | 3813.000 | 3758.354 |

The three smaller shapes improved consistently. The two larger shapes show less benefit and some reversals, including an increase of 2.3% in the inclusive median at 128×256×256. Each call still reads two bytes and writes one per sample. The narrowing gap is consistent with memory bandwidth limiting throughput. No hardware counters were collected.

## Public qim3d path

A separate local check used the experimental qim3d branch at `6bebbc4` with its working-tree adapter, alternating original and required-native calls in randomized order. Each call to `Threshold(32767)` on a volume allocated its Boolean result. The filter object and library were already loaded. Times are median microseconds per call across 17 measured batches after three warm-up rounds in one process. Both libraries produced byte-identical masks to NumPy.

| Z×Y×X | Original qim3d | Previous Rust via qim3d | Revised Rust via qim3d |
|---|---:|---:|---:|
| 32×64×64 | 5.524 | 10.668 | 8.684 |
| 64×96×128 | 25.928 | 39.931 | 29.225 |
| 31×65×97 | 7.534 | 13.424 | 10.816 |
| 128×256×256 | 483.380 | 483.130 | 447.766 |
| 256×512×512 | 4161.688 | 4257.917 | 4057.500 |

At 64×96×128 the integrated Rust path took 26.8% less time. NumPy still leads for the smaller volumes. Retain the original qim3d default until repeated end-to-end trials justify a change.
