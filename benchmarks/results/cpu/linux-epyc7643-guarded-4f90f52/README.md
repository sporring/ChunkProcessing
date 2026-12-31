# EPYC guarded convolution and filter comparison

On 31 December 2026, compare revision `4f90f52` with baseline
`092ab2d` on bertha, an AMD EPYC 7643 Linux x86-64 host. The benchmark
uses Rust 1.101.0, LLVM 23.1.8, generic release targets and one worker.
The host reported AVX and FMA. The governor was `ondemand`, and the
load average immediately before collection was 0.81, 0.41, 0.18.
CPU affinity and frequency were not fixed. The host is a mains-powered
server. Recordings were made in the existing ChunkProcessing checkout.

The [summary](summary.csv), [launch medians](launches.csv) and
[raw observations](raw.csv) contain 54 cases, six fresh processes and
three builds per process. Each case rotates build order, retains the
first call, warm-up and seven measured batches, and uses the same
addresses for each build. Shipping is the pre-change baseline, guarded
is the current build, and portable is the current build without default
features. The harness verifies each complete output against an independent
reference and checks that workspace and allocation counts match. An
independent order audit passed and [five integration tests](epyc-guarded-check.log)
passed against each of the three exact measured cores.

| Case | Baseline ms | Guarded ms | Paired speedup |
|---|---:|---:|---:|
| 512², Y axis, nine taps | 5.789 | 0.198 | 29.30× |
| 512², default Gaussian | 7.129 | 0.555 | 12.89× |
| 512², reflected Gaussian | 7.110 | 0.589 | 12.29× |
| 512², UInt16 fixed convolution | 7.168 | 0.486 | 14.74× |
| 512², Int32 fixed convolution | 7.275 | 0.637 | 11.62× |
| 512², Float64 fixed convolution | 6.204 | 0.449 | 14.06× |
| 9×64×129, 3D Sobel | 7.642 | 0.473 | 16.18× |
| 9×64×129, structure tensor | 1.216 | 0.165 | 7.39× |

Speedups are medians of paired launch ratios, so they can differ from
ratios of displayed medians. No case had a median paired slowdown over
0.2%. Short X and Float32 fixed controls remained near parity. The
portable build preserves numerical results, but this host has FMA and
does not validate the runtime feature-miss branch on a non-FMA processor.
These measurements exclude client scheduling, I/O, RSS and native
assembly inspection.

For reproduction use [the guarded driver](../../../cpu/intel_guarded/README.md).
The Linux runner is copied into the checkout's ignored `target/`
directory, with `PYTHONPATH` set to `benchmarks/cpu/intel_guarded`.
It omits the macOS-only assembly audit and records `uname -a`. Run
`verify.py OUT --no-assembly` and `check.py OUT` before rebuilding.
See [host.json](host.json), [host details](epyc-guarded-host.txt) and
the recorded build hashes for provenance.
