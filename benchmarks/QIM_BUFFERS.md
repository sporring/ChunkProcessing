# Whole-array filters and borrowed channels

Apple M1, macOS arm64, Rust 1.100.1 release, Python 3.12.16 and
NumPy 2.5.5. One worker, 64 × 96 × 128 samples. The
[driver](qim_buffers.py) checks complete output on the first and last
timed calls. It keeps one warm-up, then reports the median of seven
additional calls. First calls share the loaded process. All image buffers,
coordinates and pixel scratch are allocated before timing. The
[CSV](results/m1-qim-buffers.csv) includes throughput and peak Python
allocations traced on a separate call.

| Operation | First ms | Warm-up ms | Median ms | Caller scratch bytes |
| --- | ---: | ---: | ---: | ---: |
| Dense linear sampling, native baseline `a555dd2` | 13.730 | 13.918 | 12.969 | 0 |
| Dense linear sampling | 12.979 | 12.912 | 12.962 | 0 |
| Interleaved channel, linear sampling | 14.268 | 13.958 | 14.109 | 0 |
| UInt16 first Z derivative and YX smoothing | 31.916 | 32.236 | 32.054 | 443,352 |
| Float32 bounds scan | 0.300 | 0.261 | 0.254 | 0 |
| Float32 maximum, total order | 1.777 | 1.697 | 1.582 | 0 |
| Float32 maximum, propagate | 2.321 | 2.283 | 2.291 | 0 |
| Float32 smoothing, standard | 3.174 | 3.666 | 3.272 | 98,304 |
| Float32 smoothing, propagate | 3.633 | 4.351 | 3.488 | 98,304 |
| Float32 smoothing, propagate with one NaN | 3.548 | 3.570 | 3.439 | 98,304 |

Both dense sampling measurements use the same Python driver and adapter,
with different native binaries. Dense performance was effectively unchanged
in this run. Direct channel reads took about 9% longer than an already
dense source. Packing the channel would require 1,572,864 extra bytes and
a copy. The test passes the original channel address. The measured Python
peak was 2,381 bytes for channel sampling and 1,913 for dense sampling.

For sigma 1 and radius 4 the integer derivative uses 442,368 bytes of
rolling cache, 768 bytes of line and 216 bytes of taps. A full floating
volume would use 6,291,456 bytes. The [Rust allocation test](../crates/chunkprocessing/tests/window_allocations.rs)
checks zero application allocations for the integer derivative and strided
linear sampler. Python tracing excludes the native allocator. Gaussian
smoothing still allocates coefficient vectors. Peak process RSS was not
measured.

The propagation timings cover a nonnegative ramp with positive taps.
The opt-in Float32 smoothing time includes the bounds scan. Float64,
negative zero, negative finite samples and exceptional values with very
wide supports can require the slower direct calculation. Keep the existing
defaults. Rerun on each platform before making a dispatch decision.

## Reproduce

Build the release library with `cargo build --locked --release -p chunkprocessing-ffi`.
Set `CHUNKPROCESSING_LIB` to the resulting shared library. Optionally set
`CP_BASELINE` to a saved release binary from `a555dd2`. With
`PYTHONPATH=bindings/python` run `python -B benchmarks/qim_buffers.py`.
No neighboring checkout or SciPy installation is required.
