# Widened non-flat integer morphology

[Opt-in calculation and storage rules](../spec/operations/wide-morphology.md).
Local Apple M1, macOS arm64, rustc 1.100.1 release, Python 3.12 and
NumPy 2.5.5. Run `python -B benchmarks/wide_morphology.py` with the
[matching library](../bindings/README.md#reproduce). No SciPy dependency.

The [driver](wide_morphology.py) uses 64 × 96 × 128 arrays, identical
seeded values in [40,209], asymmetric 3³ integral heights in [−9,9]
and wrap boundaries. This range keeps both profiles exact and comparable.
It checks each complete output against a separate Int64 calculation with
shifted arrays, outside the timer. The [acceptance suite](../bindings/python/test_wide_morphology.py)
also exercises overflow using arbitrary-precision Python integers.

Time in milliseconds per synchronous Python call, one worker. The first
call is the warm-up, followed by five timed calls with alternating order.
Plans, input, destination and caller scratch are prepared before timing.

| Type and operation | Typed first | Wide first | Typed median | Wide median | Typed cache bytes | Wide cache bytes |
|---|---:|---:|---:|---:|---:|---:|
| UInt8 erosion | 18.225 | 13.372 | 17.306 | 13.024 | 0 | 0 |
| UInt8 opening | 72.431 | 54.930 | 71.565 | 55.844 | 3,456 | 27,648 |
| UInt16 erosion | 13.537 | 12.436 | 13.098 | 12.501 | 0 | 0 |
| UInt16 opening | 53.465 | 54.379 | 54.960 | 54.656 | 6,912 | 27,648 |
| UInt32 erosion | 13.371 | 13.448 | 13.084 | 12.206 | 0 | 0 |
| UInt32 opening | 67.752 | 57.350 | 53.923 | 52.287 | 13,824 | 27,648 |

For opening the wide cache holds 27 rows of 128 Int64 values, or
27 KiB. It stays at this size as depth grows. Cache bytes exclude
the input, destination, offsets, heights, row keys and fixed stack
blocks. Allocation counts and peak RSS were not measured. The local
timings show no material slowdown at this shape. These measurements
do not establish performance on other processors or supports.

## Row cache comparison

On 26 December 2026, we compared `9ed4677` with that revision plus
the row cache change in [structured.rs](../crates/chunkprocessing/src/morphology/structured.rs).
The largest practical effect was on **shallow volumes**. A full non-flat
3³ opening on two 512² planes improved about 23×. Reflection aliases
several Z votes, and the previous row index sent distinct Y rows to the
same slot. On the deeper 64 × 96 × 128 volume the same support was
close to parity. These are whole-volume grayscale operations. Neither the
packed binary pipeline nor a flat rectangular filter uses this kernel.

Five fresh Python processes per series, alternating call order within
each process. One warm-up and six measured calls per build per case.
Times below are medians of the five per-process medians in milliseconds.
Speedup is the median of the five paired old/new ratios, with their
range. Each build used the same read-only source, destination and caller
scratch. Plans and array allocation are outside the timed Python call.
Every warm-up and measured output was checked against independent padded
Int64 extrema with reversed dilation offsets. Seeded integer-valued
inputs in [40,209] keep both arithmetic profiles exact including Float32.

### Representative results

Shapes are Z × Y × X or Y × X. UInt16 uses wide arithmetic and
Float32 and UInt8 use typed arithmetic. All rows below are openings.
The gap selects Y offsets −1 and +1. Adjacent selects −1 and 0.
The ball has 33 votes with height 5 minus squared distance. Full
rectangular supports include zero heights. The two-plane cases and
ball use reflect, the eight-plane case nearest and the deep cube wrap.

| Shape | Support | Type | Old ms | Updated ms | Paired speedup [range] |
|---|---|---|---:|---:|---:|
| 2 × 512 × 512 | full 3³ | UInt16 | 380.753 | 16.537 | 22.870× [22.280, 23.150] |
| 2 × 512 × 512 | full 3³ | Float32 | 372.717 | 15.973 | 23.173× [22.861, 23.417] |
| 2 × 512 × 512 | gap | UInt16 | 10.094 | 2.493 | 4.153× [4.019, 4.312] |
| 2 × 512 × 512 | gap | Float32 | 8.807 | 1.738 | 5.104× [4.898, 5.260] |
| 2 × 512 × 512 | adjacent | UInt16 | 1.807 | 1.818 | 0.994× [0.986, 1.004] |
| 2 × 512 × 512 | adjacent | Float32 | 1.051 | 1.125 | 0.935× [0.931, 0.951] |
| 8 × 64 × 1024 | gap | UInt16 | 18.245 | 2.457 | 7.404× [7.199, 7.499] |
| 8 × 64 × 1024 | gap | Float32 | 16.878 | 1.781 | 9.880× [9.359, 12.189] |
| 16 × 96 × 257 | ball | UInt16 | 30.156 | 29.258 | 1.017× [1.006, 1.031] |
| 16 × 96 × 257 | ball | Float32 | 27.867 | 28.030 | 0.986× [0.975, 1.008] |
| 64 × 96 × 128 | full 3³ | UInt16 | 33.461 | 32.471 | 1.025× [1.010, 1.098] |
| 64 × 96 × 128 | full 3³ | Float32 | 30.734 | 30.660 | 1.001× [0.996, 1.026] |

Keep the cache fix for the large collision gains. The adjacent Float32
control consistently lost about 6–7% on both volume sizes. The next
experiment should resolve rows once per output row for small supports
and check the cost of the new slot probes. The present results do
not isolate the cause. The result on dense supports depends on shape
and border mapping. The shallow and deep comparisons vary both.

### Edge cases and memory

A **2 × 1024 image** has just two rows. Unlike a two-plane volume it
can need every physical row with a small footprint. The workspace holds
only one row. The [first revision](results/m1-structured-initial.csv)
cached one 64-sample block of the extra row. A full 3 × 31 wrapping
support made shifted votes rebuild that block repeatedly. Median time
rose from 2.406 to 4.575 ms. Keeping two blocks reduced first-pass
evaluations from 126,976 to 8,192 in the corresponding regression.
The final paired series measured 2.548 versus 0.507 ms (5.03×).
Caller scratch was identical for every pair. The two local blocks take
1 KiB of payload together. Native allocations and peak RSS were not
measured here.

### Reproduce

Apple M1, 16 GB, macOS 26.7.4 arm64, AC power at process boundaries,
Low Power Mode off, rustc 1.100.1, default release target, one worker,
Python 3.13.5, NumPy 2.4.3. All local release builds succeeded with
the same warning that rust-objcopy could not load libLLVM to strip
debug information. Library sizes are outside this comparison.
[Main series](results/m1-structured-cache.csv) and
[additional volumes](results/m1-structured-volumes.csv) include
warm-ups, six observations in nanoseconds and workspace bytes.
The initial series predates the width-1025 case. From the repository
root with the measured source, run the [driver](structured_cache.py)
using the matching shared library suffix for your platform.

```sh
set -e
out=$(mktemp -d)
git archive 9ed4677 Cargo.toml Cargo.lock crates | tar -xf - -C "$out"
src=crates/chunkprocessing/src/array_filters/extended.rs
for build in old new; do
    if [ "$build" = new ]; then git show "ceaf0e2:$src" > "$out/$src"; fi
    cargo build --manifest-path "$out/Cargo.toml" --locked --release -p chunkprocessing-ffi
    cp "$out/target/release/libchunkprocessing_ffi.dylib" "$out/$build.dylib"
done
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for series in cache volumes; do
    flag=
    if [ "$series" = volumes ]; then flag=--volumes; fi
    for i in 1 2 3 4 5; do
        python -B benchmarks/structured_cache.py "$out/old.dylib" "$out/new.dylib" "$i" $flag
    done > "$out/$series.csv"
done
```
