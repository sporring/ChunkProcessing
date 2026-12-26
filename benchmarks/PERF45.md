# Unequal point matching and sparse filters

Apple M1, macOS 26.7.4 arm64, AC power, rustc 1.100.1 default release
target, Python 3.12 and NumPy 2.5.5. Both builds used the same local
checkout with the packed morphology changes. The baseline uses
`registration.rs` and `array_filters.rs` from `ceaf0e2`. No binding
changes or explicit CPU intrinsics. One synchronous worker.

Two series of six paired launches are included. Background load varied
substantially in the first series. The second ran separately from the
builds and correctness checks. Keep both series and interpret small
differences cautiously. Times are medians of process medians. Speedup
is the median of paired old/new ratios, with the full range in brackets.

## Unequal matching

The [Rust driver](matching.rs) generates deterministic 3D coordinates
on grids of 4,096 levels or four levels (many ties) per axis. Each call
includes allocation, distances, sorting, mass transfers and freeing.
Alternate which version launches first. Check each score against the
first and compare score bits between builds. One warm-up, five measured
calls. [All scores, times, allocation requests and RSS](results/matching-m1.csv).

| Points | Levels | Old → new (ms) | Speedup (×) [range] | Median peak RSS (MiB) |
|---|---:|---:|---:|---:|
| 32 × 41 | 4096 | 0.033 → 0.026 | 1.26 [0.45–1.44] | 1.55 → 1.53 |
| 256 × 319 | 4096 | 3.656 → 2.575 | 1.42 [1.13–2.04] | 4.41 → 4.10 |
| 256 × 319 | 4 | 5.912 → 2.677 | 2.10 [1.60–3.55] | 3.47 → 2.83 |
| 1024 × 1281 | 4096 | 74.493 → 52.258 | 1.41 [1.03–1.72] | 31.70 → 21.67 |

All three Rust allocation requests overlap. Total requested bytes were
`24*n*m + 8*(n+m)` before and `16*n*m + 8*(n+m)` after. The largest
case fell from 31,500,296 to 21,006,344 bytes. RSS is the child process
high-water mark from wait4, including runtime and input. Repeated fitting
reuses the table. These times measure a standalone matching call.

## Sparse neighborhoods through Python

[Paired driver](perf45.py) and [all timings](results/sparse-m1.csv).
The two libraries use the same read-only source, caller output and typed
scratch. Prebuild plans and exclude allocation of the caller buffers.
Alternate order on each visit and across launches. Compare every output
byte and check destination identity after every call, including warm-up.
Take six measured calls per version. Independent sorted-vote tests cover
all five modes, large offsets, duplicate votes and exceptional values.

Widths 7 and 129 use 4 × 64 rows. Width 512 uses 8 × 64 rows. The
cross has seven votes, ball 33 and X line four (±1 and ±2). The
Float32 input includes NaNs and negative zeros.

| Operation and type | 7 px (×) | 129 px (×) | 512 px (×) [range] | 512 px old → new (ms) |
|---|---:|---:|---:|---:|
| Median cross, UInt16 | 1.03 | 1.14 | 1.13 [0.98–1.26] | 15.675 → 14.384 |
| Median ball, UInt16 → Float32 | 1.06 | 1.12 | 1.16 [1.07–1.31] | 61.568 → 52.506 |
| Median line, Float32 | 0.95 | 1.01 | 1.01 [0.79–1.31] | 6.784 → 6.389 |
| Maximum cross, UInt32 → Float32 | 1.68 | 13.23 | 20.59 [8.17–34.06] | 7.888 → 0.370 |
| Minimum ball, Int16 → Float64 | 1.97 | 19.01 | 28.22 [21.10–40.06] | 35.221 → 1.145 |
| Maximum cross, UInt16 | 1.00 | 1.00 | 1.00 [0.98–1.87] | 0.117 → 0.117 |
| Opening cross, UInt16 | 1.00 | 1.00 | 1.00 [0.65–1.86] | 0.234 → 0.233 |

The seven-pixel Float32 line median cost about 2 µs more per call
(47 → 49 µs). Wider Float32 lines showed little change. The mixed
extrema timing gains apply to sparse integer inputs with floating
destinations. Ordinary same-type maximum already had a contiguous
inner loop. Sharing the new block implementation slowed that control
and opening in a trial, so both keep the original full-row loop.

Median descriptors use 16 bytes per active vote (previously 24) and
flat compound cache tags use 8 per slot (previously 16). Both tables
allocate once per call. Caller scratch is unchanged. Mixed extrema
use zero heap requests and a local block of 128 source values, up to
512 bytes for supported integer inputs. These are payload sizes.
No separate process RSS is attributed to a filter within the shared
Python process. Disassembly with `xcrun llvm-objdump` of the release
library's `Neighborhood::rank_into` shows `umax.4s` for UInt32 and
`smin.8h` for Int16 in the new code. The baseline lacked these
vector extrema in those functions. Other CPUs remain unmeasured.

## Reproduce from the repository root

Use macOS or Linux, Python with NumPy and a checkout containing the
baseline commit. On Linux replace dylib with so. Keep generated files in
a fresh build directory. Use the same compiler and flags for both builds.

```sh
set -e
mkdir -p target
dest=$(mktemp -d "$PWD/target/matching.XXXXXXXX")
mkdir -p "$dest/src/benchmarks" "$dest/src/tests/support"
cp -R crates Cargo.toml Cargo.lock "$dest/src/"
cp benchmarks/Cargo.toml benchmarks/Cargo.lock benchmarks/matching.rs "$dest/src/benchmarks/"
cp tests/support/allocations.rs "$dest/src/tests/support/"
for version in before after; do
    for name in registration array_filters; do
        file=crates/chunkprocessing/src/$name.rs
        if [ "$version" = before ]; then
            git show ceaf0e2:"$file" > "$dest/src/$file"
        else
            cp "$file" "$dest/src/$file"
        fi
    done
    cargo build --manifest-path "$dest/src/benchmarks/Cargo.toml" --locked --release --bin cp-matching --target-dir "$dest/bench"
    cargo build --manifest-path "$dest/src/Cargo.toml" --locked --release -p chunkprocessing-ffi --target-dir "$dest/native"
    cp "$dest/bench/release/cp-matching" "$dest/$version"
    cp "$dest/native/release/libchunkprocessing_ffi.dylib" "$dest/$version.dylib"
done
for launch in $(seq 1 12); do
    PYTHONPATH=bindings/python python3 -B benchmarks/perf45.py "$dest" "$launch" .dylib
done
```
