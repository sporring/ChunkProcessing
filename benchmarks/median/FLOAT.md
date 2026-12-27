# Exact Float32 cubic medians on borrowed planes

On Apple M1, replacing one face per horizontal step **and** narrowing
the rank using the previous median improved all 27 tested combinations.
The 5³ kernel took **95.5 ms instead of 245.3 ms** for one 1024² ramp
plane. Uniform random values took **202.4 ms instead of 336.2 ms**.
The [production code](../../crates/chunkprocessing/src/filters/median/float.rs)
is safe Rust. See the [contract](../../spec/operations/median.md#float32-sliding-selection),
[experiment plan](FLOAT_TRIAL.md), [128² observations](m1/float.csv)
and [1024² observations](m1/float-wide.csv).

## Single-worker results

One output plane at global Z = 3 of seven independently allocated input
planes, including physical XY edges with positive-zero exterior. Times in
milliseconds per plane. Each first and warm-up pair refers to the first
two observations for that method and case in a running process. No process
startup or I/O. Use the median of trials 2–6 after rotating method order.
Throughput counts output pixels. Baseline is the actual Rust
`median_plane_into::<f32>` at `4811834`. Library takes scratch before a contiguous YX destination view. Both routes use the same borrowed planes.

| 1024² input | Side | Baseline first / warm-up | Library first / warm-up | Baseline median | Library median | Speedup | Library MPix/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ramp | 3 | 52.7 / 51.9 | 24.7 / 24.2 | 51.8 | 24.3 | 2.14× | 43.22 |
| Uniform | 3 | 159.9 / 155.0 | 61.6 / 60.7 | 155.0 | 59.5 | 2.60× | 17.61 |
| Ramp | 5 | 247.9 / 245.1 | 95.7 / 97.2 | 245.3 | 95.5 | 2.57× | 10.98 |
| Uniform | 5 | 352.1 / 351.8 | 208.5 / 208.8 | 336.2 | 202.4 | 1.66× | 5.18 |
| Ramp | 7 | 626.4 / 624.4 | 290.4 / 284.3 | 631.2 | 282.3 | 2.24× | 3.71 |
| Uniform | 7 | 710.3 / 710.5 | 485.1 / 477.8 | 709.6 | 478.4 | 1.48× | 2.19 |

The StackProcessing `4f65f37d` report in `benchmarks/results/summary.csv`
measured 95.53 s for the 1024³ Float32 5³ TIFF pipeline and 77.51 s for
C++/ITK. ITK led at that radius at all three sizes. The ITK driver sets
the radius and leaves the median border at its default. This trial
isolates the numerical work with identical borders and a single worker.
The pipeline comparison still needs to be repeated with matched border
and scheduling choices. Avoid extrapolating these timings to other CPUs.

### Sensitivity to the data

Speedup over the baseline for 128² outputs. The two scientific examples
are centered crops from qim3d `5bb1a48` converted exactly from UInt8 to
Float32. They retain the original spatial correlations and quantization.
Native floating acquisitions with different noise distributions remain
untested.

| Image | 3³ | 5³ | 7³ | Library 5³ MPix/s |
|---|---:|---:|---:|---:|
| StackProcessing ramp | 2.10× | 2.44× | 2.04× | 10.70 |
| Uniform [−1, 1) | 2.66× | 1.68× | 1.45× | 5.45 |
| Gaussian noise | 2.65× | 1.66× | 1.43× | 5.43 |
| Smooth sinusoids | 3.31× | 1.55× | 1.32× | 5.36 |
| Five repeated levels | 4.32× | 2.68× | 2.43× | 11.86 |
| Bone | 2.83× | 1.70× | 1.72× | 6.12 |
| Fly | 2.89× | 1.91× | 1.74× | 6.92 |

### What helped at 5³

Warm ns per output pixel on 128². Scratch is the active reusable application
buffer in bytes. N = K³ and F = K². All candidates use O(N) space or less
in addition to their input and output. See the [trial code](float_candidates.rs)
and [AArch64 partition](float_neon.rs).

| Method | Ramp | Uniform | Smooth | Bone | Scratch bytes |
|---|---:|---:|---:|---:|---:|
| Baseline · existing row gather and total order | 227.9 | 308.9 | 289.0 | 278.0 | 500 |
| Fixed · const-generic gather and rank 62 | 243.1 | 327.7 | 303.3 | 285.5 | 500 |
| Keys · gather directly to UInt32 keys and select | 238.6 | 303.5 | 278.2 | 260.6 | 500 |
| Radix · MSD four bits per pass then short selection | 972.6 | 585.8 | 990.2 | 1140.5 | 564 |
| Rolling · update a face, copy ring and select | 195.5 | 287.8 | 260.9 | 249.2 | 1,000 |
| Sorted · reuse sorted faces and merge the sorted cube | 251.0 | 536.6 | 403.4 | 477.5 | 1,600 |
| Pivot · count around the center then select on a miss | 117.2 | 315.0 | 238.8 | 245.6 | 500 |
| Neon · partition four keys per shuffle, scalar finish | 116.3 | 309.5 | 196.4 | 231.8 | 1,000 |
| **Library · rolling faces and four verified pivots** | **93.5** | **183.4** | **186.7** | **163.4** | **500** |

The baseline already specializes common row copies. Fixing the cube size
alone gave little benefit. The order-preserving key enables unsigned SIMD
comparisons but still leaves most of the work in selection. Repeated
radix passes were particularly costly on the low-cardinality images.
Updating the whole sorted cube cost more than the saved face sorting.
The explicit NEON partition did well on ramps and about tied on uniform
data. It remains benchmark-only. The production 5³ loop emitted
`cmhi.4s` and `sub.4s` in this build, confirmed with `otool -tvV`.

**Why the combined method helps.** Each X step keeps 100 of the previous
125 keys. The previous answer is often close to the next answer even on
random data. Take its nearest strictly lower and higher neighbors in one
resident face, the previous answer and the spatial center. Count the votes
on both sides of each pivot. A certified median returns immediately.
Otherwise compact only keys still capable of containing the median and
perform exact integer selection at the adjusted rank. The counts include
all 125 samples. The prediction changes the work, never the answer.

### Where time goes

Separate warm ns per pixel from the [stage driver](float.rs). Fixed
times a fresh cube and `total_cmp`. Library uses the actual ring update
and rank functions. Gather includes encoding new keys for Library.
Rank includes choosing pivots, counting, compacting and finishing as
needed. The stage timers omit row resolution. Pre-fill at most 32 cubes
at a time for destructive selection or replay a batch of rings outside
the rank timer. The timers have different cache and loop costs from a
fused call. Use complete plane calls for deciding which kernel to ship.

| Case | Fixed gather | Fixed select | Library update | Library rank |
|---|---:|---:|---:|---:|
| 3³ uniform | 6.6 | 136.5 | 5.3 | 50.5 |
| 5³ ramp | 31.1 | 212.7 | 11.9 | 81.6 |
| 5³ uniform | 31.0 | 292.5 | 12.3 | 171.3 |
| 5³ Gaussian | 31.5 | 296.7 | 12.6 | 177.4 |
| 5³ smooth | 31.6 | 279.0 | 12.0 | 175.1 |
| 5³ repeated | 30.9 | 203.5 | 12.0 | 71.2 |
| 5³ bone | 32.1 | 247.9 | 12.4 | 140.9 |
| 5³ fly | 31.3 | 251.6 | 12.0 | 129.8 |
| 7³ uniform | 82.9 | 578.4 | 35.0 | 382.2 |

### Memory and correctness

All 1,407 measured plane calls matched an independent full sort bit for
bit. Every timed call and stage recorded zero Rust heap allocations.
Allocation counts cover the kernel or stage inside the counting allocator.
Input loading, preallocated buffers, oracle, batch storage and reporting
are outside timing. Caller scratch for Baseline and Library is 4N bytes.
The new fixed stack ring is another 4N bytes, in addition to F row slices,
K plane references and scalar state. At 5³ this is 500 bytes of keys and
400 bytes of row descriptors on a 64-bit target. These are storage sizes,
not a measurement of compiler stack frames or RSS. No retained images,
worker pool or state across output rows. Scratch for Keys, Pivot and Fixed
is 4N, Radix adds 64 bytes, Rolling and Neon use 8N and Sorted uses
4(3N + F) bytes.

The [Rust tests](../../crates/chunkprocessing/tests/median.rs) cover
independent planes, slabs, partial XY output, narrow domains, both
physical borders and exceptional encodings. Singleton axes, partial
regions and fragmented planes continue to use general selection. The
[Python test](../../bindings/python/test_native.py) checks total-order
bit patterns. The [.NET probe](../../bindings/dotnet/median.fsx) checks
guards and managed allocations for the three sizes.

## Reproduce

Apple M1, macOS arm64, rustc 1.100.1, optimization level 3, default CPU.
Use Python with NumPy and tifffile for [input generation](float_inputs.py)
(2.5.5 and 2026.12.12 here). It follows StackProcessing
`benchmarks/tools/generate_tiff_stack.py` with `(3x + 5y + 11z) % 256`.
Read the two TIFF examples locally. No example pixels are distributed.
Run from the root with a local copy of the baseline commit. Both rlibs
use the same settings with optional features off.

```sh
d=benchmarks/median
work=$(mktemp -d)
python -B "$d/float_inputs.py" "$work"
cargo test --manifest-path benchmarks/Cargo.toml --release --locked --bin cp-median-f32
git archive 4811834 crates/chunkprocessing/src | tar -xf - -C "$work"
rustc --edition=2021 -C opt-level=3 --crate-name baseline --crate-type rlib \
    "$work/crates/chunkprocessing/src/lib.rs" -o "$work/libbaseline.rlib"
rustc --edition=2021 -C opt-level=3 --crate-name chunkprocessing --crate-type rlib \
    crates/chunkprocessing/src/lib.rs -o "$work/libchunkprocessing.rlib"
rustc --edition=2021 -C opt-level=3 --cfg cp_baseline \
    --extern baseline="$work/libbaseline.rlib" \
    --extern chunkprocessing="$work/libchunkprocessing.rlib" \
    "$d/float.rs" -o "$work/compare"
"$work/compare" "$work" 128 > "$work/small.csv"
"$work/compare" "$work" 1024 Baseline Library > "$work/large.csv"
python -B "$d/float_summary.py" "$work/small.csv" "$work/large.csv"
```

For a current-only trial use `cargo run --manifest-path benchmarks/Cargo.toml
--release --locked --bin cp-median-f32 -- "$work" 128`. The explicit NEON
trial is compiled only on AArch64 targets with NEON. Other candidates and
production stay portable. To inspect the stored data, run
`python -B benchmarks/median/float_summary.py benchmarks/median/m1/float*.csv`.
