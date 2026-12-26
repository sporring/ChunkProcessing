# Rust speed and memory review

Reviewed ChunkProcessing `9ed4677` on 26 December 2026 using
[Nicholas Nethercote and contributors’ Rust Performance Book](https://nnethercote.github.io/perf-book/title-page.html).
The source review used small correctness and layout checks. Follow-up
measurements cover [non-flat morphology](../benchmarks/WIDE_MORPHOLOGY.md#row-cache-comparison),
[packed morphology](../benchmarks/packed/README.md#resident-padding-checks),
[Zarr reads](../benchmarks/zarr/REUSE.md) and
[point matching and sparse filters](../benchmarks/PERF45.md).
Other counts describe the reviewed loop structure or storage payloads.

## What to try first

| Priority | Candidate | Expected effect | Constraint |
|---|---|---|---|
| 1 | Sparse non-flat morphology cache (implemented) | Removed quadratic row rebuilding in the regression case, timing depends on the footprint | Keep the same caller scratch and exact votes |
| 2 | Resident packed morphology (implemented) | Removed repeated checks of partial input words | Check every external borrow, including independent plane calls |
| 3 | Zarr volume read buffer reuse (implemented) | 87–97% fewer cumulative Rust allocation bytes in compressed volume trials | Retain at most one encoded frame per active read |
| 4 | Compact unequal matching records (implemented) | Saved one third of the pair table on the checked 64-bit target | Preserve Float64 distances, ordering and large input coverage |
| 5 | Sparse rank filters (implemented) | Smaller row tables and vectorized mixed-output extrema | Keep sparse, mixed-output and exceptional-value semantics |

### 1. Sparse non-flat opening and closing

At `9ed4677` the second pass processed 64 output pixels at a time.
A miss rebuilt an entire intermediate row. The original slot was `(y * planes + z) % slots` for the small coordinates below.
With two active votes on the same Z plane at Y offsets −1 and +1, the
[layout](../crates/chunkprocessing/src/array_filters.rs#L169) gives
`planes = 1` and [two row slots](../crates/chunkprocessing/src/array_filters/extended.rs#L279).
The two desired rows always have the same parity in the interior. Each
evicted the other before the next block. Both rows would fit.

The table models one interior output row starting with a cold cache.
Each of the two votes misses on every block. The third column is the
number of intermediate pixel values rebuilt, before counting the votes
needed to produce each value.

| Width | Complete row builds | Intermediate pixels rebuilt | Pixels for two rows built once |
|---:|---:|---:|---:|
| 64 | 2 | 128 | 128 |
| 65 | 4 | 260 | 130 |
| 257 | 10 | 2,570 | 514 |
| 1,024 | 32 | 32,768 | 2,048 |
| 4,096 | 128 | 524,288 | 8,192 |

The formula is `2 × ceil(W/64) × W`. This is a work count, with no
assumption about how much time other stages consume. The issue concerns
the structured two-pass filter. The StackProcessing packed line kernels
and the separable rectangle path use different algorithms.

The following untimed check passed at all five widths with the local
Python binding. The oracle computes erosion and reversed dilation with
independent nearest-edge indexing. The original row counts come from a separate
model of the slot formula, without instrumenting the consumer's binary.

```python
import numpy as np
import chunkprocessing as cp

heights = np.array([[[1], [0], [3]]], dtype=np.int16)
plan = cp.grey_plan("opening", "u1", structure=heights, footprint=heights != 0,
                    mode="nearest", arithmetic="wide")
prev = np.maximum(np.arange(7) - 1, 0)
nxt = np.minimum(np.arange(7) + 1, 6)
for width in (64, 65, 257, 1024, 4096):
    x = (np.arange(14 * width).reshape(2, 7, width) * 7 % 200 + 10).astype(np.uint8)
    out = np.empty_like(x)
    plan.apply_into(x, out)
    a = x.astype(np.int64)
    e = np.minimum(a[:, prev] - 1, a[:, nxt] - 3)
    np.testing.assert_array_equal(out, np.maximum(e[:, nxt] + 1, e[:, prev] + 3))
```

**Implemented follow-up.** The [row cache](../crates/chunkprocessing/src/array_filters/extended.rs#L422)
now keeps each physical row in its slot until all X blocks of the output
row have used it. Colliding keys probe forward to an available slot.
Multiple votes can read the same row with different X shifts. When the
footprint touches all physical rows and the scratch limit leaves one
out, only the two most recent 64-sample blocks of that extra row are retained.
The caller's scratch query is unchanged. The cache uses two machine words
per slot and two additional fixed blocks of 64 Float64 or Int64 values
(1 KiB of local payload). No new heap allocation or API is required.

For the entire 2 × 7 × W opening above, the [Rust regression](../crates/chunkprocessing/tests/unit/structured.rs)
counts first-pass pixels in the actual kernel. Divide by W to count
complete rows in this case. Run
`cargo test --locked -p chunkprocessing --lib sparse_rows_do_not_evict -- --nocapture`.

| Width | Original full-row builds (model) | Updated full-row builds (counter) |
|---:|---:|---:|
| 64 | 28 | 26 |
| 65 | 48 | 26 |
| 257 | 108 | 26 |
| 1,024 | 328 | 26 |
| 4,096 | 1,288 | 26 |

The original regression failed at width 65 with 48 builds, agreeing
with the model. The checked bound is 28 builds to allow future
replacement policies. Two rows were reused across output rows in this
run. The [binding tests](../bindings/python/test_wide_morphology.py)
also exercise all five border modes and the one-row scratch limit.
The [paired release measurements](../benchmarks/WIDE_MORPHOLOGY.md#row-cache-comparison)
found a second collision between shifted blocks in the one-block
fallback. Keeping two blocks corrected that regression. The largest
ordinary-volume gain was for a full 3³ support on two planes. Adjacent
Float32 votes without collisions still cost about 6–7% more.

### 2. Check padding once within a resident packed call

At `ceaf0e2` the [resident entry point](../crates/chunkprocessing/src/binary_morphology.rs#L431)
checked every partial input row before writing. Each [plane pass](../crates/chunkprocessing/src/binary_morphology.rs#L300)
then checked every required plane again. For a 32 × 257 × 1025 opening
at radius 3 followed by closing at radius 5, the 40 passes require
2,272 input plane visits after clipping. Sum `line.input_range(32, z).len()`
over each line and output Z. Multiplying by 257 yields 583,904 redundant
tail inspections in addition to the 16,448 required at the two entries.

The [updated implementation](../spec/operations/binary-images.md#padding-validation-lifetime)
uses the same private word loop for both paths. Only the resident caller
can skip the repeated inspections. It owns exclusive access to the
intermediates, and every produced row has [zero high bits](../crates/chunkprocessing/src/binary.rs#L236).
No address or validation state is retained. The [counter tests](../crates/chunkprocessing/tests/unit/packed_padding.rs)
also check the last input row after mutation. A width divisible by 64
requires no padding checks in either version.

[Paired M1 measurements](../benchmarks/packed/README.md#resident-padding-checks)
gave 1.18× and 1.38× for resident Rust at widths 1023 and 1025.
Independent streamed calls still validate every required plane. The
[previous streamed comparison](../benchmarks/packed/README.md#checked-library-measurements)
does not isolate validation costs. The book's [bounds check guidance](https://nnethercote.github.io/perf-book/bounds-checks.html)
remains relevant to indexing inside the word loop. Preserve safe Rust.

### 3. Reuse storage locally

[Zarr volume traversal](../zarr/src/volume.rs) now reuses an encoded
buffer across direct and copied chunks alongside its optional decoded
scratch. The [reader](../zarr/src/lib.rs) checks the frame length before
fallible growth and decodes only the exact prefix read. Each new largest
frame replaces the old allocation. The buffer drops on return, including
failure. Independent block calls stay stateless.

The [M1 experiment](../benchmarks/zarr/REUSE.md) compared 20 layout and
codec combinations with `ceaf0e2`. For packed 32 KiB Zstd chunks, Rust
requests fell from 4,817,938 to 123,552 cumulative bytes per 8 MiB read.
Peak live requests grew by 179 bytes. Timings varied in both directions.
Raw and block controls showed unchanged allocation counts and bytes.
See [Heap Allocations](https://nnethercote.github.io/perf-book/heap-allocations.html).

[TIFF writing](../tiff/src/writer.rs#L209) already borrows native raw
strips and reuses Deflate and swap buffers within a page. For multi-page
files, evaluate reuse across pages within the same writer only if codec
setup appears in profiles. Require independent Deflate streams, bounded
retention, failure cleanup and unchanged durability. Single-page files
cannot benefit from cross-page reuse.

### 4. Reduce the size of frequently repeated records

The book's [Type Sizes](https://nnethercote.github.io/perf-book/type-sizes.html)
chapter is particularly relevant to [unequal point-set matching](../crates/chunkprocessing/src/registration.rs#L47).
The checked pair count bounds the row-major index `i*m+j`. Store this
index alongside the Float64 distance and sort by distance then index.
This preserves the original lexicographic ties. Division and remainder
on replay recover both indices without narrowing either dimension.
On the M1, records shrank from 24 to 16 bytes. At 4,000 × 5,000 pairs,
this would save 152.59 MiB of payload. The algorithm still uses O(nm)
storage. The Hungarian path for equal sizes is unchanged.

[Measured scores](../benchmarks/PERF45.md) matched bit for bit. For
1,024 × 1,281 points the median paired speedup was 1.41× including
index decoding. Median peak process RSS fell from 31.70 to 21.67 MiB.

### 5. Sparse filter metadata and inner loops

[Flat sparse neighborhoods](../crates/chunkprocessing/src/array_filters.rs)
now use one machine word per compound cache tag. The sentinel usize::MAX
exceeds every valid zero-based row index. Structured morphology still
needs the second word to track which output row is using the slot.

Sparse medians borrow one slice per vote (16 bytes on the M1, previously
24). Adjacent votes sharing Z and Y resolve the row together. Shift slices
once for the common X interior. Preserve offset order and multiplicity,
including the first propagated NaN. A one-word row-offset variant also
passed correctness but slowed the Float32 line case on wider rows.

Mixed-output sparse extrema resolve source rows per block of up to
128 X positions. Reduce in source precision and convert each winner
once. The [assembly and benchmark comparison](../benchmarks/PERF45.md)
showed vector integer extrema in the M1 build. The separate same-type
row loop avoids a measured regression when sharing the block loop.
The [machine code guidance](https://nnethercote.github.io/perf-book/machine-code.html)
applies independently to each compiler and processor.

## Build and verification policy

The root and benchmark Cargo manifests are separate workspaces.
For a release experiment, use separate target directories and vary
`CARGO_PROFILE_RELEASE_LTO=thin` and
`CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1` independently, then together.
Apply the same settings to each matching binary and its benchmark.
Measure installed library size, build peak memory and runtime on the
actual consumer workloads. Check the [build options](https://nnethercote.github.io/perf-book/build-configuration.html)
and [inlining guidance](https://nnethercote.github.io/perf-book/inlining.html)
before adding per-function directives.

Keep portable targets for distributed packages and panic unwinding for
the [private ABI](../crates/chunkprocessing-ffi/src/lib.rs#L80). Keep
the existing host scheduler. No new allocator, unchecked indexing,
global scratch cache or extra worker pool is justified by this review.

Once the machine is idle, follow the [benchmark protocol](../benchmarks/README.md)
and [book's benchmarking guidance](https://nnethercote.github.io/perf-book/benchmarking.html).
Use a matched baseline, alternate order, separate warm-up, compare full
outputs before timing, and report paired ratios across fresh processes.
Measure allocation counts, cumulative allocated bytes, retained capacities,
live payload and peak RSS separately. Recheck the winning variant through
the relevant binding before changing a default.
