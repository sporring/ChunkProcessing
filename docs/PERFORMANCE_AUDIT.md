# Rust speed and memory review

Reviewed ChunkProcessing `9ed4677` on 26 December 2026 using
[Nicholas Nethercote and contributors’ Rust Performance Book](https://nnethercote.github.io/perf-book/title-page.html).
The source review used small correctness and layout checks. The
[follow-up measurements](../benchmarks/WIDE_MORPHOLOGY.md#row-cache-comparison)
cover the first item only. Other counts describe the reviewed loop
structure or storage payloads.

## What to try first

| Priority | Candidate | Expected effect | Constraint |
|---|---|---|---|
| 1 | Sparse non-flat morphology cache (implemented) | Removed quadratic row rebuilding in the regression case, timing depends on the footprint | Keep the same caller scratch and exact votes |
| 2 | Reuse the padding invariant within resident packed morphology | Remove redundant partial-word reads | Check every external borrow, including independent plane calls |
| 3 | Reuse the encoded Zarr read buffer within a volume transfer | Reduce allocation churn across compressed chunks | Cap retained capacity and preserve parallel safety |
| 4 | Shrink unequal point-set matching records | Save one third of the pair table on the checked 64-bit target | Preserve Float64 distances, ordering and large input coverage |
| 5 | Reduce sparse filter metadata and move invariant work out of inner loops | Lower allocation and coordinate calculation costs | Keep sparse, mixed-output and exceptional-value semantics |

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

[The resident entry point](../crates/chunkprocessing/src/binary_morphology.rs#L406)
checks every input tail before writing. Each
[plane pass](../crates/chunkprocessing/src/binary_morphology.rs#L288)
then checks every required plane again. Every produced row already has
[zero high bits](../crates/chunkprocessing/src/binary.rs#L234). A width
divisible by 64 skips the tail scan.

For the existing 32 × 257 × 1025 opening-3 and closing-5 case, the 40
passes use 2,272 input plane visits after clipping. This is 583,904
row-tail checks in the plane calls, plus 16,448 for the two resident
entry checks. To reproduce the count, sum `line.input_range(32, z).len()`
over each line in both plans and every output Z, then multiply by 257.

**Experiment.** Factor the word loop into a private safe function used after
validation. Check all source padding once at each resident entry, then use
the invariant for exclusive intermediates that the same call just wrote.
Keep checks on the public streamed path. An owner may mutate a plane
between calls. Never cache validity by address. Keep poisoning, malformed
padding, alias, missing support and maximum-coordinate tests. Measure
widths 1023, 1024 and 1025 separately.

The [previous comparison](../benchmarks/packed/README.md#checked-library-measurements)
measured the streamed path. Its partial-word difference cannot be attributed
to this check alone. The proposed resident change would leave those timings
unaffected. Use the book's [bounds check guidance](https://nnethercote.github.io/perf-book/bounds-checks.html)
to inspect indexing inside the word loop separately. Preserve the safe Rust path.

### 3. Reuse storage locally

[Zarr volume traversal](../zarr/src/volume.rs#L80) already reuses one
decoded chunk when the caller's region is strided or clipped. The
[compressed read path](../zarr/src/lib.rs#L212) allocates a fresh
zero-initialized `Vec` for each present encoded chunk. A transfer with N
such reads requests N buffers even when the sizes are identical. Raw
chunks already read directly, and missing chunks use the fill value.

**Experiment.** Pass a private reusable encoded `Vec` from the volume loop.
Grow fallibly, keep its initialized length at the high-water mark and
read and decode only the active prefix. Enforce the encoded length bound
before growing. Include retained capacity and possible growth peaks in
the budget. A single unusually large chunk can increase memory retention.
Keep independent chunk calls stateless. Test alternating long and short
frames, short reads, corrupt input, missing chunks, raw controls and
both codecs. Track cumulative allocation bytes separately from peak
capacity. Reuse may help throughput while leaving peak memory unchanged.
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
Each pair currently holds a Float64 distance and two `usize` indices.
Compile-time size assertions with rustc 1.100.1 on aarch64-apple-darwin
gave 24 bytes for that tuple and 16 bytes with two `u32` indices.
At 4,000 × 5,000 pairs the element payload would fall from 457.76 to
305.18 MiB, saving 152.59 MiB. This excludes sorting, allocator overhead,
other buffers and process memory.

Use checked dimensions and retain a wide fallback. Another candidate is
one row-major `usize` index with the distance. For a fixed column count,
sorting by that index preserves the current lexicographic tie break.
Measure the extra division and remainder on replay. Keep the same
distance calculation, mass updates and exact score. The equal-size
Hungarian path and the existing reuse across registration iterations
should stay separate. This still scales as the product of the point counts.

### 5. Sparse filter metadata and inner loops

* The [flat](../crates/chunkprocessing/src/array_filters.rs#L221) and
  [structured](../crates/chunkprocessing/src/array_filters/extended.rs#L424)
  caches allocate tags once per application. On the checked target
  `Option<usize>` occupied 16 bytes and `Option<NonZeroUsize>` occupied 8.
  This reduction now applies only to the flat cache. Structured slots
  use the second word to track which output row is using the slot.
  A one-based key fits because the row index is below the checked row
  count. Only pursue this where the metadata is material. A two-slot
  table saves just 16 bytes.
* [Sparse median](../crates/chunkprocessing/src/array_filters.rs#L389)
  allocates one row descriptor per active vote once per call. A descriptor
  with an optional UInt16 slice and i64 offset occupied 24 bytes here.
  Prefer grouping shared rows and testing a contiguous interior where X
  shifts need no boundary mapping. Keep exact vote multiplicity and
  ordering. Do not trade this table for a large fixed stack array.
* [Mixed-output sparse extrema](../crates/chunkprocessing/src/array_filters.rs#L334)
  resolve Z and Y for every X and vote. Compare a bounded block of
  source-precision extrema with pre-resolved rows, converting only at
  the final write. Check all boundary modes, signed zero, NaN and wide
  integer ordering. Inspect [machine code](https://nnethercote.github.io/perf-book/machine-code.html)
  before assuming a source-level branch survives optimization.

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
