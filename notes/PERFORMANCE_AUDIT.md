# Rust speed and memory review

Reviewed ChunkProcessing `9ed4677` on 26 December 2026 using
[Nicholas Nethercote and contributors’ Rust Performance Book](https://nnethercote.github.io/perf-book/title-page.html).
The source review used small correctness and layout checks. Follow-up
measurements cover [non-flat morphology](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/WIDE_MORPHOLOGY.md#row-cache-comparison),
[packed morphology](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/packed/README.md#resident-padding-checks),
[Zarr reads](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/zarr/REUSE.md) and
[point matching and sparse filters](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/PERF45.md).
Other counts describe the reviewed loop structure or storage payloads.

## M1 manuscript regression check, 27 December 2026

Compared two local development snapshots, `ffe7c84` with fingerprint
`30b437bdade69127` and `01a8ad7` with fingerprint `5a69eb6c6673877a`.
The latter targets v0.2.0. Both had uncommitted changes. The
[study command](../benchmarks/layout/study/README.md) used the default
Apple M1 compiler target, Rust 1.100.1, one worker and monitored AC power
with Low Power Mode off. The new .NET run disabled tiered compilation.
The comparison covers the changes between snapshots as a group.

All 385 new primary launches and 33 repeat records passed. There were
no primary swap-outs. Each percentage below compares the new time with
the old time for a single setting. The median column reports the median
of those changes across settings. The range describes variation across settings.

| Family | Settings | Median change | Range |
|---|---:|---:|---:|
| Complete convolution sweeps, including small controls | 56 | −0.06% | −3.87% to +4.00% |
| Resident operations over five layouts | 90 | −0.80% | −6.40% to +6.69% |
| Fixed-address slab counts | 48 | −0.18% | −2.23% to +5.35% |
| Exact Float32 median, library path | 6 | −0.43% | −1.06% to −0.15% |
| Resize and shear, production path | 24 | +0.19% | −2.80% to +1.94% |
| Public Python and .NET calls | 14 | −1.24% | −4.51% to +4.44% |

All timing increases above 5% had overlapping launch ranges. Overlap
alone cannot establish equivalence. In particular, the 512³ UInt16
threshold went from 7.47 to 8.34 ms on random input and from 8.46 to
7.54 ms on a ramp. A separate control compiled both Rust snapshots
together, alternated their calls on identical buffers and checked every
output byte. Seven processes per input each retained twelve of fifteen
visits per build. The median paired time changes were −0.2% on random
input and −2.2% on the ramp. The large slowdown did not reproduce.

Across 391 comparisons of scratch, pixel storage, allocation counts,
capacity and copies, two changed. Radius-one erosion now uses two
intermediate planes in the rolling schedule, down from three. The new
mask reflects the offsets and reverses the passes. All 16 changed
primary digests belong to this correction and match the new oracle.
The largest increase in median process RSS was 32 KiB.

The [report](../benchmarks/layout/study/README.md#reading-a-result)
omits 18 archived ITK, MATLAB and SciPy erosion launches with the old
support. The external median now covers two thresholds, dilation and
convolution per size. It cannot be compared directly to the previous
five-case median. The earlier AC data remain intact. The new campaign
archive has SHA-256
`92ad6ddc3d5de16c3a978aa5545c70499771aba58be8986767004f07721cc2fc`.

## Sparse morphology allocation follow-up

The v0.2.0 development kernels keep small metadata tables local. The
[allocation regression](../crates/chunkprocessing/tests/window_allocations.rs)
checks repeated calls with 7, 33, 125, 128, 129 and 130 votes. The
[shared helper](../crates/chunkprocessing/src/morphology/mod.rs) uses a
local array through 128 entries and one checked allocation above that
limit. The cutoff is a storage choice that covers 5³ votes. It has no
effect on the footprint, cache replacement policy or numeric results.

| Kernel | Entries | Bytes per entry on 64-bit targets |
|---|---|---:|
| Sparse median | Active votes, including repeats | 8 |
| Flat opening, closing and top hats | Cached planes or rows | 8 |
| Typed and wide non-flat compounds | Cached rows | 16 |

Budget up to 2 KiB of stack for the table in addition to the existing
kernel stack and caller-owned pixels. A wider footprint can still fit if
it needs few cache slots. Above the cutoff count the full table as a heap
request. The caller's typed pixel scratch cannot hold arbitrary
machine-word offsets or keys without changing its layout.

The other two allocation sites in morphology belong to
[`DistanceWorkspace::new`](../crates/chunkprocessing/src/morphology/distance.rs).
Reuse the field and line buffers across calls or lend both explicitly.
No additional allocation is needed in the signed distance passes.

### Timing check

Local arm64 macOS comparison of two development builds based on
`01a8ad7`, immediately before and after the metadata change. Both used
rustc 1.100.1 with `-O`, one worker, borrowed UInt16 inputs and reused
pixel scratch. Each process alternated the two kernels for 13 paired
visits, checked all outputs for equality and discarded two warm-ups.
These are medians of five process medians, in microseconds per call.
All rows use a seven-vote cross with reflected borders. Non-flat
heights cycle through −2 to 2 in ZYX footprint order.

| Rust operation | 4 × 64 × 129 before | After | 8 × 64 × 512 before | After |
|---|---:|---:|---:|---:|
| Sparse median | 988.0 | 914.1 | 5714.5 | 5223.5 |
| Flat opening | 40.4 | 40.3 | 208.5 | 205.8 |
| Non-flat opening, typed | 455.9 | 422.6 | 3094.4 | 2815.0 |
| Non-flat opening, wide | 452.1 | 439.7 | 3006.6 | 2952.2 |

The change removes one heap request per call in these cases. Timing
also depends on compiler inlining and code layout. These observations
do not establish a general speedup or a reduction in peak RSS.
For the sparse median, a single checked addition before the loop verifies
that even the exterior sentinel plus the largest X index fits in a machine
word. This avoids a saturating addition per vote. Each lookup still checks
the source bounds and supplies the configured exterior value when absent.
For seven votes the same interior loop also receives fixed-length slices
so the compiler can unroll the gather. The count alone selects this case.
It works for arbitrary displacements and preserves duplicate votes.

### Python sparse filter check

The same M1 builds were compared separately through the Python
[filter driver](../benchmarks/perf45.py) in five paired launches with
alternating build order, one warm-up and six measured calls per case.
Outputs matched byte for byte. The table gives median paired changes in
elapsed time. Positive values indicate more time.

| Filter | 4 × 64 × 129 | 8 × 64 × 512 |
|---|---:|---:|
| Seven-vote cross median, UInt16 to UInt16 | +2.5% | +1.3% |
| 33-vote ball median, UInt16 to Float32 | −4.5% | −4.9% |
| Float32 line median | −1.2% | −1.4% |
| Flat cross opening | −0.7% | −1.3% |
| Typed non-flat opening | −3.3% | −3.2% |
| Wide non-flat opening | −0.5% | −0.8% |

For the seven-vote case the paired changes ranged from −0.9% to +2.9%
and from +1.2% to +1.9%, respectively. On the larger array the medians
were 10.835 and 10.978 ms. The direct Rust gain above did not carry over
to this Python case. The manuscript's cubic median uses a different path.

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
[layout](../crates/chunkprocessing/src/morphology/neighborhood.rs) gives
`planes = 1` and [two row slots](../crates/chunkprocessing/src/morphology/structured.rs).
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
    np.testing.assert_array_equal(out, np.maximum(e[:, nxt] + 1, e[:, prev] + 3))  # True
```

**Implemented follow-up.** The [row cache](../crates/chunkprocessing/src/morphology/structured.rs)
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
The [paired release measurements](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/WIDE_MORPHOLOGY.md#row-cache-comparison)
found a second collision between shifted blocks in the one-block
fallback. Keeping two blocks corrected that regression. The largest
ordinary-volume gain was for a full 3³ support on two planes. Adjacent
Float32 votes without collisions still cost about 6–7% more.

### 2. Check padding once within a resident packed call

At `ceaf0e2` the [resident entry point](../crates/chunkprocessing/src/morphology/ball.rs)
checked every partial input row before writing. Each [plane pass](../crates/chunkprocessing/src/morphology/ball.rs)
then checked every required plane again. For a 32 × 257 × 1025 opening
at radius 3 followed by closing at radius 5, the 40 passes require
2,272 input plane visits after clipping. Sum `line.input_range(32, z).len()`
over each line and output Z. Multiplying by 257 yields 583,904 redundant
tail inspections in addition to the 16,448 required at the two entries.

The [updated implementation](../spec/operations/binary-images.md#padding-validation-lifetime)
uses the same private word loop for both paths. Only the resident caller
can skip the repeated inspections. It owns exclusive access to the
intermediates, and every produced row has [zero high bits](../crates/chunkprocessing/src/types/binary.rs#L236).
No address or validation state is retained. The [counter tests](../crates/chunkprocessing/tests/unit/packed_padding.rs)
also check the last input row after mutation. A width divisible by 64
requires no padding checks in either version.

[Paired M1 measurements](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/packed/README.md#resident-padding-checks)
gave 1.18× and 1.38× for resident Rust at widths 1023 and 1025.
Independent streamed calls still validate every required plane. The
[previous streamed comparison](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/packed/README.md#checked-library-measurements)
does not isolate validation costs. The book's [bounds check guidance](https://nnethercote.github.io/perf-book/bounds-checks.html)
remains relevant to indexing inside the word loop. Preserve safe Rust.

### 3. Reuse storage locally

[Zarr volume traversal](../zarr/src/volume.rs) now reuses an encoded
buffer across direct and copied chunks alongside its optional decoded
scratch. The [reader](../zarr/src/lib.rs) checks the frame length before
fallible growth and decodes only the exact prefix read. Each new largest
frame replaces the old allocation. The buffer drops on return, including
failure. Independent block calls stay stateless.

The [M1 experiment](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/zarr/REUSE.md) compared 20 layout and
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
chapter is particularly relevant to [unequal point-set matching](../crates/chunkprocessing/src/registration/mod.rs#L47).
The checked pair count bounds the row-major index `i*m+j`. Store this
index alongside the Float64 distance and sort by distance then index.
This preserves the original lexicographic ties. Division and remainder
on replay recover both indices without narrowing either dimension.
On the M1, records shrank from 24 to 16 bytes. At 4,000 × 5,000 pairs,
this would save 152.59 MiB of payload. The algorithm still uses O(nm)
storage. The Hungarian path for equal sizes is unchanged.

[Measured scores](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/PERF45.md) matched bit for bit. For
1,024 × 1,281 points the median paired speedup was 1.41× including
index decoding. Median peak process RSS fell from 31.70 to 21.67 MiB.

### 5. Sparse filter metadata and inner loops

[Flat sparse neighborhoods](../crates/chunkprocessing/src/morphology/neighborhood.rs)
now use one machine word per compound cache tag. The sentinel usize::MAX
exceeds every valid zero-based row index. Structured morphology still
needs the second word to track which output row is using the slot.

Sparse medians share a single packed input. Each vote now needs only
the start offset of its row (8 bytes on the M1), with the exclusive end
of the input denoting a constant exterior row. Adjacent votes sharing
Z and Y resolve the row together. Shift offsets once for the common X
interior. Preserve order and multiplicity including the first propagated
NaN. The earlier [sparse filter benchmark](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/PERF45.md)
used one borrowed slice per vote. Check the Float32 line case on wider
rows when changing this representation.

Mixed-output sparse extrema resolve source rows per block of up to
128 X positions. Reduce in source precision and convert each winner
once. The [assembly and benchmark comparison](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/PERF45.md)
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
