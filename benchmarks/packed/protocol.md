# Packed morphology experiment

Compare the existing UInt8 kernels with a benchmark-only Rust implementation
of the [binary line contract](../../spec/operations/binary-morphology.md).
Use the same ordered plan, signed directions, even anchors and zero exterior
at each pass. Restrict radii to 1, 2, 3 and 5. The public byte representation
and both consumers remain unchanged.

Each independently borrowed XY plane has H rows of ceil(W/64) native u64
words. Bit (x mod 64) in word (x div 64) holds foreground. Unused high bits
are zero on entry and every store. No carry between rows. Destination planes
are caller-owned. No temporary image, heap allocation in execution, worker
pool or retained pointer. The driver owns a bounded ring for each edge,
sized to the consuming line's Z reach, and requests planes in increasing Z.
Only the benchmark fixtures and output verification may scale with depth.

1. For each pass compare every decoded voxel with the shipping byte kernel.
   Test singletons, both sides of word boundaries, uneven widths through
   1025, independent Z planes, clipped physical edges and guard words.
   Test threshold equality, partial-word masks and global output order.
2. Compare complete dilation, erosion, opening and closing. Measure both
   byte input/output with conversion only at chain ends and UInt16 threshold
   directly into each representation with byte output. Separately time
   already packed input and output to isolate conversion costs. Compare
   these against a byte baseline with no unnecessary copies. Require
   identical output including the last plane after every timed batch.
3. Compare one worker with preallocated, reused buffers. Record warm-up
   separately, rotate order and use medians of process medians. Check
   allocations, actual scratch capacities, input and output sizes and
   the effect of row padding. Include a depth sweep with fixed XY and plan.
   Report streaming payload bounds separately from fixture storage. Keep
   slowdowns and determine whether an experiment in StackProcessing is
   justified on both time and memory grounds.

After the initial direct threshold experiment, include a sixth route to
test whether the optimized byte threshold recovers short-chain throughput.
Threshold up to 1024 adjacent UInt16 pixels within each row into a fixed
1024-byte local buffer and immediately encode that block. Charge the full
buffer to its scratch and streaming budgets. Test both sides of the block
boundary. Use six measured rounds so each route occupies every position once.

For a separate peak RSS control, generate masks plane by plane and reuse a
single byte sink. Measure fresh child processes with wait4 for 32 × 1024²
at dilation radius 1, opening radius 3 and closing radius 5. Generate
directly into the first byte ring slot or into one external byte plane
for conversion. Both have a single source plane. Collect and compare every
output byte in the parent. Exclude these runs from timings.

## Whole binary pipeline

Compare UInt16 ≥ 128, opening radius 3, closing radius 5 and foreground
count (unit voxel volume). Measure all 40 passes on the same independent
planes. Use canonical bytes throughout as the control, packed morphology
with byte exchanges at operation boundaries as a second control, and
blocked threshold plus retained packed words plus popcount as the candidate.
Count UInt64 exactly. Reuse a single byte buffer for the exchanges. Verify
every final pixel against the byte result outside the timer and every
timed count against that oracle. Require zero allocations during execution,
include one source plane and the final reduction buffer in the payload.
Record one warm-up, six rotated visits and five independent launches.
Exclude file I/O and physical spacing conversion. Use 32 planes at 256²,
1024² and 257 × 1025. Check singleton and partial words separately.

## Production comparison

Repeat the whole pipeline with a fourth route using BinaryViewMut
thresholding, BallPass::apply and BinaryView::count.
Keep the prototype route as the performance reference. Use the same
input and output checks and eight rotated measured rounds after verification
and warm-up. Check the packed budget against the prototype.

## Streamed pass overhead

Run from the root with a release build on one worker.

```sh
cargo build --manifest-path benchmarks/Cargo.toml --release --locked --bin cp-packed
benchmarks/target/release/cp-packed --passes > passes.csv
benchmarks/target/release/cp-packed --pipeline > pipeline.csv
```

The pass driver measures each directional radius-one dilation separately,
including construction of the borrowed input window and output view.
Axes 0, 1 and 2 correspond to +X, −Y and +Z in decomposition order.
Alternate byte and packed execution. Decode and compare every pixel
outside timing. Reject any timed allocation. Discard round zero, divide
batch nanoseconds by call count and take the median over the remaining
seven visits. Include partial packed rows and widths on either side of
the short-row byte optimization. For cross-build comparisons alternate
launch order and summarize paired ratios separately for each representation.
In the pipeline use the `bytes` and `library` rows for production paths.

## Resident padding checks

Compare matched release builds before and after the padding change.
Use the same 32 × 257 moving-block volume at widths 1023, 1024 and
1025. Include narrow rows (63, 64, 65) and a 1024² plane control.
Start packed, apply opening at radius 3 and closing at radius 5, and
retain packed results. Compare a resident chain and a separate control
using the checked public streamed passes. Verify complete results against
the canonical byte chain outside each timer. Reject any heap allocation
during application. Record first calls separately, rotate route order
and compare paired launch medians across five fresh processes per build.
Report caller workspace separately from fixture storage. No threshold,
count, I/O or host scheduling inside these timed calls.

For the Python binding use both matched libraries in the same process,
preallocate the same input, intermediate, output and scratch arrays, and
alternate build order. Check every opened and closed word against the
baseline and check the final count against the byte-derived reference.
Keep a warm-up and eight measured visits in each of five processes.
