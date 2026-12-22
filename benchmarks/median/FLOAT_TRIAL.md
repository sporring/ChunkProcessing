# Exact Float32 cubic median experiment

Baseline at 4811834 is `filters::median_plane_into::<f32>` on independently
allocated planes. Follow the [median contract](../../spec/operations/median.md).
For true cubes of side 3, 5 and 7 compare fixed-size gather and total-order
selection, reversible unsigned keys with integer partition, SIMD partition,
MSD radix selection, sliding unsorted faces and reuse of sorted groups.
Use one synchronous worker, caller-owned output and scratch bounded by
support size. No heap requests during application and no image intermediates.

## Acceptance before timing

Compare every output bit against an independent full sort with `total_cmp`,
including repeated samples, signed zeros, infinities, subnormals and both
signs and payloads of NaNs. Check dirty scratch, guards, tails, physical
edges on all axes and independent plane allocations. The timed plane API
has positive-zero exterior. Keep existing fallback for singleton axes,
other radii, layouts and unsupported targets. Test reflected borders and
partition independence before enabling a specialization in the library.

Run seven passes with rotated order, retaining the first and warm-up
separately. Report the median of the final five. Include the StackProcessing
Float32 ramp, uniform random, normal, smooth and low-cardinality data
and two scientific images. Time full calls and measure gathering and
destructive selection separately on bounded batches of actual neighborhoods.
Use a wider 1024 × 1024 plane to check promising candidates. Require a
repeatable improvement (target at least 15% on both large ramp and uniform,
with no material regression on the other distributions), bitwise agreement
and bounded memory before considering a production change. Keep unsafe
target experiments in the benchmark. No conclusions about end-to-end
pipeline time or unmeasured CPUs from a single host.
