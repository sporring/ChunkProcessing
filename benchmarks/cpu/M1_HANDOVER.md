# M1 handover for the 512-point portable FFT

**Coordinator update.** EPYC and Intel replication is complete. The
[joint CPU review](CPU_REVIEW.md) records the switch to eight signals at
512 on x86-64 only. The global diff proposed in the original handover
below would regress the M1 portable path.

## Original Windows handover

**Decision pending Linux EPYC replication.** Keep the current default while
collecting evidence. The Windows investigation added benchmark files only.
Leave public interfaces, bindings, dispatch, Apple NEON and all other
CPU-specific implementations unchanged.

## What Windows established

On the Ryzen 7 4800HS at `d516d7a`, eight signals beat the default 16 in
all 64 paired process medians at length 512 across four widths, two layouts
and both directions. At width 4,099, dense forward fell from 15.34 to
7.34 ms and separate planes from 15.42 to 8.07 ms. Active scratch fell
from 68 to 36 KiB, including 4 KiB queried from RustFFT in both directions.
The benchmark reserved 68 KiB for matched addresses.

Dense forward transfer alone fell from 12.78 to 4.75 ms. Pre-gathered FFT
time stayed near 4.2 ms. Cache conflicts at a 4,096-byte staging stride
remain a hypothesis. Four signals regressed at dense width 2,048. Eight
slowed separate planes at length 256. At 1,024 the default is already eight.
The 3D result uses a composed XY plus Z benchmark. Verify the public plan
separately before drawing end-to-end conclusions.

See the [Windows report and raw data](https://github.com/sporring/ChunkProcessing/blob/084a587/benchmarks/results/cpu/windows-4800hs-groups-d516d7a/20261228T151119Z/README.md)
and [original experiment](WINDOWS_HANDOVER.md). All 8,928 timed calls
reported zero allocations and no bit differences against their controls.

## Next steps

1. On Linux EPYC 7643, repeat the fixed-length comparison **before**
   changing the default. Use [z_groups.rs](z_groups.rs) unchanged. The
   [Python runner](z_groups.py) currently requires Windows PowerShell,
   checks AC power and labels results as Windows. Adapt only that host
   setup and output label in a benchmark copy for Linux. Record the CPU,
   governor, affinity and quotas. Keep locked shipping dependencies,
   four launches, rotated order, matched buffers and the full controls.
   The standard sweep alone cannot compare forced groups at fixed length.
2. Compare paired default/eight ratios and ranges by direction and layout
   at widths 2,047, 2,048, 2,049 and 4,099. Check transfer and FFT controls,
   actual scratch, lengths 256 and 1,024 and the real 512 × 512 × 16 case.
   If EPYC regresses or results are inconclusive, retain the default and
   report the affected cases. Avoid adding a CPU branch.
3. If replication supports eight, the candidate in
   [portable.rs](../../crates/chunkprocessing-fft/src/portable.rs) is a
   single upper-bound edit in `group`, plus correcting its tuning comment.

   ```diff
   -    if width >= 16 && (16..=512).contains(&len) {
   +    if width >= 16 && (16..512).contains(&len) {
   ```

   Only length 512 at widths ≥16 changes. The existing eight-signal branch,
   tail handling and [Axis::work_len](../../crates/chunkprocessing-fft/src/lib.rs)
   already share the selector. Do not hard-code scratch bytes. This affects
   every portable strided use of that length, including Y and Z. Check exact
   and undersized workspace, widths 15/16/17 and lengths 511/512/513.
4. On M1 run the same [public-plan sweep](README.md#fft-protocol) on the
   baseline and candidate, keeping separate timestamped results. Run the
   tests on the candidate from the repository root.

   ```sh
   bash benchmarks/cpu/macos.sh --fft-only --sweep --store m1
   cargo test --workspace --locked
   ```

   Compare each profile against its own baseline. The portable profile
   exercises RustFFT. The shipping M1 path should still select NEON for
   256 and 512 with unchanged workspace and output. Repeat the public
   sweep on Windows and Linux to confirm the actual plan. Require finite
   relative L2 below `2e-5`, zero timed allocations and repeatable results.
   Investigate any bit change against the same host and profile, including
   tails, before adopting the candidate. Keep earlier measurements intact.
