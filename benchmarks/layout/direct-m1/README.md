# Direct Rust measurements for ChunkProcessingReport

[Table 12](fft-resident.tex) and [Table 13](public.tex) are replacement
LaTeX fragments for the manuscript at a24be111. Only the Rust rows are
new. Preserve the earlier provenance for every other row, including the
prepared Python FFT. Table 8 still measures the .NET storage schedules.

## Reproduction and scope

Run `sh benchmarks/layout/study/m1.sh --direct-only` from the repository root.
See the [protocol](../study/external.md#direct-rust-supplement) and
[runner instructions](../study/README.md). This run took about 70 seconds
on 29 December 2026 on an Apple M1 with 16 GiB, macOS 26.7.4, rustc 1.100.1,
release optimisation, default CPU target and one computational worker.
All nine power checks recorded AC and Low Power Mode off. The host recorded
swap-ins and page-outs during the campaign, with zero swap-outs during
measured launches. These system counters cannot identify the responsible
process. The host probe warned about hw.cpufamily but confirmed the M1,
core count and memory.

The working tree was dirty at 4c4e9b2d0be049404e789f7aadb779fa75a330b1.
The captured development source fingerprint was 532ea988e811143d.
The local archive is `target/manuscript/20261229T081826686768Z-measurement.zip`
with SHA-256 `e6cbd35c321fec38b4f6ae1bd31956e60fd887f2259985d3f33b9422b4478c52`.
It includes the original table fragments, source, binary hashes, launch order,
raw observations including warm-ups, checks and power logs. An independent
extraction reproduced the summaries and both fragments byte for byte.

## Methods and conclusions to update

- **Resident real FFT**. Use the `rust` rows in [fft-resident.csv](fft-resident.csv).
  Both directions build and dispose of a fresh plan in every timed call.
  The timer includes internal allocation and the inverse copy that preserves
  the packed spectrum. It excludes caller output allocation, fixture I/O and
  verification. The forward transform is unscaled and the inverse divides by
  the voxel count. The separately timed `prepared` control reuses plans and
  workspace. Differences include allocation and copying, so they cannot isolate
  planning cost. The launch ranges overlap for both directions at both sizes.
  See [per-process times](fft-processes.csv).
- Three fresh launches per path and size retained the last three of four
  pairs. All 48 reconstructions passed. The largest relative L2 errors were
  1.93e-7 or less forward and 2.98e-7 or less inverse, against a 2e-5 limit.
  Both sizes' input and final packed spectrum SHA-256 digests matched the
  archived Python rows in the report's fft-itk-supplement.zip.
- The direct Rust peak RSS was 259.4 and 2054.3 MiB, about 5 MiB below the
  earlier ITK medians at both sizes. Describe these as close. Replace the
  claim that ITK had the lowest measured peak and retire the exploratory
  direct-Rust memory diagnostic. SciPy retains the lowest forward median
  and prepared ChunkProcessing Python the lowest inverse median at both sizes.
  The older Python values and direct Rust values include different setup
  work and come from different campaigns. Their difference cannot measure
  wrapper overhead.
- **Small volumes**. Add the direct Rust row from [direct-volume.csv](direct-volume.csv).
  The column pairs are ramp and uniform in that order. The units are ms
  for median and labelling, µs for thresholding. Three launches per group
  retained six of seven calls per case. The new row uses the same eight
  hashed fixtures as the bindings. All 126 outputs matched exactly.
  See [per-process times](direct-processes.csv) for the shared process
  peaks. The existing 0.41% median spread describes the three binding
  routes only. Keep the new Rust comparison separate from this statistic.
- Add the [18 launches](direct-checks.csv) as a distinct supplement in
  the methods and verification counts. Existing four-case aggregates and
  the streaming FFT results are unaffected.
