# Windows agent request — isolate the Ryzen 512-point FFT slowdown

Please run a focused experiment on the Windows Ryzen 7 4800HS. Determine
whether gathering fewer signals at a time improves the **512-point
complex Z transform** while reducing scratch. Keep this pass confined to
benchmarks. Leave production kernels, CPU dispatch, bindings, the M1
specialization and neighbouring repositories unchanged. Preserve earlier
measurements. Do not commit, push or publish.

## What we observed

The [Windows sweep at fbcd91e](https://github.com/sporring/ChunkProcessing/blob/084a587/benchmarks/results/cpu/windows-4800hs-fbcd91e/20261228T144050760169Z/summary.csv)
used 4,099 independent signals. These are single-worker shipping-build
medians in milliseconds, forward / normalized inverse.

| Transform length | Dense (ms) | Separate planes (ms) | Scratch |
|---:|---:|---:|---:|
| 256 | 2.99 / 2.99 | 2.99 / 3.03 | 34 KiB |
| 512 | 15.36 / 15.43 | 15.69 / 15.71 | 68 KiB |
| 1,024 | 15.36 / 15.23 | 17.88 / 17.87 | 72 KiB |

The dense 512 case costs about twice as much per sample as 1,024.
Linux EPYC shows the same pattern. Changing compiler targeting and FMA
settings did little. The [portable transfer loop](../../crates/chunkprocessing-fft/src/portable.rs)
gathers 16 signals at 512 and eight at 1,024. At 512 the work-buffer
accesses for adjacent signals are 4,096 bytes apart. Cache conflicts are
one hypothesis. The original sweep also changes the FFT length and plan.
We need a comparison at fixed length.

## Experiment

1. Read the repository instructions and [CPU protocol](README.md#fft-protocol).
   Start on AC power, record the Windows power plan, CPU, Git revision,
   dirty state, Rust version, build flags and RustFFT version. Reuse the
   archived sweep. For an optional public-plan check from the repository
   root in PowerShell, run

   ```powershell
   ./benchmarks/cpu/windows.ps1 --fft-only --sweep --store 4800hs
   ```

   This command exercises the existing defaults. The fixed-group
   comparison below needs a benchmark-only driver.

2. Use the shipping compiler target, locked dependencies and one worker.
   Reuse the deterministic inputs and oracle in [fft.rs](fft.rs).
   [groups.rs](../fft/groups.rs) illustrates matched addresses but imports
   Apple NEON. For Windows use only the portable RustFFT path. Include
   the existing portable module in the benchmark and call its
   `transfer::<G, _>` for complete groups. Follow `gather` for the
   remaining 8, 4 and 1 signal groups as applicable. Never pass a
   partial group to `transfer`.

3. Begin with **length 512, width 4,099**. Compare the unmodified
   `gather` default with forced group sizes 4, 8 and 16 in the same
   process. Reuse the same RustFFT plan per direction, input and output
   addresses and scratch base. Give each variant only its active
   scratch slice. Measure both one dense allocation and 512 independently
   allocated planes. Check that forced 16 reproduces the default.

4. Time the entire gather, transform and scatter together, including
   inverse scaling. Separately time a transfer-only round trip with
   observable results and a transform-only batch on pre-gathered data
   to locate the cost. Keep instrumentation outside the primary timing.
   Exclude setup, input resets, validation and file writes. Rotate the
   variant order across visits and four fresh processes. Retain the
   first visit, warm-up and seven measured visits per variant per process.

5. If a smaller group wins, repeat at widths 2,047, 2,048 and 2,049
   with length 512. Check lengths 256 and 1,024 at width 4,099 as
   controls, using their actual defaults. Check the effect on the
   existing 512 × 512 × 16 real 3D workload if feasible. Label any
   unmeasured follow-up explicitly. Defer unrelated image kernels.

## Acceptance and return

- Check every forward value against the independent Float64 reference
  and every inverse against the original input. Require finite relative
  L2 error below `2e-5`, repeatable fingerprints, identical dense and
  plane results for each method and zero allocations in timed calls.
  Flag any bit difference from the default, including tails, before
  recommending a change.
- Record active scratch as `8 × (G × length + RustFFT scratch length)`
  bytes per direction, separately from reserved capacity. At 512 the
  expected totals are 20, 36 and 68 KiB for 4, 8 and 16 with the
  recorded 4 KiB RustFFT scratch. Verify the plan query on this build.
- Save the driver, exact PowerShell reproduction command, metadata,
  launch order, raw CSV including warm-ups, checks and summary under
  the benchmark tree. Use a fresh timestamped results directory in
  `benchmarks/results/cpu/`. Preserve failures.
- Report medians and ranges across process medians, paired default /
  candidate time ratios, throughput, scratch and numerical differences
  by direction and layout. State whether a smaller group consistently
  wins, whether the gain comes from transfers or FFT execution, and
  what remains uncertain. Recommend a Linux EPYC replication before
  changing any shared default.
