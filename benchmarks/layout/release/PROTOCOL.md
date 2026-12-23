# Release experiment plan

Use numerical tag v0.1.0 (a2dbb1c6d888d6dc5ef4b95ac967d90e5d98e9f7).
Serial, one worker, release compiler defaults. Separate process per configuration,
rotate and reverse alternatives. Save raw calls including first visits. Compare
medians within process then medians and ranges over launches, never pooled calls.
Measure whole child peak via wait4 (Darwin bytes, Linux KiB). Record system
paging deltas as context, not as evidence of child-specific swapping.

* A. Width and height 512, depths 512 and 1024 plus controls 32 and 35.
  Four sweeps (first excluded), plus a separate fully checked sweep. Demand
  exact clipped analytical sums of z+y+x over a 3³ box including every border,
  equal ordered checksums, one fill per input plane, no sweep allocation,
  ceil(depth/q) calls, and clipped input plane count depth + 2(calls-1)
  for packing. Include generation through consumption, separately time
  convolve_into and packing. Report both active and allocated pixels.
  Select highest median sweep throughput using the maximum observed RSS
  across launches to admit a point under a budget.
* B. Follow benchmarks/run.py for the five primary cases. Ten calls, first
  three excluded. Verify each process's complete emitted output against the
  independent file, byte for byte. Keep both NumPy output types. For each
  metric, choose the minimum alternative process median independently,
  then take the unweighted median of five percentage reductions only on
  complete coverage. Use five launches at 256 and three at 512, with
  three launches for expensive external runtimes. Extra median and label
  pilots stay separate and must match full sorting or flood fill up to ID.
* C. Pair Rust full and rolling schedules on B inputs, including radius
  three dilation. Reuse B rolling observations. For .NET FFT repeat 512³
  with and without a dense spectral batch. Require relative round-trip
  L2 below 2e-5 each sweep. Separate forward and inverse, omit first pair.
* D. Keep historical CPU results and external hosts separate. Do not
  present emulation as x86-64 measurements.

Run note. The large A groups initially used the expensive-case minimum
of three launches. System load increased during the 512³ block and timing
ranges widened. Extend **all** settings at both large depths to five
launches without removing observations. Keep configurations and timing
boundaries unchanged. The two shorter depths already use five.

Host intervention (reported at approximately 17:08 UTC, 23 December).
System counters recorded 4,922 swap-outs and 7,907 swap-ins during a
1024-plane launch starting at 17:07:31. The user then reported closing
memory-heavy jobs. At 17:08:13 vm_stat reported 140,050 free 16 KiB
pages compared with 3,726 during setup. These are host observations.
To avoid combining different host states, retain the first three full
rounds at **both** large depths in a separate preliminary series and
run five fresh launches per setting after the intervention. Do this for
every route regardless of speed, including those with no counter changes.
The primary B and C morphology sweeps had already ended with zero
observed swap-outs during measurement. The shorter A controls ran after
the intervention. Do not silently drop any repeated observations.
