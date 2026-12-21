# Integer median experiment

## Acceptance and measurement plan

This is a benchmark-only extension to the [median contract](../../spec/operations/median.md).
StackProcessing `3e2898d2` with local edits uses `Native.MedianPlaneInto`
in `src/Chunk/NativeKernels.fs`. Its LMIP notes in `notes/LMIP_Optimiser_and_Studio/body.tex`
describe the older dense rolling histogram and the newer selection path.
The June memory figures refer to older implementations. MATLAB's algorithm
is unknown. Keep all production paths and scratch queries unchanged.

- For one complete XY destination at global Z, take the existing clipped,
  independently owned planes as immutable input. The experiment covers
  UInt8 and UInt16, radius 1–3, non-singleton ZYX, and zero exterior or
  half-sample reflection (repeat the edge). Use selection for other cases,
  including Float32, irregular windows and singleton axes.
- Return the sample at zero-based sorted rank `K³ / 2` with all duplicated
  border votes counted. No conversion. No state survives between planes.
  One worker, caller-provided active spans and reusable workspace, no
  pixel allocations during application. The test driver validates shapes
  and supplies matching scratch. This is not a public API.
- Compare the current Rust plane call for zero and the slab call for
  reflection against a fixed compare/exchange network for 27 inputs,
  rolling face histograms for both integer types and a blocked UInt8
  column histogram. Use exact integer counters. A column has at most
  49 votes and a cube at most 343. No padded plane or dense volume of
  histogram state.
- Require bit equality against an independent coordinate and full-sort
  oracle on small domains, including narrower dimensions than the kernel,
  extremes, duplicates, random samples, block seams and vector tails.
  Test guards, reused dirty workspace, reversed output order and
  independent allocations. Check every timed output against production
  before accepting a measurement. Compare MATLAB separately where available.
- Use the LMIP ramp `(3x + 5y + 11z) mod 256` even for UInt16, seeded
  full-range uniform noise, spatially correlated noise and an actual
  tomography sample. Identify any derived input explicitly. Keep input,
  output, plane ownership, border and worker count fixed within comparisons.
  Time only the CPU kernels. Retain the first and warm-up samples separately,
  rotate order, report warm medians and workspace. Include large XY planes.
  Do not extrapolate to 1024³ file-to-file elapsed times.

## Follow-up controls

Sweep 16, 64 and 128 output columns per strip. For UInt16 5³, try
8-bit counters throughout the hierarchy. Even the whole cube contains
only 125 votes. Reject that specialization at 7³, where 343 repeated
votes could overflow. Include an LMIP ramp and full-range noise on a
1024 × 1024 center plane with a complete Z halo. Verify the same exact
outputs and workspace invariants before comparing times.
