Before measuring, require exact full-output agreement with an independent
scalar reference. Check the same logical ZYX domain and border on all routes.
Use 3D UInt16 maximum, UInt16 threshold, asymmetric Float32 3-cubed
convolution, UInt16 and Float32 5-cubed medians. Compare dense, singleton
slab, separate plane list, clipped lists per output plane, and repacking
each clipped list into reusable storage. One thread. Include validation
and any packing in every trial. Preallocate descriptors, buffers and scratch.
Check zero Rust allocation requests per sweep. Retain one unreported warm-up
and ten measured rounds with balanced positions. Report median and spread.
Check residency separately with synthetic planes generated on demand and a
bounded queue. Do not equate the resident trial with streamed memory use.

## Additional fixed-address controls

Hold all Float32 addresses and dimensions fixed at 32 × 128 × 128.
Supply 1, 2, 4, 8, 16 or 32 views. Rotate order over twelve measured
sweeps after one excluded sweep. Time validation and execution. Exclude
allocation, descriptor construction, planning and reference checks.
Compare a crop, radius-one Gaussian X, Z and XYZ, and nearest and linear
endpoint resize. Require full agreement with scalar references on every
sweep. Use exact dyadic weights for Gaussian and resize. Report the
32-to-1 timing ratio within each operation. A large ratio identifies a
candidate for optimization and does not predict the eventual speedup.

## Matched binding comparisons

Use the median trial's two 32 × 128 × 128 Float32 arrays with zero faces.
Include MATLAB medfilt3 with a zero exterior. Compare strict thresholds
127 on the ramp and 0.125 on the uniform image. For inclusive Float32
APIs use the next representable level. Require exact one-byte masks.
Time face-connected (six-neighbour) labelling of those masks separately
from thresholding. Require zero background and the complete component
partition of an independent flood fill. Label IDs may differ by a
bijection. Validate all outputs outside the timer. Measure a dense
label image, including materialization when needed. Record native
output types and scratch, and distinguish a .NET benchmark-only ABI
call from the public bindings. Use three launches per program,
one initial and six retained iterations per operation and input.

## General traversal comparison

Compare the existing threshold and maximum specialization with the
shared traversal. Pass `extra` to the controls executable to use six
layouts per width, including independent plane storage and an X seam.
Use four paired launches with alternating order. Run the existing
11-layout threshold and maximum comparison as a regression check.
Record the first visit and the per-process median separately. Use
`compare.py` for the median over four processes and the range of
within-pair speedups. Keep timing outside CI.
