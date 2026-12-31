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

For the asymmetric 3³ case, keep the historical effective weight
`(i − 13) / 512` at each ascending neighbor index i. The mathematical
convolution API takes `(13 − i) / 512` in the kernel array. Prepare this
array before timing. The independent output oracle stays unchanged.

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

Use the standard public call for each tool. Match the mathematical
operation through documented parameters. Keep independent reference
implementations outside the timer. Exclude private adapters and custom
implementations from the comparison tables. Report a missing operation
when a tool lacks the corresponding public call.

| Tool | Median | Threshold | Six-neighbour labels |
|---|---|---|---|
| ITK | MedianImageFilter | BinaryThresholdImageFilter | ConnectedComponentImageFilter |
| NumPy and SciPy | ndimage.median_filter | numpy.greater | ndimage.label |
| MATLAB | medfilt3 | > | bwlabeln |
| ChunkProcessing Python | median_into | threshold_into | label_into |
| ChunkProcessing .NET | MedianInto or MedianPlaneInto | ThresholdInto | Unavailable as a public volume call |

SciPy 1.18.1 has no direct ndimage operation for a strict scalar
comparison into a Boolean array. Use NumPy's greater with out= for
thresholding. A callback inside a generic neighbourhood filter would
measure an additional traversal mechanism.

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

## ITK threshold order control

Keep the original ITK Update observations. In a separate experiment
run the same single-thread BinaryThresholdImageFilter on the original
and permuted inputs. Shuffle the ramp and sort the uniform input,
permuting reference masks by the same indices. Keep input addresses,
thresholds and foreground counts fixed within each pair. Prepare data,
invalidate filter output and check all bytes outside the clock. Retain
six visits after the first in each of three fresh processes. Run the
permuted input first in the second process. Keep these records separate
from the cross-language comparison.

## ITK thread control

On the original two inputs compare one thread and one work unit with
ITK's default settings. Use the same binary and filter, with a separate
process per setting. Reverse launch order in the middle of three pairs.
Record configured limits, verify every mask and discard trial zero from
the summaries. Keep the comparison table single-threaded.
