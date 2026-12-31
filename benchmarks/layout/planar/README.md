# Matched YX study

Run the 2D supplement separately from the [3D study](../study/README.md).
The unit of work is one square YX image. Preserve linear extents 256
and 512 for the main comparisons, 128 for the binding control and
32, 35, 512 and 1024 rows at width 512 for the streaming sweep. These
are side-length controls. They have far fewer samples than the volumes.

## Protocol

* One computational worker, optimized builds, no native CPU flags, tiered
  compilation disabled. Time the numerical call, excluding input generation,
  serialization and verification. Keep every visit. Report the median of
  warm medians and range across fresh processes. Record maximum resident
  process size, including runtime and verification, separately from the
  storage implied by the pixel buffers. No cross-host timing ratios.
* UInt16 random and ramp threshold at >=128, Euclidean disk dilation
  (radius one, centre and four axial neighbours), 3x3 convolution with
  centre 6/32 and other weights 1/32, zero exterior. Use integer-valued
  Float32 pixels so each product and sum is exact. Retain visits 4–10.
  The 2D kernel retains the individual 3D weights and sums to 14/32.
  MATLAB's `imfilter` requires double coefficients. Supply the same
  exact weights and check that its input and result are single precision.
* Float32 strict thresholds (>127 or >0.125), joint 5x5 median and
  four-connected components on ramp and uniform fixtures with zero edges.
  Keep visits 2–7. Check every mask and median bit and compare complete
  partitions with a flood fill up to a bijection. A zero outer ring
  makes replicated and zero padding equivalent at radius two.
* Real FFT on Float32 images. Time forward and normalized inverse separately,
  retaining pairs 2–4. Require relative L2 error below 2e-5 for each
  reconstruction and final spectrum against NumPy Float64. Check both
  halves of MATLAB's full spectrum. Keep FFT planning conventions explicit.
* Main matrix uses three launches, increasing to five at 256 for the
  first four Rust cases and the NumPy and ITK UInt16 thresholds.
  A smoke run uses small fixtures and one launch, never pooled with full runs.
* Additional Rust controls cover a unit-weight 3x3 convolution sweep,
  resident layouts and fixed-address row partitions. Verify every output
  against an independent oracle. Preserve the 3D rotation and warm-up
  conventions. See the implementation notes below for rank-specific choices.

## Collect and check

Start at the ChunkProcessing root. Wait until other jobs are idle. Use
AC power with power saving disabled. The runner checks macOS power before
and after each child, Windows mains and battery saver, and the available
Linux power supply and profile files. On a headless Linux machine with
no battery or profile files confirm mains power separately. No power
readings are inferred from the absence of a file.

For a Rust-only run with automatic verification and portable results,
see the [CPU host commands](../../cpu/README.md#direct-rust-2d-measurements).
Older Intel Macs that report AC settings without any Low Power Mode key
record that setting as unreported. Apple Silicon still requires an explicit
zero. The Windows Rust driver signals the parent after timed work so the
parent can read peak working set before the process exits.

```sh
# macOS, with a project-local study toolchain if present
sh benchmarks/layout/planar/macos.sh --tool all --prepare
sh benchmarks/layout/planar/macos.sh --tool all --smoke
sh benchmarks/layout/planar/macos.sh --tool all --isolated-matlab

# Linux, or macOS with an activated Python environment
python3 -B benchmarks/layout/planar/run.py --tool all --isolated-matlab

# Windows PowerShell
py -3 -B benchmarks/layout/planar/run.py --tool all --isolated-matlab
```

Use Python 3.11+ with NumPy. The default tools are `rust,python,dotnet`.
The development checkout, stable Rust, Cargo and locked dependencies are
needed for these. Add the .NET 10 SDK for `dotnet`. To request specific
external implementations use a comma-separated list such as
`--tool scipy,itk,matlab`. The external prerequisites are SciPy, CMake
3.20+ with C++17 and ITK including single-precision FFTW, and MATLAB
with Image Processing Toolbox. Set `ITK_DIR` to the directory containing
ITKConfig.cmake and `MATLAB` to the MATLAB executable if needed. A tool
omitted on a given machine is outside its comparison. Do not copy times
from another host into missing rows.

Preparation checks fixture generation, required builds and executable
locations. Only smoke and measurement modes invoke numerical drivers.
Smoke includes real timings for debugging. It cannot replace a full run.
With `--isolated-matlab` startup can dominate wall time because each case
gets a separate MATLAB process. Omit the flag for one MATLAB process per
side and launch. In this mode MATLAB shares one peak RSS across that group.
Exclude group peaks from per-operation memory rankings. Under Windows,
use peak working set and identify it as such.

Each invocation writes a fresh directory and ZIP in `target/planar-study`.
The ZIP contains source inputs, driver scripts, host/build metadata, child
logs and checksums. Extract and verify a completed campaign with

```sh
python3 -B benchmarks/layout/planar/run.py --verify target/planar-study/TIMESTAMP-measurement
```

Replace the placeholder with the extracted path. Verify hashes and
regenerate the CSVs in a temporary directory. Look for `complete` in
`status.txt` and `measurement` in the host metadata. A failed launch
produces a nonzero exit, an incomplete archive and a traceback. Run the
small independent tests with `python3 -B benchmarks/layout/planar/test_plane.py`.

## Reading the evidence

| Question | Summary | Raw evidence |
|---|---|---|
| Time and process memory across tools, binding overhead, real FFTs | `matrix.csv` | `visits.jsonl`, `processes.jsonl`, child logs |
| Dense, singleton, independent rows, borrowed and packed rows, fixed addresses | `layouts.csv` | `logs/layouts-*.txt` |
| Total generation-to-checksum time, call time, copies, peak RSS and live pixel storage versus output rows per call | `sweeps.csv` | `logs/sweep-*.txt`, `processes.jsonl` |
| Bilinear interpolation versus storage layout and dense affine shear | `traversal.csv` | `logs/traversal-*.txt` |

Times are nanoseconds. Throughput is millions of output pixels per
second. A timing ratio above one means slower than the dense
call or one fixed-address owner, using within-process ratios. Managed
allocations are bytes on the calling thread. Rust counts allocator
requests. For FFT these are totals per forward/inverse pair, recorded
on both direction rows. Blank fields mean unmeasured.

### Matched cases

All tools read identical little-endian arrays, X contiguous. The ramp
is (3X + 5Y) mod 256. The random UInt16 image and Float32 convolution
input use draws in [0,256) and the mask uses 8-pixel checkerboard blocks
with 1% inversions from seed 20261219. Uniform Float32 uses seed 42.
The FFT fixture is ((71Y + 137X) mod 503) / 503 − 0.5 in Float32.
The 128² subset contains the two Float32 threshold, median and labeling
inputs. The 256² and 512² series include all cases.

Rust uses direct calls with preallocated outputs. Python and .NET use
the same locally built numerical library with API revision 11 or later.
Both use caller outputs, explicit median and label scratch and reusable
FFT plans. The Python disk call includes its normal workspace query.
Python uses strict thresholds. The inclusive .NET and ITK thresholds use
the next Float32 for strict cuts. NumPy uses separate Boolean and byte
outputs for UInt16 thresholding. SciPy allocates convolution and
grayscale dilation outputs and reuses median and label outputs. ITK
uses one work unit and a modified input per update. MATLAB uses one
computational thread, its native allocating functions and double labels.
Labels are four-connected and use native Int32 or UInt32 elsewhere.
The checker reads whole final outputs outside child timers. It preserves
hashes, component counts and relative errors in place of large image files.

Forward transforms are unscaled, with the factor 1/(height × width)
applied on inverse. Direct Rust `fft` includes plan and internal scratch
creation in each direction. `fft-prepared` reuses both, as do the
bindings. ITK uses FFTW_ESTIMATE with planning and allocation inside
Update. SciPy and MATLAB include their ordinary call overhead and
return allocations. Complex64 spectra are packed along X except in
MATLAB, which returns the complete complex image. No driver times file
I/O. Check all four inverse images and the complete final spectrum.

### Row controls

Direct matrix calls use YX. The current Rust windowed convolution and
median kernels require three indices. For the layout comparison alone,
use [height,1,width] with [3,1,3] weights. The singleton contributes one
vote. This exposes independently owned rows on the first axis without
padding or changing X stride. The resident dense control uses that same
window kernel. Keep these timing ratios separate from direct YX times.

Use five launches. At sides 64, 128, 256 and 512 test UInt16 threshold
and maximum and asymmetric Float32 convolution, adding the two 5×5
medians through 256. LCG seed 42, multiplier 1664525 and increment
1013904223 yield the high 16 bits. Subtract 32768 for floats. Weight
at input offset (dy,dx) is (3dy + dx)/512. Check all outputs on every
visit after poisoning destinations. Retain ten visits after one warm-up,
rotating and reversing route order. At widths 128 and 512 retain twelve
visits for 1, 2, 4, 8, 16 and 32 fixed-address slabs.

Sweeps use f(y,x)=y+x and all nine weights equal one, with zero exterior.
Retain sweeps 2–4 and check ordered hashes against sweep 5 with a full
analytical oracle. A borrowed group of q outputs keeps up to q+2 input
rows and q output rows. Packing adds an input staging buffer. Count
payload and capacity independently of descriptors and process overhead.
Report the maximum observed peak when selecting rows under a memory cap.

For traversal, resize 128² and 256² bilinear polynomials to a half-step
grid. Compare fixed, uneven and independently allocated rows. The
dense XY affine control samples (x+y/4,y) over half the width. Both
have exact analytical references. The public planar affine API takes
a dense view, so no borrowed shear results are claimed.

The 3D EMD-5880 reconstruction, historical 125-vote predictors, instrumented
trilinear lookups, 3D directional morphology schedules and separate Z FFT
storage have no directly matched experimental arm here. Keep their 3D
findings separate. This supplement makes no claims about those algorithms
from a planar disk, a 25-vote median or a 2D FFT.
# Cross-platform planar timings

`cross-platform.tex` reports absolute one-worker times for identical 512²
inputs. It makes no comparison between programs on different machines. The
Intel Mac result uses the documented earlier checkout and an uncommitted
fixed-convolution change; it is not a measurement of the exact current revision.
Windows has not been rerun with later sources.

To regenerate the table from the committed summaries:

```sh
python3 -B benchmarks/layout/planar/cross_platform.py \
  benchmarks/results/cpu/macos-m1-planar-276b549/20261231T101600862991Z \
  benchmarks/results/cpu/linux-epyc7643-planar-4f90f52/20261231T103005421510Z \
  benchmarks/results/cpu/macos-i5-5287u-planar-2abec72/20261231T083515570339Z \
  benchmarks/results/cpu/windows-4800hs-planar-4f90f52/20261231T094947313071Z \
  benchmarks/layout/planar/cross-platform.tex
```

The script verifies input hashes and exact output hashes for non-FFT cases.
The original machine archives contain FFT tolerance checks, timing visits,
launch metadata and power records. FFT timings include planning and workspace.
