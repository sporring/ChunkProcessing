# Optional manuscript comparisons

Selecting ITK, SciPy or MATLAB adds resident-volume FFT trials to the existing
external image and small binding trials. The default Rust campaign includes
the direct Rust supplement and the prepared Python FFT comparison. Do not mix the resident XYZ comparison with the
streaming XY plus Z storage experiment.

## Acceptance protocol

Use the article's UInt16 threshold (inclusive 128, seeded random and ramp),
weighted Float32 convolution, asymmetric eight-voxel UInt8 dilation and
six-connected labelling at 256³ and 512³. Preserve the existing counts,
rotation, explicit zero exterior, all-voxel byte checks, full-sort Float32
5³ median at 256³ and bidirectional label verification. Compare the same
two zero-faced Float32 volumes for median and the corresponding binary
masks for labels. Keep Boolean and UInt8 NumPy thresholds separate.
Accept different integer representations of the same partition only
after checking zero background, finite integral labels and a bijection.
Report output representations, including MATLAB double labels. Repeat
the 32 × 128² binding controls with their distinct strict thresholds.
Record process high-water RSS including runtime, warm-up, validation
and any multiple operations sharing the process.

Use the same real spatial sample as the streaming FFT in fft/Program.cs.
For each n in 256, 512 store one little-endian Float32 input, X fastest,
with value ((71*z + 137*(y*n+x)) mod 503) / 503 - 0.5 rounded in Float32
at each floating operation. Use three fresh processes per backend and
size, rotating the order. Record four forward/inverse pairs separately
per process. Discard only pair zero for timing. Report median of the
three process medians and their range, and process peak RSS in MiB.
Use single-threaded, unshifted, unpadded XYZ transforms, negative phase
and no forward scaling, inverse scaling 1/n³. Require complex Float32
pairs and real Float32 reconstruction. Verify every inverse against all
input pixels and the final forward spectrum against a separate Float64
NumPy transform outside the timed child. Both relative L2 errors must be
finite and strictly below 2e-5. Include every stored frequency, including
the negative X half returned by MATLAB. A round trip alone cannot catch
a consistent permutation or a forward/inverse scaling error.

The Python row uses the public ChunkProcessing real XYZ plan with caller-allocated
destinations and scratch. It preserves the spectrum. SciPy uses rfftn and
irfftn with workers=1. Both store n × n × (n/2+1) complex64 in ZYX order.
MATLAB uses single input, fftn and ifftn with symmetric output, full
n × n × n complex single storage in XYZ column-major order. All backends
store X fastest. Charge the native MATLAB representation in full.
Time only public transform calls, including any implicit planning, output
allocation, internal copies and scratch inside those calls. Exclude explicit
plan and buffer creation, fixture I/O, verification and serialization.
Do not retain a previous allocating result while timing its replacement.
Both directions share one peak. Compute reference data outside the measured
process and never include it in that peak. Preserve raw measurements on
failure and reject incomplete or incompatible comparisons.

### Resident ITK FFT

Use ITK's public Float32 FFTW real-to-half-Hermitian and inverse image
filters, one global worker and one work unit. Store the same X-packed
spectrum as Python. Preserve both inputs. Use FFTW_ESTIMATE with persistent
wisdom disabled. Time each Update separately, including output allocation,
FFTW plan construction and disposal, ITK preservation copies and inverse
normalization. Exclude filter construction and fixture I/O. Use fresh filters
for each pair to exclude pipeline cache hits. Require the exact requested
grid, unchanged input, a distinct output and the same numerical checks as
Python. Record ITK and FFTW versions and reject missing FFTW float support.

    sh benchmarks/layout/study/m1.sh --fft-only --tool itk

This focused supplement reruns Python and .NET alongside ITK and keeps
earlier SciPy, MATLAB and morphology rows in its captured tables.

## Results and limitations

Run from the repository root with the prerequisites in README.md.

    sh benchmarks/layout/study/m1.sh --tool scipy,matlab --reuse-rust ../ChunkProcessingReport/evidence/campaign.zip

Use a complete, trusted Rust-only development ZIP for the reference. The
runner compares the numerical, binding and benchmark source manifests
(excluding this study wrapper), platform and compiler before measuring.
The previous Python small-array calls are replaced by the fresh paired
calls. ITK remains from the original AC study. With different sources,
omit the reference and use `--tool rust,scipy,matlab` for one fresh
campaign. External-only selections without a reference use v0.1.0 for
the unselected image comparisons. The dense FFT is independent of the
old streamed measurements. SciPy selection includes the current Python
FFT binding. MATLAB alone adds the MATLAB FFT only.

Allow 60–90 minutes for the external pair on the M1, plus about 20
minutes if refreshing Rust. MATLAB startup time and license checks can
vary significantly. The usual 12 GiB free disk requirement applies.
Use `--smoke` for reduced-size diagnostics. It does not generate results
for the paper. Keep MATLAB on PATH or set MATLAB to its executable, with
Image Processing Toolbox licensed for batch use.

Look under target/manuscript/<UTC>-measurement/ and its sibling ZIP.
Check run.json before using any data. A failed launch, missing reference,
incorrect result or incomplete set of selected launches invalidates
the campaign. For offline verification use the README.md instructions.

* analysis/summary/external.csv lists both sizes with time, RSS, ranges,
  output representations and provenance. The main threshold uses
  NumPy greater_equal, not an ndimage approximation. The weighted 3³
  kernel has binary-exact coefficients (6/32 at centre, 1/32 elsewhere)
  on integral Float32 inputs. Dilation reads z and x offsets 0,+1 and y
  offsets -1,0. Input manifests, output hashes, label counts and oracle
  checks are in raw/. MATLAB uses logical label inputs. MATLAB and SciPy
  retain their native label outputs. Include those differences in any
  interpretation of memory. SciPy reuses median and label destinations,
  and allocates convolution and dilation outputs. MATLAB allocates
  outputs in the timed calls. Additional erosion trials are separate
  from the article's four matched cases.
* fft/{runs,samples,checks}.csv and logs/XYZ* hold the measured peaks,
  warm-ups, calls, checksums and residuals. analysis/summary/fft-processes.csv
  and fft-resident.csv summarize launches and settings, respectively.
  The Python backend is ChunkProcessing. Keep the 512³ .NET streaming
  results in matrix.csv as a distinct storage control.
* analysis/summary/binding-peaks.csv reports peaks of new small test
  processes. The arrays driver combines SciPy and ChunkProcessing.
  The mask driver combines label and threshold calls. MATLAB runs all
  three operations in one process. These peaks cannot be attributed to
  individual operations. Use the independent large launches to compare RSS.
* analysis/summary/comparison-origins.csv flags mixed comparison tables.
  analysis/provenance.csv gives per-launch sources. All other article
  results follow the selected Rust campaign or original AC fallback.
  The supplied reference ZIP is preserved as rust-reference.zip.
* median-512-estimates.csv extrapolates the measured 256³ 5³ median by
  eight times the voxels, for one call and for three processes with seven
  calls each. This is a cost estimate only. It excludes process startup,
  verification and potential cache or memory pressure. At 512³ each
  Float32 input and output alone occupies 512 MiB. No larger median
  observation is inserted into the measured tables.

## Direct Rust supplement

The primary resident Rust FFT row times the public one-call
`fft::forward_real_into` and preserving `fft::inverse_real_into`, one worker.
Each direction builds and drops a fresh plan **inside every timed call**,
including warm-up. Include temporary allocation, inverse spectrum copy and
normalization. Exclude fixture I/O and caller-owned output allocation.
Also run a separate control with `fft::Plan::real` and reusable scratch
prepared before timing. Require identical packed spectra across both Rust
paths and launches, in addition to the Float64 and reconstruction checks.
Keep the prepared control out of the primary row. Python also reuses a
plan. SciPy and MATLAB are timed through their public calls and may cache
internal state. The difference between the two Rust timings includes
buffer management and inverse implementation differences.

For the direct Rust row alongside the binding calls use the two original
32 × 128 × 128 Float32 inputs. Verify all eight input and oracle file
hashes against ac-repeat. Run three fresh processes each for median and
for the two mask operations. Retain six visits after one warm-up per case.
Fill the output with a sentinel outside timing. Time one dense call with
caller-owned storage, including view construction. Use a zero-exterior
5³ median with 125 Float32 scratch entries, strict > 127 or > 0.125
threshold to bytes, and six-connected UInt32 labelling on precomputed masks.
Check every output after every call against sorted votes, the mask or
the independent raster-order flood fill including component count.
Use process medians, then their median and range, with separate process
RSS for each launch. Multiple cases in one process share its peak.
