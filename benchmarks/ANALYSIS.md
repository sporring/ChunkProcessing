# Whole-array analysis and rectangle measurements

Apple M1, macOS arm64, 20 December 2026, Rust 1.100.1 release, NumPy
2.5.5, SciPy 1.18.1, structure-tensor 0.3.4. ChunkProcessing 81f978d
with local changes and qim3d af59c52 with its local filter integration.
Single caller. All times in milliseconds unless marked. First call shown
separately, warm time is the median of five additional calls. Output
and scratch are allocated inside the timed call except for reuse rows.
All timings are local observations. No consumer dispatch rules changed.

## Public qim3d calls

64 × 96 × 128 random UInt16 input. Each route uses the public filter or
morphology function, including dispatch and output allocation. Compare
the full result against SciPy. The first native maximum includes library
loading. The preceding handover measured 0.46× and 0.40× respectively
with offset enumeration. The current consumer still falls back in auto
above 125 active entries for full boxes. Remeasure on other CPUs before
changing this threshold.

| Filter | Original first | Original warm | Require first | Require warm | Warm speedup |
|---|---:|---:|---:|---:|---:|
| Maximum 7³ | 20.76 | 19.93 | 17.02 | 7.02 | 2.84× |
| Opening 7³ | 34.00 | 34.12 | 14.41 | 14.58 | 2.34× |

## Dense rectangles

Same shape and dtype. Fresh includes plan creation, scratch and destination.
Reuse supplies all three. Setup includes a workspace query and is the median
of 101 warm calls. SciPy allocates its output. The scratch column counts
typed workspace only. Large boxes have a six-Int32 descriptor independent
of kernel volume. The small 3³ case keeps the previous implementation.

| Operation | Side | Setup µs | Fresh first | Fresh warm | Reuse warm | SciPy warm | Scratch bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| maximum | 3 | 5.4 | 0.51 | 0.47 | 0.46 | 19.99 | 0 |
| maximum | 5 | 5.7 | 6.97 | 7.40 | 7.31 | 19.98 | 1536 |
| maximum | 6 | 5.6 | 6.98 | 7.36 | 7.09 | 19.67 | 1536 |
| maximum | 7 | 5.7 | 7.83 | 7.39 | 7.22 | 20.05 | 1536 |
| maximum | 9 | 5.5 | 7.42 | 7.73 | 7.65 | 20.57 | 1536 |
| maximum | 15 | 5.6 | 8.30 | 8.53 | 8.61 | 23.02 | 1536 |
| opening | 3 | 13.8 | 5.45 | 5.06 | 4.91 | 38.87 | 73728 |
| opening | 5 | 5.8 | 14.28 | 13.83 | 15.48 | 35.12 | 1536 |
| opening | 6 | 5.7 | 13.94 | 14.08 | 13.92 | 33.78 | 1536 |
| opening | 7 | 5.7 | 14.08 | 15.34 | 14.04 | 34.28 | 1536 |
| opening | 9 | 5.5 | 14.81 | 15.08 | 14.92 | 34.42 | 1536 |
| opening | 15 | 5.5 | 17.01 | 16.61 | 16.79 | 33.53 | 1536 |

## Derivatives

Same shape. Float32 samples at σ = 1, except UInt16 Sobel. The comparison
uses three SciPy Gaussian derivative filters or one Gaussian followed by
three centered SciPy correlations, stacking the results into a new array.
For Sobel the comparison uses qim3d's typed squares, additions and sqrt.
Hessian has an independent numerical check only.

| Operation | Native first | Native warm | SciPy first | SciPy warm | Warm speedup | Native scratch |
|---|---:|---:|---:|---:|---:|---:|
| Sampled gradient | 12.24 | 11.01 | 41.54 | 37.59 | 3.41× | 96 KiB |
| Three-point gradient | 6.01 | 6.07 | 24.23 | 21.98 | 3.62× | 240 KiB |
| Five-point gradient with extended smoothing | 5.01 | 4.94 | 17.38 | 16.12 | 3.26× | 346.5 KiB |
| Centered Hessian | 19.72 | 17.92 | — | — | — | 240 KiB |
| UInt16 Sobel | 20.37 | 19.67 | 23.81 | 23.43 | 1.19× | 0 |

The five-point gradient was 2.23× faster than sampled derivatives in
Rust. Its interior loops process contiguous spans. Stencil width alone
does not explain the timing difference from the three-point path.
The SciPy five-point comparison includes explicit edge padding and
cropping. Rust computes only the exterior samples the derivative reads.

The centered step at index 64 in a length-129 array is well away from
any boundary. At σ = 1 the sampled peak is 0.363785, the three-point
peak 0.320457 (11.91% lower) and the five-point peak 0.349203 (4.01%
lower). At σ = 2 and 3, five-point shortfalls are 0.49% and 0.10%.
These differences arise from the derivative approximation itself.

For 32-bit integer inputs the local SciPy directional stores saturate.
Use the explicit saturation option when matching that policy. Verify
the target build first. Default wrapping is covered separately through
an independent typed NumPy oracle for all six integer input types.

## Structure tensor

48 × 64 × 96 random Float32, σ = 1, ρ = 6, ascending eigenvalues and
smallest eigenvector. The comparison is the same two structure-tensor
calls as qim3d with noise disabled. Timings exclude visualization,
printing and host conversions. Each variant ran in a separate process
with the same imports. Peak RSS includes the interpreter, libraries,
inputs and outputs, recorded before allocating validation matrices.
Reported scratch excludes coefficients and fixed stack state.

| Variant | First | Warm | Peak RSS MiB | Native scratch |
|---|---:|---:|---:|---:|
| structure-tensor | 76.27 | 68.46 | 88.31 | — |
| Native sampled | 123.03 | 119.33 | 73.27 | 120 KiB |
| Native three-point | 117.48 | 114.23 | 73.52 | 192 KiB |
| Native five-point with extended smoothing | 120.89 | 118.94 | 73.45 | 247.5 KiB |

The [ChunkProcessing tensor plan](../spec/operations/array-analysis.md)
defaults to `centered4`. Its complete elapsed time was close to the
sampled variant on this run. Integration and diagonalization still
dominate. Keep qim3d's original tensor dispatch while native execution
is slower and degeneracy conventions differ.

### Where the orientation errors occur

The [accuracy script](../reference/qim3d/analysis.py) uses a Float64
17 × 21 × 25 tilted synthetic fiber with weak transverse texture at ρ = 3.
Orientation error is the acute angle between the smallest eigenvector
and the structure-tensor 0.3.4 sampled-derivative result. The angle
ignores sign. Exclude gaps below 0.1% of the largest eigenvalue and
nonfinite reference directions. No fiber samples were excluded.

In the control experiment, smoothing stops at the image boundary and
the five-point stencil repeats the closest **smoothed** sample outside
the image. In the new path, the Gaussian taps repeat the closest **input**
sample and smoothing continues two samples outside. The control uses
SciPy and structure-tensor to isolate the boundary convention. The new
path uses the complete Rust tensor call.

The outer two layers cover 48% of this small image. They contained
all of the largest 5% of angular errors for the five-point control at
every tested scale. Even the three-point method placed 99.55–100%
of its largest 5% of errors there. Integration at ρ spreads local
gradient differences to nearby voxels. Distances below are measured
in voxels to the closest face. Each cell reports the 95th percentile
angle in degrees for the control followed by the new method.

| σ | Distance 0–1 | Distance 2–4 | Distance ≥5 |
|---|---:|---:|---:|
| 1 | 3.700 → 0.128 | 1.375 → 0.092 | 0.171 → 0.076 |
| 2 | 4.448 → 0.059 | 1.899 → 0.049 | 0.264 → 0.045 |
| 3 | 4.927 → 0.034 | 2.128 → 0.030 | 0.334 → 0.027 |

Across the whole fiber, relative L2 errors compare all three ascending
eigenvalues to the sampled reference. Gradient angles are measured on
a separate oblique sinusoid and preserve sign.

| σ | Method | Gradient median / p95 degrees | Eigenvalue relative L2 | Fiber median / p95 degrees |
|---|---|---:|---:|---:|
| 1 | Three-point | 2.25 / 9.83 | 9.17% | 0.61 / 2.86 |
| 1 | Five-point extended | 0.36 / 1.24 | 0.66% | 0.058 / 0.111 |
| 2 | Three-point | 2.23 / 12.79 | 7.34% | 0.62 / 3.97 |
| 2 | Five-point extended | 0.26 / 0.51 | 0.28% | 0.031 / 0.053 |
| 3 | Three-point | 1.46 / 14.96 | 7.67% | 0.86 / 4.33 |
| 3 | Five-point extended | 0.11 / 0.42 | 0.12% | 0.019 / 0.031 |

The five-point vectors reversed sign at 1, 3 and 1 of 8,925 voxels
respectively. These results concern one synthetic fiber on one CPU.
They do not establish the error distribution for other images.

For sampled derivatives on this fiber, eigenvalue relative L2 error was
below 4e-16 and the 95th percentile orientation difference below 2e-6
degrees. No sign reversals were observed on this sample. A separate
nearly planar ramp with weak oblique modulation had 8,925 of 8,925
samples below the gap threshold. The native maximum absolute eigenpair
residual against the reference fields was 8.85e-16 or less. The maximum
absolute eigenvalue difference from structure-tensor was 7.21e-9, above
the ordinary Float64 budget. On a constant 5 × 6 × 7 image the reference returned 630 nonfinite vector components,
while native Jacobi returned a finite basis. Near-tied eigenspaces and
sign conventions need separate consumer decisions. Noise injection and
its dtype promotion remain in qim3d.

## Reproduce

Use the matching release library in CHUNKPROCESSING_LIB. For the public
probe, put the development qim3d branch and this repository on PYTHONPATH.
The comparison programs are opt-in. The 32-bit policy flag below selects
the measured SciPy behavior on this machine.

```sh
cargo build --release --locked -p chunkprocessing-ffi
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -B reference/qim3d/analysis.py --saturate32
python -B benchmarks/analysis.py
PYTHONPATH="../qim3d:.:$PYTHONPATH" python -B benchmarks/analysis.py --consumer
```

The timing script uses POSIX getrusage for peak RSS and skips the tensor
timing subprocesses on Windows. The numerical tests are portable.
