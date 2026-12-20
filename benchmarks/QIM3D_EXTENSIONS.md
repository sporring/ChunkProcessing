# Whole-array extensions for qim3d

Local Apple M1 arm64, macOS 26.7.4, Rust 1.100.1 release, Python 3.12,
NumPy 2.5.5 and SciPy 1.18.1. Use the [matching build](../bindings/README.md#reproduce)
and run `python -B benchmarks/extensions.py`. The [driver](extensions.py)
alternates call order, compares complete results outside the timer and
retains a first call and the median of five subsequent calls. Native
load and signature setup took 2.978 ms in this run.

Input shape is 64 × 96 × 128. Times in milliseconds include Python
dispatch. CP is ChunkProcessing. The reference is SciPy except for
eligibility checks as described below. Ratio is reference median / CP median.
Single synchronous calls, preallocated destinations, reusable CP plans
and scratch where available. SciPy constructs its filters in each call.
No storage I/O, host dispatch logic, plan construction for reusable CP
plans or allocation of final images in the timed region.

| Operation | CP first | Ref first | CP median | Ref median | Ratio | CP caller scratch bytes |
|---|---:|---:|---:|---:|---:|---:|
| UInt16 linear shear | 24.598 | 65.240 | 21.974 | 56.708 | 2.58× | 0 |
| Float32 Gaussian (0,1,1) | 10.032 | 21.499 | 10.083 | 20.743 | 2.06× | 512 |
| Float32 non-flat erosion | 11.923 | 65.653 | 11.839 | 63.917 | 5.40× | 0 |
| Float32 non-flat opening | 47.715 | 129.236 | 48.812 | 126.289 | 2.59× | 13,824 |
| Float32 cubic zoom, constant | 94.881 | 153.795 | 118.970 | 172.245 | 1.45× | 6,291,456 |
| Float32 cubic zoom, nearest | 168.521 | 192.294 | 147.741 | 173.403 | 1.17× | 12,840,960 |
| Float32 bounds | 0.502 | 0.162 | 0.410 | 0.124 | 0.30× | 0 |
| Float64 bounds | 1.136 | 0.818 | 0.834 | 0.258 | 0.31× | 0 |
| Float32 check and native maximum | 4.785 | 4.588 | 4.521 | 4.269 | 0.94× | 0 |
| Float64 check and native maximum | 6.852 | 7.909 | 8.370 | 7.509 | 0.90× | 0 |

Shear includes NumPy coordinate construction on the reference side.
Direct shear eliminates three Float64 coordinate arrays, 18 MiB in this
case. The Gaussian uses σ=1 on all axes. Replacing per-tap boundary
checks in the interior with contiguous runs brought the mixed derivative
from about 40 ms to 10 ms locally. Non-flat morphology uses 3³ asymmetric
heights. Cubic zoom uses factors 0.75 with prefiltering included for both
implementations. The padded nearest coefficient field is about twice the
size of the constant one for this shape. Caller scratch excludes retained
input, output, small descriptors, Gaussian coefficients, cache keys and
fixed stack blocks. Peak RSS and allocation counts were not measured.

The bounds comparison uses two NumPy reductions on known finite
mixed-sign data without negative zero. Native bounds also return two
exception flags. The two maximum rows include **the same native maximum**
after either scan. NumPy min/max alone cannot identify every negative
zero. Retain the current host checks on their eligible inputs. Use
`float_bounds` selectively if both flags or finite-only extrema are needed.

## Handover

* Pair the adapter using `_native.load_matched(path)`. Only then remove
  the coordinate correction for linear nearest sampling. The reported
  UInt16 result at (4,3,2) is 27735. Prefer `shear_plan` for regular ZYX
  shears. Keep the existing rules for arbitrary borrowed coordinates.
* Try matching finite floating Gaussian derivatives and non-flat
  morphology first. Retain SciPy for exceptional rank inputs, UInt32
  structured morphology and integer votes that can overflow, as described
  in the [contract](../spec/operations/qim3d-extensions.md).
* Use spline orders 2–5 only on eligible Float32/64 images with an
  explicit coefficient budget. Keep integer splines, unsupported modes
  and layouts on the host. Check the real application workload before
  switching dispatch, particularly for small volumes and nearest padding.

The [optional differential sweep](../reference/qim3d/extensions.py) made
4,983 checks, including independent assertions of intentionally different
integer erosion results. It also reports the observed SciPy UInt32
discrepancy. These are local results. Other CPUs, operating systems and
qim3d application pipelines still need verification.
