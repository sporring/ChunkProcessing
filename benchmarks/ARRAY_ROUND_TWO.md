# qim3d array revision 2

Tested local changes over ChunkProcessing `b5e344f` against the request in
qim3d `d2d9cc0`. See [the numerical contract](../spec/operations/array-round-two.md),
[integer spline rules](../spec/operations/qim3d-extensions.md#prefiltered-splines)
and [independent acceptance tests](../bindings/python/test_array_round_two.py).
Public dispatch, Dask and fallback remain in qim3d.

## Adoption

Use the paired adapter and library. Check
`getattr(_native, "ARRAY_FILTER_REVISION", 0) >= 2` and require
`lib = _native.load_matched(path)` to return a handle. Use the same
calls as below with that handle first in the private adapter. Reject
unsupported requests before dispatch. Never retry a failed native write.

```python
import numpy as np
import chunkprocessing as cp

a = np.arange(60, dtype=np.uint16).reshape(3, 4, 5)
out = np.empty(a.shape, np.float32)
line = np.empty(max(a.shape), out.dtype)
cp.gaussian_derivative_into(a, 1., out, axes=(2, 0), order=(1, 0), scratch=line)
cp.sobel_magnitude_into(a, out, directional="wide")
p = cp.grey_plan("maximum", a.dtype, size=(4, 3), axes=(2, 0),
                 origin=(1, -1), mode=("wrap", "constant"), cval=7)
p.apply_into(a, out, np.empty(p.workspace(a.shape), p.workspace_dtype))
s = cp.zoom_plan(a.shape, (4, 6, 8), a.dtype, 3, prefilter=True)
s.apply_into(a, np.empty(s.output_shape, a.dtype), np.empty(s.workspace(), np.float64))
```

All integer pairs below cover signed and unsigned 8, 16 and 32 bits.
Use aligned native C-order whole YX or ZYX arrays. Callers may supply
read-only inputs and reusable disjoint writable destinations and scratch.

| Operation | Output and scratch beyond destination |
|---|---|
| Integer splines, orders 2–5 | Matching integer output. One Float64 coefficient field of product(nᵢ+2p) samples with p=0 for constant or 12 for nearest and grid-constant. Applies to zoom, rotation, affine maps and coordinate sampling. |
| Integer-source Gaussian smoothing and derivatives through order 6 | Float32/64 output, one output-typed longest line plus coefficient vectors proportional to tap counts. Selected pass order determines intermediate rounding. |
| Wide Sobel | Float16/32/64 respectively, zero scratch. Request explicitly. Default remains wrap. |
| Extrema and median | Integer inputs can write Float32/64 directly. Use plan.workspace_bytes(shape). Direct extrema use zero, sliding rectangles six source-typed longest lines, median one source-typed vote list. Sparse plans also retain offsets and may build row references proportional to support. |
| Per-axis extrema | Same scalar types including Boolean, rectangular footprints only. Sequence entries follow selected axes. |
| YX objects | Labels Int32 or Intp with matching unsigned parent storage of ceil(N/2)+1 entries. Two Intp box columns per bound plus presence per label. Float64 EDT uses three longest lines. |

## Local evidence

Apple M1 arm64, macOS 26.7.4, Rust 1.100.1 release, Python 3.12,
NumPy 2.5.5, one worker. [Raw CSV](results/array-round-two-m1.csv)
includes singleton and odd shapes. Each case warms once and records
the median of seven complete adapter calls. Reuse supplies output and
work. Fresh allocates both inside timing. Plans and input generation
are outside timing. First call includes library loading. Compare every
output against the reuse result outside timing and check input integrity.
Correctness fixtures run separately.

| Operation | Reuse warm / median ms | Fresh warm / median ms | Work bytes |
|---|---:|---:|---:|
| Wide Sobel | 22.002 / 21.596 | 21.705 / 21.619 | 0 |
| Gaussian partial X | 9.608 / 9.707 | 9.574 / 9.667 | 512 |
| Gaussian smoothing | 6.023 / 6.083 | 6.138 / 5.982 | 512 |
| Cubic zoom to same shape | 91.745 / 92.130 | 91.830 / 92.127 | 6,291,456 |
| Sixth derivative X | 3.892 / 3.984 | 3.922 / 3.912 | 512 |
| Ordered X,Z maximum | 7.268 / 7.395 | 7.233 / 7.233 | 3,072 |
| 3³ maximum | 0.651 / 0.657 | 0.647 / 0.649 | 0 |
| 3³ median | 115.349 / 113.986 | 113.262 / 114.241 | 108 |
| YX distance | 0.383 / 0.325 | 0.326 / 0.323 | 3,072 |
| YX labeling | 0.190 / 0.162 | 0.167 / 0.163 | 24,580 |
| YX boxes | 0.060 / 0.034 | 0.035 / 0.034 | 0 |

Filter inputs are 64×96×128 UInt32 generated with seed 42, except the
Float32 sixth derivative. Gaussian σ=1. Use Float32 filter outputs except
Float64 Sobel and UInt32 cubic. YX uses a 96×128 first-plane mask and
8-connectivity. No adapter image copies or staging casts in these calls.
The spline coefficient field is populated once and transformed in place.
One separate tracemalloc run reports peak traced bytes per call in the
CSV. Reused calls above peaked at 820–2,336 traced bytes. Native heap
allocations, total allocation counts and process RSS remain unmeasured.

A development probe of mixed 3³ maximum through general footprint
iteration took about 73 ms. The final direct path uses the existing
row reductions and converts at the final write. It handles UInt32 values
above 2²⁴ without a Float32 comparison. These measurements do not
establish speedups over public qim3d.

A separate SciPy 1.18.1 check used three 3×3 planes with the last
X column set to UInt32 maximum and other pixels zero. At the center,
wide magnitude and SciPy Sobel X with Float64 output both gave
68,719,476,720. The smoothing weights sum to 4 on each of Y and Z.
SciPy's UInt32 output gave 4,294,967,295. The existing wrap and saturate
magnitude profiles gave 16 and 1. Two UInt8 to Float64 Gaussian probes
on a 3×5×7 array at σ=1 with orders (0,1,2) and (0,0,6) matched SciPy
exactly on this host. Independent expectations govern acceptance.

## Remaining work

Integer derivative outputs stay disabled. A possible bounded scheme
for three active axes in pass order A,B,C computes complete AB planes
for a rolling window on C. Allow at most min(nC,2rC+1) Float64 planes
of nA×nB plus a longest line, tap vectors and plane indices. Resolve
mapped borders directly and permit recomputation at wraps. Round only
the final C result. For two passes one floating plane per independent
slice suffices, and one pass needs no floating image. Review this budget
before adding the path. Explicit exceptional-value rules, strided views
and orders above six remain open. No standalone dtype conversion.

## Reproduce

From the repository root on macOS, adapt the library filename on other
systems. The runner imports neither consumer nor SciPy.

```sh
cargo build --locked --release -p chunkprocessing-ffi
export CHUNKPROCESSING_LIB="$PWD/target/release/libchunkprocessing_ffi.dylib"
python3 -B bindings/python/test_array_round_two.py
PYTHONPATH=bindings/python python3 -B benchmarks/array_round_two.py
```
