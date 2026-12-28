# Where does the single-worker real FFT spend time?

Exploratory measurements on 28 December 2026, Apple M1, macOS 26.7.4,
AC and Low Power Mode off. Development source 1177ceb2, Rust 1.100.1
(default target), RustFFT 6.4.1, RealFFT 3.5.1, Python 3.12.16,
NumPy 2.5.5 and SciPy 1.18.1. The native release-mode development
library had SHA-256
`d099a7853a1c2b8b841bfe61ec574dde0ae832a1064acb43f0261bbfa34245ac`.
These controls are independent of the manuscript campaign.

For the subsequent development changes, see [the three FFT experiments](phases.md).

## Measurement

Use the [manuscript fixture](../../layout/study/external_fft.py).
Both libraries transform every axis of a contiguous Float32 cube with
one worker, keep the nonredundant X half in Complex64 and normalize
the inverse. Times exclude validation, input construction and explicit
planning. Visit 0 warms up, then take the median of visits 1–4 per
process and the median of three process medians, independently per column.
Raw times are ns. Per-axis medians need not sum to the median total.

[Binding controls](calls.csv) use separate processes per method and
size. ChunkProcessing reuses the plan, scratch and output buffers.
Public SciPy allocates its outputs inside the timer. The private
DUCC calls supply both outputs. The split control executes X real,
Y complex and Z complex separately, with the same full inverse as
the other DUCC control. Only the split control records per-axis times.
All round trips checked every voxel. The last spectrum of each process
was checked against a double-precision reference, recomputed after
the destructive inverse when needed. Maximum relative L2 errors were
1.93e-7 forward and 2.91e-7 round trip or smaller. The last public
SciPy 512³ launch was noisy, including a 1.06 s inverse. All visits
are retained.

[Axis controls](axes.csv) time a Rust harness that extracts the actual
gather function from the checkout and links against the same RustFFT
and RealFFT builds. The variants specialize full groups of adjacent
signals for dense storage, with individual transforms for leftovers.
They keep X and all numerical kernels unchanged. Each launch tries
every method, rotating the order after warm-up. Every spectrum and
inverse matched the extracted baseline bit for bit, including tails
in the Y pass. Each baseline also passed the full round-trip relative
L2 limit of 2e-5. The contiguous control times the same number of
complex 1D transforms as one Y or Z pass, laid out consecutively.
It isolates a different access pattern and cannot replace either pass.
Scratch counts include the forward row. All preserving inverses also
use a 64.5 or 514 MiB spectrum copy. The harness keeps extra validation
arrays outside timing and is unsuitable for peak RSS comparisons.

## Warm times

Binding times include Python dispatch. The private control supplies
destination arrays to SciPy's backend.

| Method | 256³ forward / inverse (ms) | 512³ forward / inverse (ms) |
|---|---:|---:|
| ChunkProcessing, preserve | 70.62 / 72.85 | 598.67 / 618.19 |
| ChunkProcessing, consume | 73.63 / 72.99 | 605.56 / 603.08 |
| SciPy, public | 40.87 / 56.23 | 347.92 / 479.66 |
| DUCC, preallocated | 42.81 / 55.91 | 341.26 / 451.62 |

Rust diagnostic, preserving the spectrum in all cases. The last column
shows reusable line and FFT scratch, excluding the spectrum copy.

| Gather | 256³ forward / inverse (ms) | 512³ forward / inverse (ms) | 512³ scratch (KiB) |
|---|---:|---:|---:|
| Production function | 70.86 / 72.57 | 601.82 / 619.73 | 38 |
| Fixed 4 | 58.56 / 60.35 | 512.35 / 533.36 | 22 |
| Fixed 8 | 62.77 / 64.07 | 543.16 / 560.48 | 38 |
| Fixed 16 | 54.98 / 57.05 | 473.79 / 490.58 | 70 |

At 512³ the forward X/Y/Z passes took 148.82/203.76/249.07 ms with
production gathering, 149.05/173.08/151.77 ms with fixed 16 and
102.81/133.77/106.49 ms with split DUCC. The production inverse copy
took 19.84 ms. Changing the dense transfers explains much of the
potential improvement with the existing FFT libraries. These timings
do not isolate SIMD, arithmetic and cache effects individually.
Test odd sizes, independent planes and other CPUs before selecting a
default. The fixed variants change both loop specialization and
handling of the last group.

## Why test 16?

The [SciPy 1.18.1 source distribution](https://pypi.org/project/scipy/1.18.1/#files)
contains the Python/C++ bridge in `scipy/fft/_duccfft`. Inspect
`subprojects/duccfft/ducc0/fft/fftnd_impl.h` around lines 636–741
and 1492–1548. DUCC can process independent signals in SIMD lanes
and adapts group size to stride and working set. Its heuristic considers
byte strides divisible by 4096 and allows groups up to 16. The 512³
Z stride is 512 × 257 × 8 = 1,052,672 bytes, exactly 257 × 4096.
The 256³ Z stride is 264,192 bytes and misses that condition.
This motivated the experiment. No cache miss counters were collected.
DUCC can also write the first complex inverse pass into a temporary,
while ChunkProcessing first copies the spectrum when preservation is
requested. The consuming path can avoid that entire copy.

## Reproduce

From the repository root on macOS with the packages above and a
fresh target directory and the library sources at 1177ceb for these historical binding times, connect AC power and turn Low Power Mode off.
Use an ordinary Python interpreter with assertions enabled.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
base="$(mktemp -d)"
cargo build --locked --release -p chunkprocessing-ffi --target-dir "$base/build"
export PYTHONPATH="$PWD/bindings/python"
export CHUNKPROCESSING_LIB="$base/build/release/libchunkprocessing_ffi.dylib"
python3 -B benchmarks/fft/controls.py "$base/control"
python3 -B benchmarks/fft/axes.py "$base/build/release" "$base/axes"
echo "$base"
```

The runner records AC status before and after each process. Private
SciPy entry points are used only for diagnosis and may change between
versions. No production code, worker configuration or manuscript data
is changed by these scripts.
