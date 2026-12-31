# Intel Mac filter findings for M1 · 31 December 2026

**Recommendation for M1: keep both Gaussian smoothing profiles and both
execution routes. Share the inner arithmetic where the numerical contract
matches.** The Intel data supports a separate experiment with guarded FMA.
This handover leaves all integration decisions to M1. No production code,
platform launcher or client was changed for this study.

## Should the two Gaussian paths merge?

There are two decisions inside [Gaussian](../../crates/chunkprocessing/src/convolution/gaussian.rs).

1. **Keep the numerical profiles distinct.** At σ = 1 the compact profile
   uses three Float32 taps per axis and X first. The default uses nine
   Float64 taps, symmetric pairs and X last. Both store Float32 after
   each pass in this study. Even after matching support and order,
   switching to the Float32 arithmetic changed 204,907 of 262,144 output
   bit patterns on 512². Changing only order in Float64 changed 56,627.
   A shared implementation must preserve both sets of results, including
   the distinct integer conversion rules in the [specification](../../spec/operations/gaussian-3d.md).
2. **Keep the dense shortcut and borrowed-window scheduler.** With identical
   default options, the explicit whole-window call and dense call agreed
   bitwise on all three shapes. With AVX + FMA the 9 × 64 × 129 dense
   call took 0.467 ms versus 0.820 ms through the whole-window route.
   Both needed 66,048 bytes of scratch. Routing dense input through the
   window code would lose speed here. The window route also serves
   ownership and partial-output cases the dense shortcut cannot replace.
   This comparison used one whole view. It does not measure fragmented
   input or isolate the cost of any one scheduler step.

The practical place to share work is below scheduling. The
[window X pass](../../crates/chunkprocessing/src/convolution/separable.rs)
already calls [smooth_x](../../crates/chunkprocessing/src/convolution/smoothing.rs)
for compatible paired arithmetic. Keep separate handling of edges and
owners. Reuse an interior loop only when the input spans, coefficient
precision, accumulator, order and store rules agree. Select the target
outside the pixel loop. A unified public Gaussian plan already exists.

### Equal-radius controls

Same Float32 volume, 9 × 64 × 129, radius four on each axis, zero exterior.
Times are medians across six single-worker processes. XYZ stores an
intermediate plane and a rolling Z buffer. ZYX needs two planes here.

| Arithmetic and order | Shipping ms | AVX + FMA ms | Workspace bytes | Values differing from default |
|---|---:|---:|---:|---:|
| Float64 ZYX, default | 4.207 | 0.467 | 66,048 | 0 |
| Float64 XYZ | 4.609 | 0.836 | 330,240 | 18,464 |
| Float32 ZYX | 5.634 | 0.533 | 66,048 | 68,448 |
| Float32 XYZ | 5.531 | 0.550 | 330,240 | 69,127 |

The [differences](https://github.com/sporring/ChunkProcessing/blob/084a587/benchmarks/results/cpu/intel-filters-2abec72/differences.csv)
are between intentionally different profiles. Every build matched its
own complete scalar expectation. The maximum absolute difference between
Float32 ZYX and default on 512² was 3.58 × 10⁻⁷. Small differences still
matter when callers expect the specified rounding. The fivefold workspace
difference is specific to this depth and radius.

## Where to test guarded FMA next

The first five rows use 512² Float32 images. The Z row times all nine
planes of the volume above. The last row is a control with existing
runtime dispatch. Ratios are medians of paired process ratios.

| Call | Shipping ms | AVX + FMA ms | Paired speedup | FMA off ÷ on with AVX2 |
|---|---:|---:|---:|---:|
| Gaussian default | 9.999 | 0.841 | 11.78× | 11.57× |
| Gaussian compact | 4.729 | 0.804 | 5.93× | 6.02× |
| Gaussian first X derivative | 9.255 | 0.908 | 10.01× | 10.79× |
| Gaussian second X derivative | 11.433 | 2.662 | 4.23× | 3.98× |
| Y plane pass, nine taps | 6.436 | 0.261 | 24.57× | 26.54× |
| Z plane pass, nine taps | 1.349 | 0.068 | 19.82× | 19.60× |
| X plane pass, three taps | 0.104 | 0.101 | 0.99× | 1.00× |

1. Start with the shared Float64 smoothing and first-derivative work.
   In [caller assembly](https://github.com/sporring/ChunkProcessing/blob/084a587/benchmarks/results/cpu/intel-filters-2abec72/assembly.csv),
   shipping `smooth_x` and `columns` had 9 and 32 static calls to
   `_fma`. The FMA build had no such calls in those symbols and emitted
   packed double FMAs. The second derivative uses a different line
   loop. Its FMA symbol still used scalar double instructions.
2. Test [axis blocks](../../crates/chunkprocessing/src/convolution/axis.rs)
   for Y, Z and longer X separately. Nine-tap X on 512² improved 23.18×.
   The short X control changed little. Keep the existing short X route.
3. Before integrating, benchmark the actual guarded candidate on Intel
   and AMD, including dispatch-disabled controls. Check the linked code,
   run M1 comparisons for shared changes and test split owners, wide halos,
   integer stores, singleton axes and all supported boundaries. No new
   path should increase live storage or alter caller-selected semantics.

These are compiler controls, not measured gains from a proposed runtime
patch. AVX2 targeting alone leaves FMA dispatch available for already
guarded operations. No timings were collected on other machines.

## Reproduction and evidence

[Instructions and protocol](intel_filters/README.md) ·
[Builds and Git state](https://github.com/sporring/ChunkProcessing/blob/084a587/benchmarks/results/cpu/intel-filters-2abec72/host.json) ·
[Summary](https://github.com/sporring/ChunkProcessing/blob/084a587/benchmarks/results/cpu/intel-filters-2abec72/summary.csv) ·
[Per-launch medians](https://github.com/sporring/ChunkProcessing/blob/084a587/benchmarks/results/cpu/intel-filters-2abec72/launches.csv) ·
[Raw including warm-ups](https://github.com/sporring/ChunkProcessing/blob/084a587/benchmarks/results/cpu/intel-filters-2abec72/raw.csv)

Intel i5-5287U, MacBookPro12,1, 16 GiB, macOS 12.7.6, Rust 1.101.0,
LLVM 23.1.8. AVX, AVX2, FMA, POPCNT, BMI1/2 and OSXSAVE present.
AC power at 100% charge, no thermal warning, scheduler and CPU speed
limits 100% at setup. Frequency and core placement were uncontrolled.
The 512² default Gaussian speedup ranged from 7.20× to 12.36×.

Branch `version-0.1.1`, revision `2abec72ace431b7b9885332f82a7807d5c063209`,
dirty with the earlier [fixed convolution changes](https://github.com/sporring/ChunkProcessing/blob/084a587/benchmarks/results/cpu/intel-fixed-b6d84e4/README.md).
The crates diff hash was unchanged across this investigation. One worker,
42 cases, six builds, six processes and 13,608 visits including first
and warm-up. Smoothing and axis calls allocated zero bytes during timing.
GaussianPartial allocated two coefficient arrays (144 bytes) in 2D and
three (216 bytes) in 3D per call in every build. These allocations are
separate from caller-owned scratch.
