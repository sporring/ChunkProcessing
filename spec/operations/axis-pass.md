# Single-axis convolution on borrowed planes

StackProcessing needs synchronous, independently callable passes. All types share the [fixed-plane arithmetic](convolution-3d.md). Preserve original axis order, weights, sign, type and rounding between passes. Keep scale selection, smoothing, composition and scheduling in F#. Older C++ builds may round intermediate products differently.

See the [portable arithmetic and complete overloads](../numerics.md). The original Float32 and UInt16 subset follows.

For Float32 X and Y, the [single-plane overload](keypoints.md) adds
explicit edge replication without changing the table-based zero default.
Rust `convolve_xy_plane_into` and the explicit XY derivative calls use
`types::Boundary`. Accept all [boundary rules](boundary.md), including a finite constant.
The .NET PlaneBoundary values Zero and Replicate retain their original
codes. Reflect, Mirror, Periodic and Constant use the same XY contract.

## Calls

```csharp
enum Axis { X = 0, Y = 1, Z = 2 }
(ulong First, int Count) Native.AxisInputRange(ulong depth, ulong z, Axis axis, int tapCount)
void Native.ConvolveAxisPlaneInto(ulong depth, ulong height, ulong width, ulong z,
    ReadOnlySpan<Plane> planes, Axis axis, ReadOnlySpan<float> taps, Span<float> output)
void Native.ConvolveAxisPlaneInto(ulong depth, ulong height, ulong width, ulong z,
    ReadOnlySpan<Plane> planes, Axis axis, ReadOnlySpan<float> taps, Span<ushort> output)
```

Rust exposes `convolution::required_z_planes(depth, z, axis, tap_count) -> Result<Range<usize>, ImageError>` and `convolve_axis_plane_into(src, z, axis, taps, output)` for the eight Rust [plane types](../numerics.md). Rust accepts a [plane window](../windows.md#full-xy-plane-windows) covering at least the required interval. C and .NET require the exact interval. The [C header](../../crates/chunkprocessing-ffi/include/chunkprocessing.h) maps Axis to signed 32-bit codes, global coordinates and element counts to u64, and the range to first and count. The v1 names are cp_v1_axis_range and cp_v1_convolve_axis_{u8,i8,u16,i16,i32,f32}. Use the existing [status, pinning and alias rules](../bindings.md).

Use positive extents, valid output z, finite taps of positive odd length and finite floating samples with representable partials. X and Y require only plane z. Z needs exactly [max(0,z−r), min(depth,z+r+1)) with r=floor(tapCount/2). Use ascending global Z without gaps, X contiguous, exactly height × width active samples per plane. The caller supplies one disjoint output of the same type and size. Validate lengths, alignment, coverage, aliases and kernel before writing. Each call uses one descriptor per active input and up to 128 Float32 or 64 Float64 partial sums. No conversion image, heap scratch or retained pointers. No input scan for Float32 eligibility.

For a valid output plane, `required_z_planes` returns `ImageError::Kernel`
if the tap count is even or a Float32 slice of that length would exceed
the target's addressable range. The Rust limit is private. Callers can
validate a count without allocating coefficients.

## Arithmetic

Apply [convolution](convolution-3d.md#orientation) along the selected axis. Visit samples in ascending order and pair them with taps in descending order. Clip the support at the physical boundaries only. Discard out-of-domain taps without renormalizing. For example X taps [1,2,3] on [10,20,30] yield [40,100,120].

Use [fused multiply-add](../numerics.md) in the precision selected by the sample type. Write floating results directly. For integer destinations round to nearest even with saturation at the end of the pass and map NaN to zero. A chain reads the previously rounded typed result. Width, clipping and vector length never select a different arithmetic rule. Never select arithmetic by scanning pixels or retry after a failed native call.

## Acceptance

Check finite differences 1–6 on all axes, including the [Y6 and Z6 witnesses](../../reference/README.md#float32-axis-probe). Require exact fused results. Record C++ deviations using the original 1e-6 + 1e-6 × |reference| threshold. Test widths 1, 3, 128 and 131, clipped borders, uneven shapes, singleton axes, odd supports 1–11 and longer Z, independent oversized planes, missing coverage, overlap and partial pin cleanup. Require exact UInt16 samples after each pass of anisotropic chains. At sigma one, radius three, X center for [12070,64950,5757,24685,29366,62365,49555] must be 25501. Y center at width one for [41578,18487,40871,38259,12279,44097,27252] must be 31816. The corresponding historical M1 results were 25500 and 31817. With a fused operation at every tap the unconverted sums are 25500.501953125 and 31816.5. Compare complete chains including managed pinning, warm-up and intermediate buffers separately from correctness tests.

## Short Float32 X passes on x86-64

For three or five taps the default build may select an FMA-enabled version
of the same Rust loop once per validated plane. Require AVX and FMA usable
by the process. Keep a baseline LLVM build for other x86-64 processors and
for the probe control. AArch64 continues to use its normal target. No
change to callers, allocated bytes, scratch, input support or tap order.
This choice does not apply to full 3D convolution or to other axes.

Require bitwise equality including signed zero for all supported inputs,
both clipped and replicated edges, short rows, unaligned subslices and
vector tails. In particular, accumulating −16785408 followed by 4097 ×
4097 must produce 1. Compare both builds against scalar fused sums. Inspect
release instructions and check allocation counts independently of timing.

### Five-tap grouping

For x86-64 macOS builds with the default CPU policy, use grouping for
Float32 X rows at least 512 pixels wide with AVX and FMA. Check width
once for each plane. The cutoff is the smaller width in the repeated
Intel Mac measurement. Throughput on other Intel Mac models and wider
rows remains to be verified. Linux, Windows, other targets and smaller
widths keep the ordinary loop. The comparison feature can force grouping
on other x86-64 FMA targets and shorter rows for controlled experiments.

The grouped loop computes 32 interior Float32 X
outputs at a time (four independent groups of eight). For group start
`j`, read only `src[j..j+36]` within one row and write outputs centered
at `j+2..j+34`. Start each sum at +0 and perform the five ordered FMAs
independently. The existing loop handles remaining interior samples.
Keep both physical edge policies, all other types, three taps and the
baseline without FMA unchanged. No padding, extra passes or heap storage.
At most 32 Float32 sums are live in the grouped loop.

Verify every remainder after zero, one and several groups, offset input
and output, guards and cancellation. Check optimized assembly separately
from numerical tests. Compare the trial with the default build on the
same host, including maximum, packed count and the three-tap control.
Keep grouping out of the default builds where measurements showed a slowdown.
