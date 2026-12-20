# Single-axis convolution on borrowed planes

StackProcessing cfdd1b93, including the consumer branch's requirements §2, needs a synchronous pass matching the active lowlevel axis kernels. This is a separate numerical contract from [fixed-plane convolution](convolution-3d.md). It preserves the original axis order, weights, sign, type and rounding between passes. Keep scale selection, smoothing, composition and scheduling in F#. The definition below is portable. Compatibility evidence is specific to the tested native build.

## Calls

```csharp
enum Axis { X = 0, Y = 1, Z = 2 }
(ulong First, int Count) Native.AxisInputRange(ulong depth, ulong z, Axis axis, int tapCount)
void Native.ConvolveAxisPlaneInto(ulong depth, ulong height, ulong width, ulong z,
    ReadOnlySpan<Plane> planes, Axis axis, ReadOnlySpan<float> taps, Span<float> output)
void Native.ConvolveAxisPlaneInto(ulong depth, ulong height, ulong width, ulong z,
    ReadOnlySpan<Plane> planes, Axis axis, ReadOnlySpan<float> taps, Span<ushort> output)
```

Rust exposes `axis_input_range(depth, z, axis, tap_count) -> Result<Range<usize>, ConvolutionError>` and `convolve_axis_plane_into([depth,height,width], z, planes, axis, taps, output)` for borrowed slices of f32 or u16. The [C header](../../crates/chunkprocessing-ffi/include/chunkprocessing.h) maps Axis to signed 32-bit codes, global coordinates and element counts to u64, and the range to first and count. The v1 names are cp_v1_axis_range and cp_v1_convolve_axis_f32 or cp_v1_convolve_axis_u16. Use the existing [status, pinning and alias rules](../bindings.md).

Use positive extents, valid output z, finite odd taps of length 1 through 63 inclusive and finite Float32 samples with representable partials. The bound allows longer Z support than the fixed-plane API and caps stack descriptors and simultaneous pins. X and Y require only plane z. Z needs exactly [max(0,z−r), min(depth,z+r+1)) with r=floor(tapCount/2). Use ascending global Z without gaps, X contiguous, exactly height × width active samples per plane. The caller supplies one disjoint output of the same type and size. Validate lengths, alignment, coverage, aliases and kernel before writing. Each call uses at most 63 plane views and 128 Float32 partial sums at a time. No conversion image, heap scratch or retained pointers. No input scan for Float32 eligibility.

## Arithmetic

Apply taps in supplied order as cross-correlation centered at the current sample. Clip the support at the physical boundaries only. Discard out-of-domain taps without renormalizing. For example X taps [1,2,3] on [10,20,30] yield [80,140,80].

* All X passes and width-one Y passes use the mixed rule. Count the contributing taps after clipping. For the first 4 floor(count/4) terms, round product then sum separately in Float32, preserving sequential addition order. For the remaining terms use one fused multiply-add per term.
* Y with width greater than one and all Z use fused Float32 multiply-add throughout.
* Write Float32 directly. For UInt16 round once after this pass to nearest even with saturation and NaN to zero. A chain reads the previously rounded typed result. Preserve the existing fixed-plane Float32 split and UInt16 fused contracts.

Width means the logical image width. A future narrow tile in a wider image must still use the wider image's Y rule. Count clipped taps at physical borders only. This models contraction observed on Apple M1. Check the actual reference binary for each target build before enabling dispatch. Unsupported configurations stay on the original route. Never select arithmetic by scanning pixels or retry after a failed native call.

## Acceptance

Check finite differences 1–6 on all axes, including the [Y6 and Z6 witnesses](../../reference/README.md#float32-axis-probe). Keep the original absolute error limit 1e-6 + 1e-6 × |reference|. Test widths 1, 3, 128 and 131, clipped borders, uneven shapes, singleton axes, odd supports 1–11 and longer Z, independent oversized planes, missing coverage, overlap and partial pin cleanup. Require exact UInt16 samples after each pass of anisotropic chains. At sigma one, radius three, X center for [12070,64950,5757,24685,29366,62365,49555] must be 25500. Y center at width one for [41578,18487,40871,38259,12279,44097,27252] must be 31817. Compare complete chains including managed pinning, warm-up and intermediate buffers separately from correctness tests.
