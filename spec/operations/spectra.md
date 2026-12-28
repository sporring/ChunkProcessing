# Complex images and Fourier transforms

**Status** — Draft from [API 302–320](../stackprocessing.md), StackFFT, ChunkFunctions 1229 and lowlevel.cpp. See [common rules](../README.md#family-specifications). No equivalent public qim3d transform was identified. Internal use of frequency methods does not require exposing a new Python API.

The [implemented FFT plan subset](fft-plans.md) defines the Rust,
Python and .NET calls. The broader consumer mappings here remain proposals.

## Representation

A full complex64 plane of W × H logical samples occupies 2W × H × 1 f32 scalars, adjacent real then imaginary, X fastest. Check doubling, even storage width, paired shape, depth one and active length. Pass component offsets and strides without transposing the plane. Treat Hermitian packing as a separate domain.

| StackProcessing entry | Sample rule |
|---|---|
| toComplex | Two f64 planes → interleaved f32 real and imaginary parts |
| polarToComplex | Two f64 planes r, θ → f32 pair (r cos θ, r sin θ) with θ in radians |
| real, imag | Extract one component to f32, restoring logical width |
| modulus, length | Euclidean norm to f32 |
| argument, angle | atan2(imaginary, real) to f32 in radians |
| conjugate | Preserve real and negate imaginary, keeping interleaved layout |

Use a distinct destination and constant per-sample work. Check (3,4) → 5, conjugate twice, polar (2,π/2), the signed-zero branch cut, overflow, odd scalar width and mismatched input origins. Freeze rounding and nonfinite behavior against the pinned component helpers before enabling SIMD. Internal complex128 helpers have a separate precision contract.

## Transforms

- **XY.** fft maps a depth-one f32 real plane to full complex64. invFft takes the full spectrum to real f32. fftRealXY returns a SpectralChunk with floor(W/2)+1 complex columns. invFftRealXY requires the original real width and packed axis. Widths 4 and 5 both pack to 3 columns. Validate metadata on every plane.
- **XYZ.** fft3D and fft3DComplexXY use the full XY route. fftXYThenZPlanned reuses plans. fft3DRealXY and invFft3DRealXY use packed XY. Require a positive windowLength. Transform along Z within successive disjoint batches and transform a short final batch at its actual depth. Preserve plane order and match the inverse partition. A whole-depth DFT requires one logical transform across all Z. Ordinary spatial halos cannot join independent spectra.
- **Convention.** Use forward negative exponential, unscaled, DC at zero. The native inverse scales XY by 1/(WH) and inverse Z by 1/batchDepth. Check real-output handling of non-Hermitian full input separately before generalizing.
- **Shift.** fftShift3D moves each full complex sample forward by floor(n/2) modulo n on each logical axis. Shift pairs together. For five Z planes [0,1,2,3,4] expect [3,4,0,1,2]. The F# route shifts XY then reorders Z using temporary storage. The host owns temporary files and cleanup on failure or cancellation.

**Memory and dispatch.** For b planes and K complex columns reserve 4WHb bytes for real storage and 8KHb per live spectral buffer. Account separately for plan caches, native scratch, alignment copies, parallel batches and any retained input. Bound plan count and keep planning time separate from warm transforms. No unapproved backend redistribution. Review [FFTW licensing](../../notes/REVIEW.md#licensing-and-attribution) before choosing a dependency.

**Proposed checks.** Compare small non-square odd/even inputs with a direct f64 DFT, including DC, an off-center impulse for phase, Nyquist, singleton Z and a short last batch. With constant ones and depth 5, window 3, expect DC magnitudes 3WH and 2WH across the two transforms. Verify packed/full agreement, metadata and round trips. Start with absolute and relative tolerances 10⁻⁵ on small normalized inputs, then calibrate by transform size. Reject inconsistent packing and zero window before writing.
