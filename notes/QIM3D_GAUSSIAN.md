# Gaussian smoothing in qim3d

**Integration note for API revision 5.** ChunkProcessing uses zero outside
the image by default. To preserve qim3d’s default, pass `boundary="reflect"`
explicitly. This note concerns smoothing with derivative order zero.

## What users can already control

In the qim3d working tree based on `2d62cee`, `filters.gaussian` accepts
`mode`, `cval`, `axes`, `radius`, `truncate` and `output` through keyword
arguments. Document these as part of the public interface and use the same
examples for the function and the filter class.

```python
qim3d.filters.gaussian(volume, 1.0)                           # reflect
qim3d.filters.gaussian(volume, 1.0, mode="constant", cval=0)  # zero
qim3d.filters.gaussian(volume, 1.0, mode="nearest")           # replicate
```

Keep the existing four-sigma support, array-axis order and precision when
changing the exterior. Preserve explicit axis order, per-axis modes, fixed
radii, the identity cutoff, output identity and Dask dispatch. With
reflection, indices −1 and −2 on a line of length at least two map to 0
and 1. With nearest extension both map to 0. Test at least radius two to
distinguish them.

## Evaluate nearest-even integer stores separately

Matching integer smoothing currently truncates toward zero after each
pass. In Rust, change only `GaussianNumerics::rounding` to
`Rounding::NearestEven` to measure the effect. This choice needs the same
typed scratch and retains the same intermediate storage. Python does not
yet expose this switch. The `truncate` keyword controls the **kernel
radius**, independently of integer conversion.

For a reflected UInt16 line `[0, 2, 0]` with σ = 1 and explicit radius 1,
set `a = exp(−1/2)`. The normalized weights are `[a, 1, a] / (1 + 2a)`.
The real outputs are approximately `[0.5481, 0.9037, 0.5481]`. Truncation
gives `[0, 0, 0]` and nearest-even gives `[1, 1, 1]`. Neither rule
guarantees conservation of the integer sum. Use floating output to retain
fractional values between passes.

Before proposing a default change, compare both rules against independent
normalized sums on constants, positive and negative ramps, impulses,
singleton axes and anisotropic images. Check integer outputs after each
axis, signed bias, absolute error and the number of changed threshold
decisions. Use SciPy as a separate compatibility measurement. Check that
the selected rule holds across native and fallback paths before exposing
it in qim3d. Keep rounding for derivatives a separate decision.

## Comparison with ITK

ITK's [DiscreteGaussianImageFilter](https://docs.itk.org/projects/doxygen/en/stable/classitk_1_1DiscreteGaussianImageFilter.html)
uses separable Lindeberg discrete kernels. Its [defaults](https://docs.itk.org/projects/doxygen/en/stable/itkDiscreteGaussianImageFilter_8h_source.html)
include image spacing, maximum error 0.01 per axis and maximum kernel
width setting 32. The [zero-flux Neumann boundary](https://docs.itk.org/projects/doxygen/en/stable/classitk_1_1ZeroFluxNeumannBoundaryCondition.html)
extends the nearest sample. ITK also offers a
[recursive filter](https://docs.itk.org/projects/doxygen/en/stable/classitk_1_1SmoothingRecursiveGaussianImageFilter.html).

For comparison, convert physical σ to sample units using each axis spacing
and request `mode="nearest"`. This aligns scale and edge extension.
ChunkProcessing samples a continuous Gaussian on a finite grid, so the
weights can still differ. Compare impulse responses and effective variance
before interpreting timing or rounding differences.

See the [numerical specification](../spec/operations/gaussian-3d.md)
and [Rust checks](../crates/chunkprocessing/tests/separable.rs).
