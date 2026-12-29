# Whole-array filters and YX measurements

qim3d d2d9cc0, CHUNKPROCESSING_REMAINING.md requests [1](qim3d-extensions.md#prefiltered-splines), 2 (floating
outputs), 3, 5, 7, 8 and 9 (sixth order). Base b5e344f. Extend existing
Python calls, including the private equivalents with leading lib. Keep
the existing matched-export check, with static adapter revision
`ARRAY_FILTER_REVISION = 2`. No client dispatch or .NET changes required.

Nonempty native aligned C-order YX or ZYX. Accept read-only inputs. Return
the identical writable out, or the existing count or boxes tuple. One
synchronous call with the GIL released. Validate all spans, axes, lengths,
overflow and writable separation before mutation. No image staging.

## Filters

* `sobel_magnitude_into(src, out, work=None, *, directional="wide")`
  is opt-in. Keep wrap as default and existing saturate unchanged.
  Rust `derivative::sobel_wide_into(src, rank, dst)` uses
  reflected [-1,0,1] and [1,2,1] along other axes without normalization.
  Signed or unsigned 8/16/32-bit inputs give Float16/32/64 outputs respectively.
  Each signed Int64 direction is bounded by 16 times the input range.
  Sum squares exactly in UInt128, take the Float64 root and round once
  to output precision (nearest even). No direction buffers or scratch.
* `grey_plan("minimum"|"maximum", dtype, size=..., axes=..., origin=...,
  boundary=..., cval=...)` accepts one boundary per selected axis in sequence.
  Same six boundary rules as scalar, including constant in source units. Require
  a full rectangle, reject sparse tuples. Missing axes have width one.
  `Rectangle::apply_ordered(src, op, passes, work, dst)` takes three (axis,Boundary) pairs, full
  permutation with unselected axes last. Preserve typed scalar defaults.
* The same extrema and `median_plan` accept integer sources and Float32
  or Float64 destinations via `plan.apply_into(src, out, work=None)`.
  Keep exact source order through selection, upper median at count/2.
  Convert only the final value. Use the existing source-typed workspace
  query, six longest lines for sliding rectangles, one vote list for
  medians, zero for direct extrema. No mixed compound morphology.
* `gaussian_into` and `gaussian_derivative_into(src, sigma, out, *,
  order, axes=None, radius=None, boundary="reflect", cval=0, scratch=None)`
  accept all six integer sources to Float32/64. Derivatives also retain
  equal floating types. Rust `gaussian_lines_into` and
  `gaussian_derivative_into(src, params, work, dst)` borrow source
  values directly on pass one, including 32-bit integers. Float64 symmetric
  pair or odd difference, farthest first, FMA, typed destination between
  passes, one destination-typed longest line on these paths. Keep existing
  coefficient vectors, no converted volume. Skip zero scales. Require at
  least one nonzero order for derivatives. All skipped derivative axes
  give identity in output precision. Retain pure smoothing validation.
  Orders 0–6 per axis. The normalized sampled sixth kernel at offset x is
  G(x)·(u⁶−15u⁴+45u²−15)/σ⁶ for u=x/σ. Reject higher orders and
  unrepresentable taps before writing. For matching integer destinations use the separate
  [rolling workspace](qim3d-buffers.md#matching-integer-derivatives).
  For finite normalized fixtures at unit scale use absolute and relative
  2e−5 (Float32), 1e−10 (Float64). For smaller scales multiply the
  absolute budget by max(1, product of derivative kernel L1 norms).
  Verify parity, signs, cancellation and exact final integer selections.

## Objects

Extend `label_workspace_len(shape, connectivity)`, `label_into(src,
connectivity, labels, parents)`, `boxes_into(labels, max_label, starts,
stops, present)` and `edt_into(mask, distances, work=None)` to YX with
the [existing types](dense-spatial.md). Use (H,W,1) without moving data.
Connectivity 1/2 maps to 4/8, nonzero foreground, compact IDs in first
occurrence order, parents ceil(N/2)+1. Half-open Intp boxes have two
columns, gaps zero and absent. Float64 EDT uses 3·max(H,W) doubles and
virtual site (−1,0) for all foreground. Verify by direct enumeration.

```python
cp.sobel_magnitude_into(u16, f32, directional="wide")
cp.gaussian_derivative_into(u16, 1., f32, axes=(-1,), order=1)
cp.grey_plan("maximum", u16.dtype, size=(4,3), axes=(2,0),
             boundary=("periodic","constant"), cval=7).apply_into(u16, f32)
```
