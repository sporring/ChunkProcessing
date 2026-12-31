# Fourier transforms and reusable plans

See [planar images in Rust](planar.md) for YX real and complex Fourier transforms.

Experimental, single worker. Follow [spectral conventions](spectra.md) and
the [memory analysis](../../notes/fft-comparison.md). The test suite retains an
independent transform. Scope is resident Python XYZ and independently
callable .NET XY and Z. No I/O, host scheduling, implicit independent
batches, grids or spatial halos. Use a separate plan for a short transform.

## Layout and mathematics

Use `num_complex::Complex<T>` throughout the public Rust API. Both `types`
and `fft` export `Complex`, `Complex32` (`Complex<f32>`) and `Complex64`
(`Complex<f64>`) in every build. The last type names a storage format.
All current production transforms and spectral helpers take `Complex32`,
including `component_into`, `shift_into` and `conjugate_into`.
Use the same buffers directly between these calls. Verify size 8, alignment
4 and real/imaginary offsets 0/4, no extra allocations and identical
component bits. Python `complex64` and .NET interleaved Float32 remain
unchanged. Retain the independent radix-2/Bluestein transform with Float64
working precision in `tests/support` for benchmarks and tests only.

Logical ZYX shape (D,H,W), positive, X contiguous. Each axis is at most 2³¹−1. Planning needs
memory for transform tables, so check the intended sizes against the
host budget before planning. A real plan maps
Float32 to packed Complex64 (D,H,K) with K=floor(W/2)+1. Preserve W in
the plan since both 4 and 5 give K=3. A complex plan maps Complex64
to the same shape. Store complex values as adjacent real and imaginary
Float32 samples, native order. No shift. Forward uses exp(−2πi k·x/n)
with each axis divided by its own length, unscaled. Inverse uses positive
sign and scales by 1/D on Z and 1/(WH) on XY. Apply X,Y,Z forward and
Z,Y,X inverse. Supply Hermitian-compatible packed spectra for real inverse.
After inverse Z and Y, ignore imaginary residuals at DC and even-width
Nyquist in each X row. Finite, representable inputs and intermediates.

Independent small normalized direct Float64 DFT checks use absolute
plus relative tolerance 1e−5. For larger single-precision cases require
relative L2 below 2e−5 and check zero inputs separately. Check impulses,
phase, constant DC, odd, prime and singleton widths, inverse normalization
and complex inputs with nonzero imaginary parts. For a fixed plan require
equal split and dense results within these bounds, independent of slabs.

## Complex storage shared by the bindings

Each complex sample is eight bytes with four-byte alignment. The real
Float32 starts at offset 0 and the imaginary Float32 at offset 4, both
native endian. Rust `fft::Complex32` names the component precision.
NumPy `complex64` and StackProcessing Complex64 name the pair precision.
Keep X contiguous with no padding between rows. For C stored complex
columns, the first byte of (z,y,x) is `8 * ((z*H + y)*C + x)` relative
to its allocation, with z local to the slab. The float at index 2x in
a row is real and 2x+1 is imaginary.

| Domain | C | Python C-order complex64 | F# Chunk<float32>.Size for b planes | Bytes per plane |
|---|---:|---|---|---:|
| Full complex | W | (D,H,W) | (2W,H,b) | 8HW |
| Real transform, packed along X | K | (D,H,K) | (2K,H,b) | 8HK |

Preserve the StackProcessing logical size (W,H,b) separately from storage.
Its `HermitianPackedComplex64Interleaved(0, W)` means X, which is axis -1
in NumPy. Both W=4 and W=5 need six floats per packed row. Metadata must
select the plan before the call. Length alone cannot validate this choice.
The host passes H×C complex columns for Z, ByteLength in bytes on Plane,
and active Float32 elements in spans. Separate allocations stay separate.
Python only accepts a dense volume. A list of allocations cannot become
one NumPy array by changing the dtype.

The [shared layout fixture](../../tests/fixtures/fft-layout.json) uses
two impulses at (z,y,x) = (0,1,0) and (1,0,1) of amplitudes 1 and A.
At frequency (l,m,n) the result is
`(-1)^m + A*(-1)^l*(-i)^n`. A is 2 for packed and 2+i for full complex.
Compare consecutive floats in both bindings, including imaginary signs,
row and plane transitions. Verify caller addresses and guards.

## APIs

- Rust feature `fft`. For one complete dense volume use
  `fft::forward_real_into(src,dst)`, `fft::forward_real_destructive_into(src,dst)`,
  `fft::inverse_real_into(src,dst)` or `fft::inverse_real_destructive_into(src,dst)`
  for real data. Complex volumes use `fft::forward_into(src,dst)`,
  `fft::inverse_into(src,dst)`, `fft::forward_in_place(data)` or
  `fft::inverse_in_place(data)`. Inputs are `View<T,3>`, outputs
  and destructive inputs are `ViewMut<T,3>`, with T = f32 or Complex32.
  Use the real view to determine W in either direction. A transform starts
  at the view's first sample regardless of global origin. Ignore unused
  capacity. Reject gaps and mismatched shapes with Layout before mutation.
  Each call builds a temporary plan and allocates its direction-specific
  work. Only the preserving real forward adds a W-float row. The preserving real inverse
  reserves a complete writable packed spectrum. Prefer
  `inverse_real_destructive_into` after the last use of the spectrum.
- For repeated transforms or caller-controlled workspace, use
  `fft::Plan::real(shape)` or `fft::Plan::complex(shape)` for a ZYX `Shape<3>`, or
  `complex_1d(length)`. XY uses d=1. `forward_real_into(src,row,work,dst)`
  preserves the input, using a row of W floats.
  `forward_real_destructive_into(src,work,dst)` lends each mutable X row
  directly to the real FFT. It needs no separate row or input copy. Write
  the same packed spectrum as the preserving path to a separate destination.
  The caller retains the storage but cannot rely on its contents after execution.
  Reject a non-real plan, incorrect lengths or short work before any writes.
  Verify bitwise agreement on finite inputs at singleton, odd and even widths,
  guards on all buffers and zero allocations during plan execution.
  `inverse_real_destructive_into(src,work,dst)`
  uses the packed spectrum in `src` for intermediate values and writes the
  normalized real image to the separate `dst` buffer. The caller retains
  both buffers. Treat the spectrum as invalid after execution.
  `inverse_real_into(src,spectrum,work,dst)`
  borrows a read-only packed input and a caller-owned writable spectrum
  of at least DHK complex values. Check the same lengths as the destructive
  path and reject short writable storage with Workspace before mutation.
  Use only the requested prefix. `forward_into(src,work,dst)` and
  `inverse_into(src,work,dst)` preserve complex inputs.
  `forward_in_place(data,work)` and `inverse_in_place(data,work)` transform
  a full complex volume or a dense batch on a one-dimensional plan.
  `forward_1d_in_place(blocks,batch_size,work)` and
  `inverse_1d_in_place(blocks,batch_size,work)` transform
  `batch_size` independent signals. Sample t of signal b is at
  `t * batch_size + b` in the logical concatenation. Blocks are consecutive,
  exclusive and independently allocated. Each holds a positive multiple of
  batch_size complex samples. Check positive batch size and exact coverage
  of length sample positions before mutation (Buffer). Reject a wrong
  plan (Kernel) or short scratch (Workspace). Length one is identity.
  The batch size may change on reuse. For Z, length = D and batch_size =
  H×C. No axis metadata, transpose or additional plans for singleton axes
  are needed for this operation. `forward_work_len()` and `inverse_work_len()` count
  Complex32 scratch elements for the corresponding direction. These exclude
  the row and packed copy used by the preserving real transforms.
- Python `fft_plan(shape, *, real=True)` returns a reusable plan with
  `forward_into(src,out,work=None)`, `inverse_into(src,out,work=None)`
  and explicit `inverse_consume(src,out,work=None)` for exclusive packed
  input. Each returns out. Complex plans also expose
  `forward_in_place(data,work=None)` and `inverse_in_place(data,work=None)`
  for one exclusive writable Complex64 array. Both return data. `workspace_len(inverse=False, *, consume=False)`
  counts flat Float32 elements. Use plain aligned C-order arrays of the
  planned shape and dtype. Accept read-only inputs on preserving calls.
  Omitted work allocates the specified scratch. Use the context manager
  or close(). Mirror the factory in the private adapter with a leading lib.
- .NET `FftPlan.RealXY(height,width)` and `ComplexXY(height,width)` operate
  on a single plane. `RealXYZ(Shape3)` and `ComplexXYZ(Shape3)` use a dense
  volume. `ForwardInto(src,dst,scratch)` and `InverseInto(src,dst,scratch)`
  preserve input. Complex XY and XYZ also offer `ForwardInPlace(data,scratch)`
  and `InverseInPlace(data,scratch)` for exclusive interleaved storage.
  `InverseConsume(src,dst,scratch)` requires exclusive packed
  input. `ComplexZ(depth)` accepts any complete tile via `ForwardZInPlace`
  and `InverseZInPlace` with (data,scratch) or (slabs,columns,scratch,
  planeWorkspace=default). Active spans count floats. Use Plane.Z for
  the first zero-based local Z of each slab. Depth is ByteLength/(8×columns).
  Depths must sum to D. Query Native.PlaneWorkspaceBytes for descriptor
  storage. Dispose the plan after its last use.

## Storage

Plans own immutable transform data independent of caller addresses.
Supply separate scratch per concurrent call. The private ABI takes
Float32 counts, 4-byte alignment. Convert the result of `forward_work_len()`
or `inverse_work_len()` to floats by doubling it. The bindings preserve
real input on forward execution and include W additional real samples.
The destructive forward path is Rust-only. Preserving real inverse additionally needs 2DHK floats
for an explicit writable spectrum, paid only when requested. .NET
ForwardScratchLength, InverseScratchLength and ConsumeScratchLength
report these counts. Check lengths, overlap, alignment, coverage and
ordering before mutation. Reject gaps, overlapping slabs, unsupported
layouts, partial columns and short scratch. Never retry failed execution.
Execution with a reusable plan and supplied workspace uses bounded line
groups and library scratch with no native per-call heap allocation.
Copy no full image for forward or destructive
inverse. Pin active buffers synchronously and release on all paths.

```python
import numpy as np
import chunkprocessing as cp

x = np.ones((3, 5, 7), np.float32)
with cp.fft_plan(x.shape) as plan:
    f = np.empty((3, 5, 4), np.complex64)
    plan.forward_into(x, f)
    y = np.empty_like(x)
    plan.inverse_consume(f, y)
    np.testing.assert_allclose(y, x, atol=1e-5)  # True
```

## Limits of this implementation

- Execution targets 64-bit hosts. The shared build enables RustFFT and
  RealFFT for their planned single-worker transforms and explicit scratch.
  See [notices](../../THIRD_PARTY_NOTICES.md#optional-fft-dependencies).
  The core without the feature still has the earlier dense transform.
- Use aligned native Float32 storage. .NET spans must fit Int32 lengths.
  For Z slab lists the wrapper uses a bounded stack table for small lists
  and a caller-provided descriptor and pin table for larger lists. It pins
  each owner once per call. Native checks compare slab address ranges
  pairwise before any writes. For very deep stacks prefer a dense tile
  spanning all Z or fewer thick slabs to limit descriptor and pinning cost.
- Physical splitting across Z is supported for the Z pass. The host calls
  XY on each complete plane. Arbitrary pitches, partial XY planes, physical
  grids and host spill management are outside these APIs. Callers must
  choose the correct plan for the original spatial dimensions.
- RustFFT and RealFFT may select different decompositions across machines.
  Require the numerical bounds above. Avoid using bitwise equality between
  FFT implementations as an acceptance criterion.

## Rust source organization

Keep the public Fourier entry points together under `src/fft/`.
Export `Complex`, `Complex32`, `Complex64`, `Component`, `component_into`,
`conjugate_into` and `shift_into` directly from `fft` in every build.

Build complex samples in `types` independently of the FFT feature.
`complex_from_cartesian_into(real, imaginary, dst)` pairs the input channels.
`complex_from_polar_into(magnitude, phase, dst)` evaluates
`(cos(phase) * magnitude, sin(phase) * magnitude)` in Float64 with radians.
Both take two Float64 slices and one caller-owned `&mut [Complex32]`.
Round each field to Float32 at the store. Preserve signed zeros on direct
conversion. All three lengths must match, including zero. Return
`ImageError::Buffer` before writing on mismatch. Use a single traversal,
constant scratch and no heap allocation.

The `fft` feature
adds `fft::Plan` and the real and complex transform
functions from [transforms.rs](../../crates/chunkprocessing/src/fft/transforms.rs).
The feature leaves the spectral pair operations available. Keep each
implementation's normalization, complex layout and workspace contract.

## Batched execution

Keep the existing layout, signs, normalization per axis, single-worker
execution and binding contracts. A dense transform can gather complete
signals in fixed-width groups, selecting a width from axis length and
available columns. Bound the group at 16, reduce it for long transforms,
and handle partial groups without padding the physical image. Include the
entire group and backend scratch in the plan query. Re-query after a
build change. Independent allocations retain their logical row order.

On x86-64 cap the portable group at eight for exactly 512-point
strided transforms. This affects batches of at least 16 signals. Use
the same selector for execution and the scratch query, including on
the preserving inverse. With 512 complex elements of RustFFT work the
axis bound is (8 × 512 + 512) × 8 = 36 KiB. Query actual backend work
per direction. A volume uses the maximum over its axes. Retain the
existing groups at 511 and 513 and on Arm. Check widths 15–17,
partial final groups, exact and one-short workspaces, irregular slabs
and equivalent dense calls. Grouping must preserve bits within a build.

For a planned preserving inverse, gather the first active strided axis
(Z or Y) from the input and scatter its normalized result to writable
storage when length is 512–1024 and the complex row stride
is at most 1024. For other passes copy first and work in place. The one-call Rust
real inverse initializes its private spectrum directly from the input
to avoid zero-filling it before writing.
For X alone the real backend needs a mutable input. A preserving complex
inverse can use the destination for intermediate work. Keep destructive and
preserving results equal for a given arithmetic path.

## Internal strided FFT engine

The private `chunkprocessing-fft` crate owns the Y, Z and independent
one-axis passes. The image crate owns view validation, spatial dimensions,
packed layout, pass order and the contiguous X backend. Public calls,
the native ABI and Python and .NET signatures stay unchanged.

- Plan once with `Axis::new(&mut FftPlanner<f32>, length)`. Query
  `work_len(width, inverse)` in Complex32 elements. A reusable variable-width
  plan uses the worst case over widths. A dense pass calls
  `dense(src, dst, width, inverse, work)`. For separate owners use
  `in_place(blocks, width, inverse, work)`. The host validates complete
  row coverage, lengths and workspace before executing any pass.
- With CPU dispatch enabled, specialize macOS AArch64 NEON at lengths
  256 and 512. The M1 independent-plane trial rejected 64 and 128.
  Otherwise use the existing RustFFT batch implementation. Select at plan
  creation. Keep fallback available on this host through a build without
  CPU dispatch. No additional public flags or runtime probing.
- The specialized transform uses four independent complex signals per
  vector with separate real and imaginary lanes in scratch. Coefficients
  come from Float64 sine and cosine rounded to Float32 at plan creation.
  Use radix-4 decimation in frequency, a final radix-2 stage as needed,
  and binary bit reversal during scatter. Normalize each inverse once.
  Pad incomplete vectors with zeros in scratch only. Padding adds no
  samples along the transformed axis. No reading past active rows.
- Use at most 16 complete lines of scratch, shared across batches.
  Preserve four-byte complex alignment, no allocations during application,
  and worker-local workspace. The same signal must give the same result
  across dense, fragmented, tail and full SIMD groups. Match the direct
  DFT and relative L2 bounds above. Recheck all bins against Float64,
  arbitrary complex inputs, the destructive and preserving inverses, and
  the portable build. Keep the 1024-point diagnostic on RustFFT.

### Apple Silicon batch staging

Keep the current fixed-volume workspace query. A variable-width one-axis
plan already reserves 16 lines at the two specialized lengths. For batches
of at least 1024 signals, use that space to gather and scatter 16 at once.
With one block per sample position the extra block visits are expensive
even at smaller widths. Use sixteen from 256 signals in that layout.
Otherwise stage four. Require bitwise equivalence across these policies
for both directions, including tail lanes. A fixed-width volume retains its
2048 crossover even when a larger scratch buffer is supplied. Exercise
255–257, 1023–1025 and 2047–2049 with identical spectra and
reconstructions across grouping strategies.
Check both the active scratch prefix and the caller's guard region.
