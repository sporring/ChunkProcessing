# Binary images

A pixel has two logical values independent of storage. The existing byte,
NumPy Boolean and [directional morphology](binary-morphology.md) contracts
remain available. This opt-in path addresses the StackProcessing trial
(713b95f3 plus local edits) and whole-array qim3d adapters (9c7e45b).
All processing is synchronous and single-worker. Borrow only for a call.
No storage ownership, graph rewriting, scheduling or format selection.

## Representation and operations

### Logical shape and storage

`BinaryView<'a, D>` and `BinaryViewMut<'a, D>` take `Shape<D>` in
`bytes(data, shape)` and `packed(data, shape)`. The shape specifies 1–4
positive extents in pixels, X last. Byte storage contains exactly
`shape.elements()?` bytes. Packed storage contains exactly
`product(leading extents) × ceil(width / 64)` words. Reject local pixel
count overflow before accessing storage. Both views expose `shape()`.
All binary operands must agree on every axis, even if the same number
of rows and pixels could be reshaped to fit. No allocation or repacking
is needed to borrow either representation.

Byte inputs interpret nonzero as true. For StackProcessing masks,
`BinaryView::canonical(data, shape)` checks that every byte is 0 or 1.
Byte outputs are always 0 or 1.
Packed rows have ceil(width/64) native-endian UInt64 words. X maps to bit
x % 64 in word x / 64. No carry between rows. Reject nonzero high padding
on input. Overwrite padding with zero even for NOT. A packed destination
may contain poison on entry. Exact active spans exclude pool slack.

* `src.cast_into(dst)` and `src.saturating_cast_into(dst)` write the [logical mask values](typed-spans.md) directly into a numeric view.
* `src.copy_into(dst)` converts between representations or copies equal
  layouts. `src.count()` returns the exact UInt64 foreground count.
  `src.logic_into(rhs, op, dst)` applies `types::Logic` (AND, OR, XOR,
  difference A AND NOT B). `src.not_into(dst)` complements logical values.
  Logic requires a common layout. All require matching logical extents.
* `View::compare_into<Dest>(self, rhs: impl ComparisonOperand<T, D, Dest>, comparison: Comparison, dst: Dest)`
  with a `BinaryViewMut<D>` destination writes a byte or packed mask.
  A `ViewMut<u8, D>` also accepts either operand. For [scalar comparisons](threshold.md) it permits
  strided source and destination images. Supply a scalar of type `T` to compare
  every sample with one threshold, or a `View<T, D>` to compare matching
  pixels. For example, `src.compare_into(5, Comparison::Greater, dst)?`
  selects samples above 5. Rust chooses the implementation at compile time.
  The sealed bound lives in `types`. Compare in source precision
  (`T: PartialOrd`, also `Copy` for a scalar). Both forms
  accept the same [six comparisons](threshold.md#rust-comparisons).
  IEEE NaNs satisfy only `Comparison::NotEqual`.
  For `BinaryViewMut`, require contiguous sources at the origin and matching extents on every
  axis. Reject shifted origins (`Bounds`), gaps or shape mismatches (`Layout`)
  before writing. Ignore unused trailing capacity in numerical Rust views.
  The flat native ABI continues to require exact active sample counts.
  For packed output use ≤1024 bytes of local mask scratch and no conversion
  image. A block can span rows when the width is a multiple of 64.
  Otherwise finish each row separately and clear its padding bits.
  Expose UInt16 producers in the first bindings. Other pointwise
  operations use constant scalar scratch. No heap allocations in kernels.
* `BinaryPlaneWindow::bytes(shape, first_z, planes)` borrows independent
  full XY slices of canonical 0/1 bytes. This is a caller precondition, so
  construction checks lengths without scanning the mask. Use
  `BinaryPlaneWindow::packed(shape, first_z, planes)` for low-bit-first
  UInt64 rows. For existing owner tables use `from_byte_owners` or
  `from_packed_owners`. Keep those immutable slices stable during the call.
  Both representations report the global pixel shape and available Z range.
  Only the borrowed planes need local storage.
* `pass.dilate(src, z, dst)`, `pass.erode(src, z, dst)` and
  `pass.apply(src, op, z, dst)` accept either representation. Supply a
  `BinaryViewMut<2>` of the same layout and exact YX shape. Reject mixed
  layouts and mismatched shapes before writes even when lengths agree.
  Dispatch once per call without conversion, repacking, or new scratch.
  Both paths use the same global Z, signed taps, clipped support, zero
  exterior, pass order and radii 0–32. Radius 0 has no passes. Check
  packed padding on required planes only.
* Check dimensions, lengths, arithmetic, input padding, operation codes,
  descriptor order, alignment and writable separation before mutation.
  Invalid calls leave output unchanged. Read-only inputs may alias.
  Use checked active lengths. A row [1,0,1] packs to 5, NOT yields 2.

## Shape validation tests

Exercise ranks 1–4, singleton axes, uneven streamed support and widths
on either side of word boundaries. Reject mismatched axes with identical
storage sizes, invalid lengths, nonzero padding and overflowing local
shapes before any write. Allow a global depth whose volume exceeds the
local address space when each borrowed plane fits. Check exact agreement
with byte morphology, zero allocations and unchanged scratch requirements
for both streamed and resident processing.

## Bindings

.NET `Native.PackMaskInto(mask,width,words)` checks canonical bytes.
`UnpackMaskInto(words,width,mask)`, `ThresholdPackedInto(src,level,width,words)`
(inclusive), `ComparePackedInto(op,a,b,width,words)`, `LogicPackedInto(op,a,b,width,words)`,
`NotPackedInto(src,width,words)` and `CountPacked(src,width)` use spans and
UInt64 widths. `BinaryPass.ApplyPackedInto(depth,height,width,z,planes,output)`
takes the existing ordered Plane descriptors with active ByteLength and a
Span<ulong>. Use InputRange, pin all owners only during the call.
The private C header specifies element counts, including UInt64 plane
lengths in words. Use the existing v1 statuses and Relation/Logic codes.

Python `PackedMask(words,width)` wraps a native contiguous UInt64 ndarray,
ranks 1–4, positive extents. `PackedMask.empty(shape)` explicitly allocates.
Always check logical shapes, including leading axes. Use `pack_mask_into(src,out)`
for NumPy bool only, `unpack_mask_into(src,out)`, strict
`threshold_packed_into(src,level,out)`, `compare_packed_into(a,b,op,out)`
(eq, ne, lt, le, gt, ge), `packed_logic_into(a,b,op,out)` (and, or, xor,
difference), `packed_not_into(src,out)` and `packed_count(src)`.
Return the supplied destination or a Python integer. Existing qim3d
footprints, boundary modes and ndarray return types are unchanged.

Require bitwise equality with byte passes at all radii and an independent
bit oracle for every conversion, predicate and logical operation.
Check singleton dimensions, word and block tails, guard bytes, poisoned
destinations, invalid inputs, overlapping spans and a 14-plane Z pass.
Benchmark complete chains and report conversion overhead separately.

## Storage assessment

Draft upstream requests cover [one-bit TIFF and BigTIFF strips](../../notes/GEOTIFF_RUST_PACKED_BITS.md)
and [packed Zarr Boolean chunks](../../notes/ZARRS_PACKED_BITS.md).

The [TIFF](tiff.md) and [Zarr](zarr.md) adapters currently transport
UInt64 arrays. Writing `PackedMask.words` preserves the words but exposes
ceil(width/64) columns of integers. The host must preserve the logical
width and layout separately. Neither adapter recognizes a packed mask,
validates tail padding or reconstructs its pixel shape.

On macOS ARM64, Python round trips through classic TIFF, BigTIFF and
raw Zarr v3 preserved the UInt64 words of five-row masks at widths
1, 63, 64, 65 and 129. Independent tifffile and Python Zarr reads
confirmed the words. One-bit BlackIsZero TIFF pages reported status 2
and NumPy Boolean TIFF writes were rejected. Zarr `bool` stores were
rejected at open for either direction.

**Proposed interoperability work.** Keep logical dimensions in pixels
and accept explicit packed destinations and sources. Limit temporary
storage to a strip or chunk. Test independent readers and writers,
odd-width multirow masks, nonzero row padding, aligned and misaligned X
chunk origins, missing chunks and codec failures.

* [TIFF 6.0](https://pdfa.org/wp-content/uploads/2020/07/TIFF6.pdf)
  supports bilevel samples. Start with one-bit BlackIsZero strips,
  default FillOrder (high bit first), byte-aligned rows and zero output
  padding. Convert bit order and row alignment without a byte per pixel.
  TIFF PackBits is a compression method. It does not set BitsPerSample.
  The geotiff-rust fork at `39e1615` expands sub-byte samples on decoded
  reads and restricts writes to byte-sized samples or wider. A packed
  strip path in that fork would serve both bindings.
* [Zarr v3 bytes](https://zarr-specs.readthedocs.io/en/latest/v3/codecs/bytes/index.html)
  stores one byte per Boolean. Support this interoperable representation
  first, packing or unpacking within each block. Evaluate true on-disk
  packing separately. The optional zarrs 0.23.15 `packbits` codec and
  Python Zarr 3.4.2 `numcodecs.packbits` use different names and bit
  orders. With only column zero set in two 65-pixel rows, numcodecs
  0.17.1 wrote a leading 6 (unused bits), then 0x80 at payload byte 0
  and 0x40 at byte 8. The second row starts immediately after pixel 65.
  ChunkProcessing starts it on the next UInt64 boundary.

## Resident directional morphology

`Ball::new(radius)?.approximate().apply_packed_with_workspace(src,filter,scratch,dst)`
runs a complete directional plan on a dense packed ZYX array. Rust takes
`BinaryView<3>` and `BinaryViewMut<3>` with matching pixel shapes. Byte
views are rejected by this packed operation. Use `ball.packed_workspace_len(filter, src.shape())`
to size scratch in words. The exact ball uses the same interface.

Python
`packed_zonohedral_into(src, op, radius, out, *, scratch=None)` accepts
dilate, erode, open or close. .NET
`Native.PackedZonohedralInto(shape,filter,radius,src,output,scratch)`
uses the same logical shape and word spans. This explicitly selects the
StackProcessing approximation, independent of Python's existing footprint
plans. Use one synchronous call, no Python loops or interop per plane.
For positive radii require a separate caller-owned packed volume of exactly
the same shape. Alternate output and scratch in plan order so the final
pass always lands in output. For radius zero pass no scratch and copy
identically. Validate all source padding and disjointness first. The
streamed alternative remains the individual .NET or Rust line interface.

### Padding validation lifetime

A Rust packed input view validates every partial source row exactly once
at construction. Reusing the immutable borrow needs no further scan.
Each native binding call constructs a fresh view and checks padding before
writing either output or scratch, including for radius zero. Full words
need no padding inspection. Within that call, every completed pass writes
zero to the unused high bits. A later pass may rely on that invariant
while the caller lends exclusive intermediate storage. Neither output
nor scratch requires initialization. Preserve the existing shapes, exact
word counts, errors and zero heap allocations.

Each public streamed line call checks all required input planes afresh,
including a call that can immediately zero its output at an erosion
boundary. Ignore any unneeded planes in a larger Rust window. No validation
state survives a call. Poisoning the last input row between calls must
cause rejection before any write, even at the same address.

## Packed population count dispatch

In default x86-64 builds, validated spans of at least 16 UInt64 words
use the AVX2 reduction when AVX and AVX2 are available. Short spans
and processors without AVX2 retain the POPCNT path where supported
and the portable reduction otherwise. The cutoff counts active words
across rows, including validated zero padding. No widening of the
borrow, allocation, repacking or approximate counts. All paths return
the same UInt64 sum. AArch64 and portable builds retain their loops.
