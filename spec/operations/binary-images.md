# Binary images

A pixel has two logical values independent of storage. The existing byte,
NumPy Boolean and [directional morphology](binary-morphology.md) contracts
remain available. This opt-in path addresses the StackProcessing trial
(713b95f3 plus local edits) and whole-array qim3d adapters (9c7e45b).
All processing is synchronous and single-worker. Borrow only for a call.
No storage ownership, graph rewriting, scheduling or format selection.

## Representation and operations

Rust `BinaryView` and `BinaryViewMut` borrow dense whole active rows,
constructed by `bytes(slice, width)` or `packed(slice, width)`. The logical
width in pixels is positive. All leading axes flatten into a positive row
count. The caller preserves their shape. Byte inputs interpret nonzero as
true. `BinaryView::canonical` additionally checks every byte is 0 or 1
for explicit admission of StackProcessing masks. Byte outputs are 0 or 1.
Packed rows have ceil(width/64) native-endian UInt64 words. X maps to bit
x % 64 in word x / 64. No carry between rows. Reject nonzero high padding
on input. Overwrite padding with zero even for NOT. A packed destination
may contain poison on entry. Exact active spans exclude pool slack.

* `src.copy_into(dst)` converts between representations or copies equal
  layouts. `src.count()` returns the exact UInt64 foreground count.
  `src.logic_into(op, rhs, dst)` applies intensity::Logic (AND, OR, XOR,
  difference A AND NOT B). `src.not_into(dst)` complements logical values.
  Logic requires a common layout. All require matching logical extents.
* `dst.threshold_into(src, level, comparison)` and
  `dst.compare_into(a, b, relation)` use existing exact scalar comparisons.
  For packed output use ≤1024 bytes of local mask scratch and no conversion
  image. Expose UInt16 producers in the first bindings. Other pointwise
  operations use constant scalar scratch. No heap allocations in kernels.
* `line.apply_packed_into(op, planes, width, z, dst)` takes a
  `PlaneWindow<u64>` with physical dimensions [depth,height,words per row].
  Logical width is independent. Same global Z, signed taps, clipped
  support, per-pass zero exterior, ordered plans and radii 0–32 as bytes.
  Radius 0 has no passes. Check padding on required planes only.
* Check dimensions, lengths, arithmetic, input padding, operation codes,
  descriptor order, alignment and writable separation before mutation.
  Invalid calls leave output unchanged. Read-only inputs may alias.
  Use checked active lengths. A row [1,0,1] packs to 5, NOT yields 2.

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

## Resident directional morphology

`packed_zonohedral_into([depth,height,width],src,filter,radius,dst,scratch)`
runs a complete directional plan on a dense packed ZYX array. Python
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
