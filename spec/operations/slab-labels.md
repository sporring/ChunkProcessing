# Six-connected labels across independent planes

Target StackProcessing `6da38c0c`, `StackConnectedComponents.fs`. Preserve
its sequence of local scans, local compaction and remapping, face joins,
global compaction and ordered replay. Apply the same joins at both the
worker and slab boundaries. StackProcessing owns ordering, rentals, file
I/O, worker count and synchronization. Each call is synchronous, takes
constant auxiliary space beyond its arguments and retains nothing.
Python and the dense 6/18/26 routines keep their existing contracts.
This interface covers face adjacency only.

## Calls

In Rust use `chunkprocessing::morphology` with L = u32 or u64. Counts,
offsets and length results are usize. All calls return Result with ImageError.

```rust
slab_parent_len::<L>(shape: Shape<3>) -> Result<usize>
label_plane_into(mask: &[u8], previous: &[L], shape: Shape<2>, used: usize,
                 parents: &mut [L], labels: &mut [L]) -> Result<LabelScan>
merge_label_faces(left: &[L], left_offset: usize, right: &[L],
                  right_offset: usize, parents: &mut [L]) -> Result<()>
compact_labels(parents: &mut [L]) -> Result<usize>
remap_labels(labels: &mut [L], map: &[L], offset: usize) -> Result<()>
```

The .NET Native class exposes concrete uint and ulong overloads.
R and W below stand for ReadOnlySpan and Span. Shape3 is ZYX and Shape2 YX.
Count and offset parameters must fit the managed span index range.

```csharp
int LabelParentLength(Shape3 shape)
bool TryLabelPlaneInto(Shape2 shape, R<byte> mask, R<L> previous, int used,
                       W<L> parents, W<L> labels, out int count)
void MergeLabelFaces(R<L> left, int leftOffset, R<L> right, int rightOffset, W<L> parents)
int CompactLabels(W<L> parents)
void RemapLabels(W<L> labels, R<L> map, int offset)
```

## Numerical and memory contract

1. A local piece has positive dimensions. Supply one contiguous X-fastest
   plane of exactly H×W samples per call. Any nonzero byte is foreground.
   For its first plane use empty previous and used=0. Otherwise pass the
   preceding **provisional** label plane and the returned number of
   provisional IDs. A nonempty all-zero previous plane is valid at count
   zero. Scan left, above and the same XY in previous Z. No virtual border.
   Create increasing IDs starting at 1 for foreground with no predecessor.
   Smaller IDs win every union. Provisional values can differ from F#.
2. Reserve up to 1 + ceil(DHW/2) **elements** per worker. Starts cannot
   be face-adjacent. The bound is attained by a checkerboard. Reject
   unrepresentable extents, sizes or IDs. Only the prefix through used
   must be retained. Slot zero is reserved and set by the first call.
   Roots have zero parent and other entries point strictly downward.
   A new ID overwrites its slot, regardless of pooled contents.
   A rental must hold at least used+1 entries. When fewer than ceil(HW/2)
   additional entries fit, count starts before mutation. Return
   LabelScan::Complete(count) / true on success or
   LabelScan::Insufficient(count) / false if too small. Both counts
   exclude slot zero. On false no write occurs to either span. Grow to
   at least count+1, preserve the old prefix, retry with unchanged used.
   There is no full parent rescan per plane. A full-size rental may still
   need the capacity check near the last checkerboard plane.
3. Compact the exact parent prefix (including zero) once. This consumes
   the forest, leaving a map with map[0]=0. Return the number of roots.
   Remap each plane or contiguous group in place with offset 0. Number by
   first appearance in ZYX order. Background stays zero. Never append
   or merge into a compacted table.
4. To stitch compact pieces, assign each an offset equal to the sum of
   all earlier piece counts. Begin with a separate zeroed parent table
   and clear only newly appended slots as the stream grows. Supply the
   active prefix of length 1 + total through the right piece at each merge.
   Faces are equal positive lengths with corresponding XY positions.
   Local IDs must fit their respective intervals. Join matching nonzero
   positions directly using offset + ID. This requires neither a pair
   buffer nor a new pixel plane. Empty pieces have zero IDs and may
   repeat the preceding offset. The first face must contain the last
   plane of the immediately previous piece. Preserve all earlier unions.
5. After the last possible bridge, compact the global table and replay
   each piece with its original offset. Remap writes zero for zero and
   map[offset + label] otherwise. Use a nonempty active label span.
   Exact dense first-occurrence IDs are required across partitions.
   Global state scales with the sum of local counts. Budget it separately.
   UInt64 storage does not enlarge a .NET Span beyond Int32.MaxValue.

All spans are aligned native-endian, borrowed and initialized. Active
writes must be disjoint from all other spans. Ignore unused rental bytes.
Reject invalid shape, lengths, offsets, writable aliasing and insufficient
existing prefixes before mutation. Forest links are checked when traversed,
and the entire active forest before compaction. Malformed contents such as
an out-of-range previous label, face ID or map index are errors. Discard
mutable state after such an error. Only insufficient new capacity is retryable.
No internal heap, scheduler, conversion image or label widening pass.

## Acceptance

For separate 1×3 masks [1,0,255] and [1,1,1], the first piece has two
objects. The second merges both across the seam. Final planes must be
[1,0,1] and [1,1,1]. Test full and partitioned scans against an independent
six-neighbor flood fill, including empty foreground, checkerboards,
diagonals, long-lived components, singleton axes and partial final pieces.
Check both widths, guards, exact capacity retry, invalid data, overlaps,
zero allocations and large UInt64 lookup values. Compare measured .NET
calls separately from scheduling and spool I/O.

## Source layout

Keep [slab primitives](../../crates/chunkprocessing/src/morphology/labeling_slabs.rs)
beside [whole-domain labeling](../../crates/chunkprocessing/src/morphology/labeling.rs).
Both use the same label types and parent capacity calculation. Rust callers
import both sets of functions from `morphology`.
