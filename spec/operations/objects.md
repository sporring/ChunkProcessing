# Distance, labels, objects and surfaces

See [planar images in Rust](planar.md) for YX labeling, hole filling and distance transforms.

The [borrowed workspace and slab interface](stack-planes.md#banded-signed-distance) supports direct writes to independently owned planes.

**Status** — Draft from the [public API](../stackprocessing.md), StackChunk, StackConnectedComponents, StackObjects, StackMesh and lowlevel.cpp. Follow the [common rules](../README.md#family-specifications). Examples are acceptance cases to verify against the pinned clients.

## Signed distance band

StackChunk 594 and lowlevel.cpp 1785 use a 3D u8 field, zero for background and nonzero for foreground. Require positive integral radius r and emission stride s with s + 2r representable as an Int32 window length. Preserve shape and origins in the f32 result.

For each emitted voxel compute Euclidean center-to-center distance to the nearest opposite class in voxel units. Negate inside the foreground. Emit NaN for no opposite sample or distance **greater than or equal to r**. StackChunk supplies zero planes beyond physical Z ends to C++. The Rust slab interface accounts for this background internally and accepts only real planes. The native XY transform operates on the available rectangle. Adding a zero frame on all six faces changes the answer. A tiled implementation needs up to r neighbors per axis across internal seams.

Budget the reference's two f32 distance volumes over W × H × (s + 2r), line work, input planes and emitted planes. A different scratch strategy needs comparison of the NaN mask as well as finite errors. qim3d watershed uses an unsigned distance transform internally. Keep watershed and local thickness separate.

Check a single foreground voxel in a large zero field with r = 2. Expect −1 at the center, +1 at a face neighbor, √2 at an edge neighbor and NaN two steps away. Add all-zero, all-foreground, r = 1, missing internal planes and s = 0 cases.

## Labels

### Complete images with face connectivity

`morphology::connected_components_into(src, dst)?` returns the
UInt32 count, excluding background. Use the [volume views](../windows.md#operation-signatures)
with `morphology::label_workspace_len(src.shape())?` temporary UInt32 parents
(ceil(N/2) + 1). The source is UInt8. Any nonzero value is foreground.
Use four neighbors on YX images and six on ZYX volumes. Label in first
occurrence order along the array, starting at one, with zero background. Resolve late bridges before returning. Reuse
the global window algorithm. The short call reserves the parents internally.
Use `connected_components_with_workspace_into(src, parents, dst)` for a
caller-owned table and no heap allocation.
For independently allocated inputs use
`morphology::connected_components_windowed_into(window, parents, dst)`
with a contiguous zero-origin destination view covering the entire domain.
Test a late bridge, diagonal contacts, a singleton and insufficient scratch.

### Removing small objects and filling holes

The Rust functions operate on a complete UInt8 mask with a matching,
contiguous, zero-origin UInt8 destination. Both use four neighbors in YX or six in
ZYX and preserve every unselected byte. The inclusive size limit is a
UInt32 from 0 through i32::MAX. Zero leaves the image unchanged.

* `morphology::remove_small_objects(src, limit, dst)` clears nonzero
  components of at most `limit` samples, including those touching a boundary.
* `morphology::fill_holes(src, limit, value, dst)` replaces zero components
  of at most `limit` samples with the supplied nonzero byte. In 2D the
  XY border closes each region, including those at edges and corners.
  Only pixels in the region count toward the limit. In 3D exclude any
  region touching a physical face. A singleton axis in 3D puts every
  voxel on a face.

For example, removing objects with limit 1 maps [7, 0, 3, 5] to [0, 0, 3, 5].
Filling a lone zero at the center of a solid 3×3×3 cube with limit 1
changes just the center. A face-connected opening to the outside keeps it zero.

Append `_with_workspace_into` to either name to pass `labels, parents, sizes`
before `dst` instead of allocating them internally. For N samples use exactly
N UInt32 labels, at least `label_workspace_len(shape)?` UInt32 parents and
as many UInt64 sizes. Append `_windowed_into` for a complete borrowed
window, the same work arrays and an exact-length contiguous output slice.
Neither explicit variant allocates. Reject invalid arguments before writes.
Python `edit_into` and .NET `EditInto` keep their existing dispatch.

### Consumer references

StackProcessing connectedComponents groups nonzero u8 samples with six face neighbors in 3D. Emit u32 labels with zero background. The SAUF implementation labels slabs, resolves unions across Z and retains labeled slabs through stitching. A final ID can depend on a bridge in the last plane.

**Proposed** — Validate positive window size and check label capacity. Budget at least 4N bytes for N retained labels plus equivalence tables and input or require explicit replay/spill. Keep component equivalence, deterministic numbering and presentation order as separate checks. Compare exact public IDs on the pinned input for each supported partition. Establish whether reference numbering changes with window size before promising invariant IDs.

qim3d segmentation.connected_components takes a 3D array, delegates to SciPy with default connectivity 1 and allows other connectivities. Return its ConnectedComponents wrapper including label dtype, count, lazy counts with background, boxes, get_cc, crop and filter behavior. Filtering by size can leave gaps in IDs. Preserve Python numbering even if the partition agrees. Budget mapping and output arrays separately.

Check two diagonally touching voxels, two stems joined in the final slab, all background, and a foreground value of 255. Include non-cubic data and an uneven final slab. Recompute sizes and boxes from the emitted labels.

## Object streams and edits

StackObjects processes 3D components with six or 26 neighbors. Preserve the stream's completion order, label, XYZ coordinates, inclusive extrema and u64 size. Retain active components until closure, flush on end of stream and account for a component spanning the entire input. The consumer owns materialized records after source release. Keep objectSource, file naming, CSV parsing/writing and list construction in the host.

- Paint typed planes with supplied background and foreground (defaults 0 and 1) and explicit dimensions. Reject zero width or height. For cropped painting preserve the object's origin and bounds. Check a translated two-voxel component, an empty plane between objects and round trips through the host format.
- removeSmallObjects sets foreground components of size **≤ maximumVolume** to zero. fillSmallHoles selects inverted binary components or the specified background byte, replacing eligible components by the requested foreground (default 1). Protect components touching either X or Y edge or the first or last physical Z plane. Keep other bytes unchanged. Both use u8 planes and require maximumVolume to fit Int32.
- Account for mutable retained slices as well as active object state (StackObjects 443–629). A borrowed halo suffices for neighbor reads but cannot decide whether a component is complete. Release a destination only when later input cannot change it.

Test components of sizes k and k+1 at limit k, an enclosed hole, a thin escape through the final slice, a corner-only escape for each connectivity and custom 10/20 background/foreground. qim3d label filtering preserves surviving labels. It cannot replace byte editing or exterior detection directly.

## Surfaces and measurements

The [surface extraction contract](surface.md) follows StackProcessing's
six-tetrahedron decomposition. Open extraction is the default.
Use separate boundary caps for visualization. The explicit padded path
retains the reference winding and triangle order. Use [`mesh.surface_area(spacing)`](measures.md) to measure the triangles with XYZ units.
StackProcessing owns streaming, retention, output aggregation and OBJ/STL serialization.

- objectVolume counts strict u8 **0/1** samples and multiplies by physical voxel volume. Two ones with those units give 60. Reject 255 and invalid units. Accumulate checked counts without retaining planes.

qim3d mesh.from_volume can rescale the field and use PyVista with Fortran flattening or PyGEL. Mesh type, coordinate order, enclosed volume, area, size, sphericity and roughness are observable. Preserve its preprocessing and degenerate cases separately. Compare a boundary voxel, constant volume, exact isovalue and shifted origin. A matching voxel count alone says nothing about triangle topology.
