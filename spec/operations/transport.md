# Reader and writer contracts

**Status** — Draft from [API 86–151](../stackprocessing.md), StackIO, the [inventory](../../docs/INVENTORY.md#storage-and-surrounding-workflows) and qim3d.io. The [raw stream](raw-stream.md) is the only file experiment here. TIFF and Zarr contracts describe future adapter tests. See [common rules](../README.md#family-specifications).

## Descriptions

StackProcessing owns file discovery, metadata probes, suffix handling, page selection, naming and writer options. StackIO 1207 sorts distinct paths after case-insensitive suffix matching. Preserve the difference between a stack directory and a single volume file. Resolve the ordered page list, then translate Z selections to physical file/page pairs. Keep size and dtype inspection independent of reading the complete pixel volume. Account for metadata lists, which can grow with depth.

**Proposed exchange.** Bind the source shape, sample type, byte order, logical axes, component layout, physical transform if known and a valid region to a borrowed buffer. Distinguish chunk-grid indices from voxel origins. Honor ByteLength, Index and SourceDepth where supplied, including a final short region. Check signed offsets, byte counts and the destination before decode. Let the host choose buffers and retain their owners through every read, kernel and write. Keep cancellation, flush, temporary paths, partial-output cleanup and publication in the host. A failed operation must never advertise a complete dataset.

qim3d load_raw accepts a shape in XYZ, dim_order, dtype, header offset and a memory mapping option. Check the exact file length and preserve mapping lifetime and read-only flags. The narrower benchmark contract uses little-endian f32 ZYX with no header. getNexusInfo inspects dataset type and frame/Y/X axes. Preserve Python h5py datasets, optional metadata, NIfTI proxies, TXRM lazy arrays, VOL/VGI, DICOM and PIL behavior in their host paths. Do not force them through eager raw buffers.

## TIFF stacks

- **Selection.** StackIO 1327–2451 supports scalar slices, thick groups, complete volumes, explicit indices, ranges and random sampling. A nonzero signed step walks toward the inclusive last index. Clamp range endpoints to the final page. Opposite direction yields an empty selection. Explicit indices require bounds checks and preserve repeats. sliceIndicesRandom draws with replacement. Keep seed and ordering policy in the host. Preserve per-route source indices and depth rather than inferring them from output ordinal.
- **Scalar.** Direct types include signed and unsigned 8/16/32-bit integers and f32/f64. Choose the exact reader when available. Write directly at the correct plane offset in a pooled buffer. Only use raw strips for a proven compatible layout. Compression, unsupported strip layout and byte order can require decoding or conversion. Specify each such path independently. A readVolume call can retain the complete volume.
- **Components.** readComplex and readTiffComplex are aliases, as are their thick variants. Preserve [interleaved complex64](spectra.md#representation). Color TIFF can supply packed RGB bytes (3W scalar bytes per row) or three u8 component planes. StackIO 808–878 splits packed input for the vector route. The writer can use packed bytes directly or pack separate planes. Preserve [the existing layout](geometry.md#vectors-and-color) across .NET. A Python channel-last RGB view needs its own strides.
- **Writes.** Preserve page sequence, dimensions, signedness, sample format, component count, selected TIFF options and final depth. Emit only active bytes. Keep strip buffers and any repacking bounded by the chosen batch. qim3d load/save can expose virtual arrays, a selected slicing axis and different stack naming rules. Compare decoded samples and metadata separately from file identity.

**Proposed cases.** Use two files with distinct page markers and a volume of depth five grouped 2+2+1. Select [4,1,1], range 4 through 0 by −2, invalid index 5 and step zero. Check signed extrema, distinct R/G/B ramps, complex phase, compressed and uncompressed strips, truncated last page, a failing write, oversized pools and no retained pins.

## Zarr

StackIO 1049 and 2621 onward select multiscale and dataset, require TCZYX on the scalar route, and select one timepoint and channel. Validate both indices and the scalar type (u8, u16, f32 or f64). The selected spatial field is ZYX. Channel selection alone does not establish packed RGB. qim3d OME export can declare ZYX. Map by axis names, preserve physical units and scales and insert only explicitly justified singleton axes. Keep lazy stores, Dask graphs, requested pyramid level and eager return variants distinct.

| Route | Contract and resource risk |
|---|---|
| Range, thick, aligned | Preserve Z selection, alignment and clipped edge extent. Bound simultaneously decoded storage chunks, emitted planes and codec scratch. Avoid reading the same compressed chunk per plane. |
| Located decoded | Preserve layout and XYZ chunk coordinate. Derive voxel origin from chunk shape. Full chunks can decode into a pool. Partial edges can require copying. The reference enumerates chunk references and filters by T,C **origin**. Characterize chunks spanning multiple T or C values before enabling those layouts. |
| Located encoded | StackIO 3109–3360 carries optional encoded bytes, layout and coordinate. Missing payload is distinct from an empty byte string. The reference writer can skip missing entries. Only pass bytes through when dtype, byte order, chunk geometry, fill semantics and full codec pipeline match. Never expose encoded bytes as samples. |
| Complex and Hermitian | Preserve logical width, packed axis, stored complex width, height, depth and tile origin for range and tiled access. Validate against [spectral layout](spectra.md#representation). Round-trip odd widths separately. |

**Proposed streaming behavior.** Iterate metadata in bounded batches. Decode each required chunk once per resident window. Borrow intersecting row spans including diagonal neighbors. Use the store's fill value for absent chunks under its rules. A missing required borrow is an error. Write only owned output cores. Coordinate partial writes to the same storage chunk through a single owner or explicit read-modify-write. Budget compressed payloads, decoded buffers, metadata, queues and compressor workspaces separately. Keep pyramid resampling, coarsening and halo requirements separate from codec block boundaries.

**Proposed cases.** Use spatial shape (5,7,9) with chunks (2,3,4), two timepoints and two channels with different markers. Check nonzero fill, missing and corrupt chunks, compressed round trips, asymmetric edge reads, a partial update preserving untouched voxels, a stencil at an eight-chunk corner, incompatible passthrough metadata, wrong axes and cancellation. Compare total bytes read and written, peak live decoded bytes and output hashes for full and streaming paths.
