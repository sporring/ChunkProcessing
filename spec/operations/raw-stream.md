# Sequential raw volume read and write

**Status** — Proposed minimal interchange contract for benchmarks. Benchmark hosts provide the file adapters. The Rust kernel has no file or scheduling dependency. TIFF, Zarr, random access, compression and a public storage API remain future work.

## Format and clients

Input and output each contain one headerless scalar Float32 volume. Supply the positive shape [depth, height, width] out of band. Samples are little-endian IEEE binary32 in ZYX order with X contiguous. No offsets, strides, padding or metadata. Each plane is exactly 4 × height × width bytes. Use distinct source and destination files. Preserve every bit on a copy. The [convolution](convolution-3d.md) variant preserves the shape and representation. Use only finite inputs in the measured cases.

The benchmark uses ordinary file streams around Rust and the pinned StackProcessing stages. Implementations may choose whole-volume reads or bounded windows and must state which they use. Do not infer the behavior of any client's TIFF or Zarr reader from this experiment.

## Ownership and errors

Check the plane byte length, total expected file length and offsets with checked arithmetic before creating the destination. A sample at (z,y,x) starts at byte `4 × ((z × height + y) × width + x)`. Reject empty dimensions, unsupported layout, overflow, length mismatch and aliasing. Require complete reads and writes. Propagate short reads, write failures and flush errors. Treat output as invalid after failure. The harness uses fresh temporary paths and discards failed trials. A future public writer must specify publication and abort separately.

## Region and memory contract

Read full XY planes in ascending Z directly into host-owned buffers. Emit each valid output plane once, in order. With a one-plane Z halo, borrow the previous, current and next planes where present. Read a new plane only after all users of the overwritten buffer finish. Apply zero extension at physical ends without fetching a missing plane. A serial rolling implementation needs up to three input planes and one output. A copy needs one plane. Optional staged controls add up to three more planes. Count runtime buffers and concurrent work separately.

## Evidence

Use the [opt-in runner](../../benchmarks/README.md) with `--convolution`. Check the final copy against the input and the filtered file against the same whole-volume oracle as the memory case. At a 256³ shape each file is 64 MiB. The timer includes opening, reading, processing where applicable, writing and closing. No forced cache eviction or durable synchronization is requested. These timings describe repeated filesystem access with OS caching.
