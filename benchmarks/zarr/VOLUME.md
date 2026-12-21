# Resident Zarr arrays in qim3d

**Concurrency explains most of the compressed write gap on this M1.** On
the fly scan, Python Zarr took 21.25 ms for Zstd writes with its defaults
and 76.38 ms when limited to one concurrent task. The serial native volume
call took 59.74 ms. Scheduling the existing native block calls from four
host workers brought writes to 19.77 ms. Small differences between concurrent
writers are within the variation to expect from cached local I/O.

Keep scheduling in the host. A single whole-array call reduces Python
work and bounds traversal memory. It does little to change compression time.
For qim3d, try `reader.read_into(dst)` for eligible eager raw reads.
Keep Python Zarr as the default for compressed transfers and writes
pending broader host tests. Use the existing block API when a host already
has a scheduler. StackProcessing controls its own worker and memory budgets.

## Public eager I/O

Warm median milliseconds. Each row uses identical dtype, geometry, codec
settings and input data. The last column is a **benchmark-only** scheduling
experiment with four independent handles and the existing block API.

| Input | Codec | Task | Python default | Python limited | CP blocks | CP volume | CP host ×4 |
|---|---|---|---:|---:|---:|---:|---:|
| UInt16 ramp | Raw | Read | 2.32 | 2.85 | 0.83 | 0.74 | 0.99 |
| UInt16 ramp | Raw | Write | 4.27 | 6.47 | 5.07 | 4.98 | 4.76 |
| UInt16 ramp | Zstd | Read | 2.04 | 2.65 | 0.71 | 0.67 | 0.67 |
| UInt16 ramp | Zstd | Write | 5.20 | 7.65 | 5.60 | 5.88 | 4.56 |
| UInt16 ramp | Blosc | Read | 3.55 | 4.31 | 1.74 | 1.84 | 1.54 |
| UInt16 ramp | Blosc | Write | 4.27 | 7.25 | 5.87 | 5.20 | 4.32 |
| Fly | Raw | Read | 5.25 | 7.59 | 2.78 | 2.59 | 2.17 |
| Fly | Raw | Write | 10.88 | 20.14 | 14.60 | 14.09 | 10.50 |
| Fly | Zstd | Read | 7.88 | 19.45 | 14.04 | 13.69 | 4.70 |
| Fly | Zstd | Write | 21.25 | 76.38 | 59.32 | 59.74 | 19.77 |
| Fly | Blosc | Read | 6.71 | 13.09 | 7.49 | 7.34 | 2.91 |
| Fly | Blosc | Write | 16.67 | 46.83 | 36.06 | 36.00 | 15.99 |

[All 540 observations](volume-m1.csv) include first and warm-up times, CPU
seconds per wall second and encoded payload bytes. Median CPU/wall on fly
Zstd writes was 4.00 for Python default, 0.91 for Python limited, 0.93 for
CP volume and 3.17 for CP host ×4. This measures process CPU use, including
background work and I/O waits in the elapsed interval. The ratios and
both concurrency controls support the same explanation.

- UInt16 ramp 64 × 96 × 128, four 32 × 48 × 128 chunks. Fly UInt8
  150 × 256 × 256, sixteen 38 × 128 × 128 chunks including a partial Z edge.
- Zstd level 0, checksum off. Blosc-LZ4 level 3, byte shuffle, dtype size
  2 or 1. The benchmark overrides the Python default compressor in memory
  for raw and Blosc on both sides. Zstd is the unmodified default.
  Raw and Blosc sizes matched across writers. Fly Zstd encoded bytes were
  4,088,071 for Python and 4,087,120 for CP. Ramp Zstd sizes were 518,776
  and 511,462. Pixel results were exact.
- Time `qim3d.io.load` and `qim3d.io.save` including opening, metadata,
  read allocation or new-store creation and ordinary close. Python Zarr owns
  metadata creation in all modes. Per-key replacement semantics differ.
  Rotate order each trial. Keep the first two trials separate and take the
  median of seven more. Check every output after timing, using Python Zarr
  for all writes. Check dispatch, input preservation, dtype and layout.
- Original mode uses Python defaults (async concurrency 10). Limited mode
  sets `async.concurrency` and `codec_pipeline.max_workers` to one.
  Native modes require ChunkProcessing and use the same release binary.
  The runner substitutes only the eager transfer function in memory.
  Host ×4 reuses a Python executor, opens three extra handles inside the
  timed call and assigns disjoint keys round-robin. One native call per
  key, one scratch chunk per worker. No worker pool was added to the library.
- One local machine, cached files, no durability barrier. Absolute times
  differ from the earlier qim3d report. Retest on target storage and CPUs
  before choosing concurrency. No Windows, Linux or cold-storage measurements.

## Packing and file replacement controls

Fly scan, milliseconds for all 16 keys. [Raw observations](costs-m1.csv)
include two initial runs and eleven measured runs. Replay alternating
direct and staged writes from the same pre-encoded payloads into a fresh
set of names in one directory. Verify every file. The gather control runs
qim3d's block traversal with its fill scan and copies, replacing the final
write with a no-op after checking all blocks.

| Codec | Gather | Write directly | Stage and rename | Difference |
|---|---:|---:|---:|---:|
| Raw | 1.40 | 3.77 | 8.98 | 5.21 |
| Zstd | 1.33 | 2.36 | 6.81 | 4.45 |
| Blosc | 1.34 | 2.98 | 7.93 | 4.95 |

These Python filesystem controls estimate scale. They cannot isolate the
exact Rust cost. File replacement is significant for raw writes. Keep it
for per-key failure safety. Eliminating the 16 Python calls and moving
gather/scatter to Rust together made little difference to fly compression.

## Memory and integration

For `_storage._transfer`, the serial replacement after existing host checks is

```python
if writing:
    array.write(volume, skip_fill=not zarr.config.get("array.write_empty_chunks", False))
else:
    array.read_into(volume)
```

Match the wrapper and native library. Update dispatch spies to check one
`cp_zarr_v1_read_volume` or `cp_zarr_v1_write_volume` call with the original
NumPy address and active byte length. Keep guards for oversized chunks,
unsupported metadata, lazy access, fallback and fresh output paths. Treat
failed reads and incomplete stores as invalid. See the [contract](../../spec/operations/zarr.md).

The serial path adds up to 384 KiB of gather/scatter scratch for the ramp
and 608 KiB for the fly scan. Four workers need 1.5 MiB and 2.375 MiB
respectively, plus separate encoded buffers, codec state, handles and the
caller volume. A 4 MiB raw allocation regression test with eight 512 KiB
blocks observed largest Rust requests of 174 bytes on packed writes and
166 bytes on packed reads. Tiled transfers requested 524,288 bytes once
in each direction, with cumulative requests of 529,528 and 527,160 bytes.
These are Rust allocator measurements. They exclude C codec state and RSS.

## Reproduce

Apple M1, macOS 26.7.4 arm64, Rust 1.100.1 release, Python 3.12.16,
NumPy 2.5.5, Zarr 3.4.2, numcodecs 0.17.1. ChunkProcessing base `78da364`
plus this change. The qim3d storage adapter was committed as `5bb1a48`.
Use its environment with tifffile and the included fly sample. Run from
the repository root with [the matching Zarr binary](../../zarr/README.md)
and `CHUNKPROCESSING_ZARR_LIB` set to its absolute path.

```sh
export PYTHONPATH="$PWD:$PWD/bindings/python:$PWD/../qim3d"
export PYTHONDONTWRITEBYTECODE=1
scripts="$PWD/benchmarks/zarr"
work=$(mktemp -d)
(cd "$work" && python -B "$scripts/volume.py" && python -B "$scripts/costs.py")
```

The scripts write `volume.csv` and `costs.csv` to the temporary directory.
They use private qim3d and Zarr helpers for these experiments only.
