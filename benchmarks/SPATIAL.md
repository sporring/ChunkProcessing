# Whole-volume spatial operations

Local Apple silicon arm64 release trial, Python 3.12, NumPy 2.5.5,
SciPy 1.18.1. Use the [matching build](../bindings/README.md#reproduce),
then run `python -B benchmarks/spatial.py`. The [driver](spatial.py)
alternates call order, compares outputs and reports the first timed call
and median of five subsequent calls. This is a local integration signal.
System load varied across runs. Recheck on target hardware.

One synchronous caller, 64 × 96 × 128 UInt16 values in [0,255], seed 42.
Mask values below 32. Reuse plans, coordinate arrays, scratch and array
destinations. Include Python dispatch. Both slice routes construct a new
list. The table-only row has no direct SciPy timing. Slice materialization
was checked once before timing. Times are milliseconds.

| Operation | CP first | SciPy first | CP median | SciPy median | SciPy / CP | CP auxiliary bytes |
|---|---:|---:|---:|---:|---:|---:|
| Label 6 | 9.65 | 15.08 | 4.90 | 11.94 | 2.44× | 1,572,868 |
| Label 18 | 6.43 | 22.84 | 6.80 | 22.26 | 3.27× | 1,572,868 |
| Label 26 | 9.36 | 24.41 | 9.25 | 26.10 | 2.82× | 1,572,868 |
| Box tables | 3.02 | — | 2.50 | — | — | 0 |
| Boxes including Python slices | 23.11 | 7.92 | 10.13 | 9.22 | 0.91× | 295,372 |
| Exact distance | 37.20 | 158.21 | 26.30 | 128.67 | 4.89× | 3,072 |
| Linear sampling, nearest exterior | 97.32 | 124.76 | 31.93 | 73.81 | 2.31× | 0 |
| Linear zoom to half size | 3.10 | 8.41 | 3.11 | 7.72 | 2.48× | 0 |
| 17° rotation, expanded YX | 22.82 | 55.87 | 28.91 | 66.46 | 2.30× | 0 |
| Gaussian σ=1, UInt16 to Float32 | 31.33 | 51.06 | 20.70 | 44.23 | 2.14× | 512 |

Auxiliary bytes are explicit caller workspace, excluding inputs, results,
small descriptors, filter taps and fixed stack blocks. They do not measure
peak RSS. The Int32 label image is 3 MiB and the Float64 distance result
is 6 MiB. Dense sample coordinates at index + 0.125 occupy 18 MiB,
borrowed by both implementations. Zoom and rotation generate coordinates
without such a field. Box tables cost 49 bytes per ID on this host and
serve as intermediate storage for the Python slice comparison.

In an earlier trial, evaluating the Gaussian one strided sample at a time
took 51.8 ms versus 20.9 ms for SciPy. Grouping contiguous samples on the
first pass and reusing the existing interior loop improved the relative
timing without increasing caller scratch. Keep the existing same-type
fast path. When qim3d only needs a crop, read the requested bounds directly
where the public contract permits. Recheck end-to-end cost when every
Python slice is needed.

## Mixed Gaussian by axis

Run `python -B benchmarks/spatial.py --gaussian` to isolate σ=1 on X, Y
and Z, then all three. Same shape, seed and protocol as above. The
same-type rows reuse preexisting floating inputs. Converting UInt16 first
would add 3 MiB or 6 MiB of input storage and a full conversion pass.

| Input → output | Axes | CP first | SciPy first | CP median | SciPy median | SciPy / CP | CP scratch bytes |
|---|---|---:|---:|---:|---:|---:|---:|
| UInt16 → Float32 | X | 7.12 | 5.30 | 3.20 | 5.06 | 1.58× | 512 |
| Float32 → Float32 | X | 1.67 | 5.34 | 1.68 | 5.05 | 3.00× | 0 |
| UInt16 → Float32 | Y | 1.85 | 4.27 | 1.81 | 4.33 | 2.40× | 512 |
| Float32 → Float32 | Y | 2.06 | 4.37 | 2.08 | 4.56 | 2.19× | 0 |
| UInt16 → Float32 | Z | 1.74 | 10.98 | 1.81 | 11.10 | 6.14× | 512 |
| Float32 → Float32 | Z | 2.31 | 11.56 | 2.23 | 11.55 | 5.17× | 0 |
| UInt16 → Float32 | ZYX | 9.78 | 20.16 | 9.54 | 20.01 | 2.10× | 512 |
| Float32 → Float32 | ZYX | 5.25 | 21.01 | 5.15 | 20.41 | 3.96× | 98,304 |
| UInt16 → Float64 | X | 3.80 | 5.66 | 3.15 | 4.93 | 1.56× | 1,024 |
| Float64 → Float64 | X | 1.78 | 5.01 | 1.75 | 5.19 | 2.97× | 0 |
| UInt16 → Float64 | Y | 2.12 | 4.88 | 1.91 | 4.38 | 2.29× | 1,024 |
| Float64 → Float64 | Y | 2.24 | 5.18 | 2.21 | 4.53 | 2.05× | 0 |
| UInt16 → Float64 | Z | 1.84 | 11.58 | 1.86 | 11.63 | 6.24× | 1,024 |
| Float64 → Float64 | Z | 2.85 | 11.03 | 3.12 | 11.54 | 3.70× | 0 |
| UInt16 → Float64 | ZYX | 12.01 | 20.59 | 11.78 | 20.97 | 1.78× | 1,024 |
| Float64 → Float64 | ZYX | 6.14 | 21.43 | 6.39 | 21.27 | 3.33× | 196,608 |

In isolation Y and Z read contiguous groups of X samples and resolve
the reflected row or plane once per block. X uses the scratch line to
hold exact floating input values and resolves individual edge taps only
at the boundary. After the first pass, the mixed implementation preserves
each input line before replacing it. This keeps memory bounded but makes
a later strided axis more expensive than an isolated pass. Recheck both
mixed pairs through qim3d before enabling automatic selection.
