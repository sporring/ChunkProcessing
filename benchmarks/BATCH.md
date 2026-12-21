# UInt16 convolution, batched maximum and bounded streams

Measured on Apple M1, macOS arm64, Rust 1.100.1 release defaults, .NET 10, Python 3.12.16 and NumPy 2.5.5. The candidate extends ChunkProcessing `d34fbdd`. Each kernel used one worker. These are local results. Keep client defaults unchanged pending application tests.

## Fixed UInt16 3D convolution

The [one-plane comparison](convolution_u16.py) invokes the StackProcessing C++ export and Rust through ctypes. Each reads the same independently allocated UInt16 planes and signed fractional Float32 cube. Each computes one full center XY plane from all k input planes. Use one preallocated destination per route and alternate call order. Compare every output after every pair. Times exclude preparing the pointer tables, I/O and .NET pinning. [Raw times](results/m1-u16-plane.csv) include first use, two further warm-ups and seven measured calls per route. The table shows the 256 × 256 case in milliseconds.

| Kernel | C++ first | Rust first | C++ median | Rust median | Ratio |
|---|---:|---:|---:|---:|---:|
| 3³ | 1.901 | 0.181 | 1.917 | 0.183 | 10.46× |
| 5³ | 8.010 | 0.803 | 8.299 | 0.815 | 10.18× |
| 7³ | 26.495 | 2.235 | 26.468 | 2.171 | 12.19× |
| 11³ | 106.300 | 8.180 | 107.029 | 8.287 | 12.91× |

The [independent numerical check](../reference/stackprocessing/u16.py) matched all 410,638 samples, including clipped Z, non-cubic kernels, successive typed X/Y/Z passes, overflow and a rounding case that distinguishes fused multiplication from separate operations. The checked StackProcessing checkout was `597b5a66`. The existing Release liblowlevel.dylib had SHA-256 `d8feaeb1524a8f2ad698d6f75e65e86d2dbca1f9aed1532e25a92cc83f8f1f18`. Recheck the [arithmetic profile](../spec/operations/convolution-3d.md#uint16-fixed-plane) on every compiler target. The allocation counter verified zero heap allocations inside the Rust plane call. Each worker uses a fixed 512-byte partial-sum array.

## Maximum over dense volumes

The historical comparison ran the old Python sliding plane loop and the new maximum wrapper against **the same native binary**. Both borrow the input and write into a preallocated, pre-touched result. Neither path copies pixels into a staging buffer. Each batch uses one call, down from Z calls. The dense path also avoids resolving slab boundaries. Times include Python dispatch. The plane control omits the original Python preflight checks.

Each shape runs in four fresh processes in plane, batch, batch, plane order. The [raw data](results/m1-maximum-batch.csv) record identical full input and output hashes for each shape. First times average two observations per route. Medians use 14 warm samples per route after excluding the first call and two more warm-ups in each process. RSS is the higher process peak in MiB for each route including Python and NumPy. Times are milliseconds.

| Z × Y × X | Plane first | Batch first | Plane median | Batch median | Ratio | Plane / batch RSS |
|---|---:|---:|---:|---:|---:|---:|
| 512 × 16 × 16 | 1.921 | 0.460 | 1.787 | 0.414 | 4.31× | 41.1 / 41.1 |
| 32 × 64 × 64 | 0.360 | 0.153 | 0.303 | 0.136 | 2.23× | 41.1 / 41.2 |
| 64 × 96 × 128 | 0.995 | 0.512 | 0.956 | 0.498 | 1.92× | 43.9 / 43.8 |
| 31 × 65 × 97 | 0.364 | 0.178 | 0.322 | 0.157 | 2.04× | 41.1 / 41.2 |
| 128 × 256 × 256 | 6.686 | 4.782 | 6.395 | 3.863 | 1.66× | 73.4 / 73.1 |
| 256 × 512 × 512 | 38.422 | 35.590 | 36.877 | 27.081 | 1.36× | 297.2 / 297.5 |

The largest relative gain occurred on the smallest planes. Separate [SciPy checks](../reference/qim3d/maximum_batch.py) matched both dense and uneven slab output for 150 generated shapes. Those timings used the original GIL-holding probe. The [current runner](maximum_batch.py) releases the GIL and checks each dense volume against the stored input and output hashes. The SciPy driver now checks full-volume extrema, median, Gaussian and resize.

## Streaming verification

The [F# test](../bindings/dotnet/stream.fsx) loads the actual StackProcessing Chunk pool. A producer generates 257 × 63 planes and filters with Z weights [1,2,3]. A checking writer holds the first output until a nonblocking enqueue fails on a full two-slot queue. It verifies order, metadata and every output sample. Cancellation is tested independently at this same point.

| Depth | Written | Peak owners | Active bytes | Rented capacity in bytes | Final owners |
|---:|---:|---:|---:|---:|---:|
| 17 | 17 | 7 | 226,674 | 229,376 | 0 |
| 257 | 257 | 7 | 226,674 | 229,376 | 0 |
| 4,097 | 4,097 | 7 | 226,674 | 229,376 | 0 |
| 4,097 cancelled | 0 | 7 | 226,674 | 229,376 | 0 |
| 1,100,000 | 1,100,000 | 7 | 226,674 | 229,376 | 0 |

The long run generated 35,620,200,000 input bytes (33.17 GiB) and balanced 2,200,000 rentals. The seven live owners comprise three inputs, two queued outputs, one held by the writer and one waiting for space. The 224 KiB capacity excludes idle pool reserves and the runtime. Cumulative managed allocations over the long run were 813,607,864 bytes, including host objects. Whole-process peak RSS across the F# session including compilation was 422,363,136 bytes (macOS child resource usage). The test bounds live pixel storage. It does not isolate idle pool memory or prove constant process RSS.

The former Python streaming test has moved to the [native ABI suite](../crates/chunkprocessing-ffi/tests/unit/extrema.rs). At depths 13, 131 and 1,301 it checks short output groups and at most B + 2 source owners for B outputs. Python exposes full volumes only.

## Reproduce

Follow the [binding setup](../bindings/README.md#reproduce) to set CHUNKPROCESSING_LIB and managed. For the optional native comparison set LOWLEVEL to the matching C++ library.

```sh
export LOWLEVEL=../stackProcessing/src/StackProcessing/bin/Release/net10.0/liblowlevel.dylib
python -B reference/stackprocessing/u16.py
python -B benchmarks/convolution_u16.py
python -B reference/qim3d/maximum_batch.py
python -B benchmarks/maximum_batch.py
dotnet fsi --lib:../stackProcessing/src/Chunk --reference:"$managed/ChunkProcessing.dll" --exec bindings/dotnet/stream.fsx --long
```
