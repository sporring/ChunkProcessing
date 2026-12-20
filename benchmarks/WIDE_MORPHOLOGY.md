# Widened non-flat integer morphology

[Opt-in calculation and storage rules](../spec/operations/wide-morphology.md).
Local Apple M1, macOS arm64, rustc 1.100.1 release, Python 3.12 and
NumPy 2.5.5. Run `python -B benchmarks/wide_morphology.py` with the
[matching library](../bindings/README.md#reproduce). No SciPy dependency.

The [driver](wide_morphology.py) uses 64 × 96 × 128 arrays, identical
seeded values in [40,209], asymmetric 3³ integral heights in [−9,9]
and wrap boundaries. This range keeps both profiles exact and comparable.
It checks each complete output against a separate Int64 calculation with
shifted arrays, outside the timer. The [acceptance suite](../bindings/python/test_wide_morphology.py)
also exercises overflow using arbitrary-precision Python integers.

Time in milliseconds per synchronous Python call, one worker. The first
call is the warm-up, followed by five timed calls with alternating order.
Plans, input, destination and caller scratch are prepared before timing.

| Type and operation | Typed first | Wide first | Typed median | Wide median | Typed cache bytes | Wide cache bytes |
|---|---:|---:|---:|---:|---:|---:|
| UInt8 erosion | 18.225 | 13.372 | 17.306 | 13.024 | 0 | 0 |
| UInt8 opening | 72.431 | 54.930 | 71.565 | 55.844 | 3,456 | 27,648 |
| UInt16 erosion | 13.537 | 12.436 | 13.098 | 12.501 | 0 | 0 |
| UInt16 opening | 53.465 | 54.379 | 54.960 | 54.656 | 6,912 | 27,648 |
| UInt32 erosion | 13.371 | 13.448 | 13.084 | 12.206 | 0 | 0 |
| UInt32 opening | 67.752 | 57.350 | 53.923 | 52.287 | 13,824 | 27,648 |

For opening the wide cache holds 27 rows of 128 Int64 values, or
27 KiB. It stays at this size as depth grows. Cache bytes exclude
the input, destination, offsets, heights, row keys and fixed stack
blocks. Allocation counts and peak RSS were not measured. The local
timings show no material slowdown at this shape. These measurements
do not establish performance on other processors or supports.
