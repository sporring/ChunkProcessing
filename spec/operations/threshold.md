# Threshold

**Status** — The [dense bindings](../scalar-types.md) cover ten numeric types including [Int64 and UInt64](integer64.md). Python also accepts Boolean masks. The reference example uses UInt16 input and an integral level in the range 0–65535. This is a pointwise comparison. Threshold estimation is a separate operation.

## Client behavior

| Client | Reference callable | Foreground when | Public result |
|---|---|---|---|
| StackProcessing | `ChunkCore.ChunkFunctions.thresholdToUInt8Chunk<uint16>` | sample ≥ level | UInt8 mask with values 0 and 1 |
| qim3d 1.7.0 | `qim3d.filters.Threshold(level)(input)` | sample > level | NumPy Boolean mask |

At level 256, the samples 255, 256 and 257 produce respectively 0, 1, 1 in StackProcessing and false, false, true in qim3d. Preserve the client shape. The fixture uses dense Z, Y, X order with X contiguous. The F# driver passes dimensions as width, height, depth without reordering samples.

## Region and memory contract

Use `threshold_into(src, level, comparison, dst)` for a complete
`View<T, D>` and matching `ViewMut<u8, D>`. Use
`threshold_windowed_into(window, level, comparison, dst)` for a
`Window<T, D>` and a destination at global coordinates. Both return
`Result<(), ImageError>`. Require the coverage and positive extents
in the [window contract](../windows.md). Reject mismatched shapes on
complete views before writing. A flat chunk of N samples can use extent
`[N]`. Each contiguous intersection is one run even across plane boundaries.
The slice loop is internal and has no spatial assumptions. After origin
and shape checks, one-dimensional views can use this loop directly.
Ignore unused capacity and reject nonzero origins even on this path.

With `let shape = Shape::new([3])?;`, `threshold_into(View::new(&[255, 256, 257], shape)?, 256, Comparison::Greater, ViewMut::new(&mut mask, shape)?)?` writes `[0, 0, 1]` into a three-byte mask. Select the comparison once per slice. Both modes must work at every UInt16 level, including strict comparison at 65535 and inclusive comparison at zero. Require only natural element alignment. Process partial final vectors without reading or writing beyond the slices. Check optimized code generation separately from the portable correctness tests.

For each output interval read only the matching input interval. No halo, reduction or shared mutable state is needed. The caller lends the input and byte mask and specifies the comparison. It writes one 0 or 1 per sample, performs no allocation and requires no scratch buffer. The [private Python adapter](../../bindings/README.md) validates and lends the Boolean destination directly.

The flat binding accepts two empty spans and rejects unequal lengths before any write. Rust views always have positive extents. The safe Rust signature excludes aliasing. The private ABI checks memory ranges before constructing slices. Python requires a finite level in the source range and an integer level for integer samples. See the [level rules](../scalar-types.md) for floating-point and Boolean inputs.

## Evidence

The [fixture](../../tests/fixtures/threshold-u16.json) includes the UInt16 extremes, repeated equality and two planes. The [reference checks](../../reference/README.md) verify each client's own expected result. The [Rust tests](../../crates/chunkprocessing/tests/threshold.rs) check both masks across all flat chunk lengths and verify sentinel bytes around the destination. These tests do not establish end-to-end binding or image I/O behavior.
