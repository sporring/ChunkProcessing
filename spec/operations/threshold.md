# Threshold

**Status** — The [dense bindings](../scalar-types.md) cover ten numeric types including [Int64 and UInt64](integer64.md). Python also accepts Boolean masks. The reference example uses UInt16 input and an integral level in the range 0–65535. This is a pointwise comparison. Threshold estimation is a separate operation.

## Client behavior

| Client | Reference callable | Foreground when | Public result |
|---|---|---|---|
| StackProcessing | `ChunkCore.ChunkFunctions.thresholdToUInt8Chunk<uint16>` | sample ≥ level | UInt8 mask with values 0 and 1 |
| qim3d 1.7.0 | `qim3d.filters.Threshold(level)(input)` | sample > level | NumPy Boolean mask |

At level 256, the samples 255, 256 and 257 produce respectively 0, 1, 1 in StackProcessing and false, false, true in qim3d. Preserve the client shape. The fixture uses dense Z, Y, X order with X contiguous. The F# driver passes dimensions as width, height, depth without reordering samples.

## Rust comparisons

Use `types::Comparison`, also exported at the crate root, for a scalar
threshold or a comparison between corresponding samples. The valid choices
are `Equal`, `NotEqual`, `Less`, `LessOrEqual`, `Greater` and `GreaterOrEqual`.
The source sample is always the left operand. Compare in the source type
using Rust's partial ordering. Signed zeros compare equal. With a NaN on
either side only `NotEqual` passes. These rules apply to whole views,
windowed thresholds, spans and byte or packed mask destinations.

Use `View::compare_into` for a complete image and `Window::compare_into` for
a region. Both use the same scalar comparison loop. Select the input and
destination types at compile time. No threshold image or per-sample dispatch
is needed.

Dispatch once per contiguous run or packed block outside the pixel loop.
The native ABI still distinguishes the 0/1 threshold flag from the six
[.NET relation codes](pointwise-bindings.md). Reject invalid codes before
writing. Python and .NET keep their existing threshold defaults.

## Region and memory contract

Call `src.compare_into(level, comparison, dst)` with a `View<T, D>` and
a matching `ViewMut<u8, D>` at the origin. Both may be strided. For a
`Window<T, D>` receiver, the destination's global coordinates select the
output region. The window may span multiple allocations. For a complete
contiguous source, [binary mask destinations](binary-images.md) also
support packed output or a second image as the right operand. All calls
return `Result<(), ImageError>`. Require the coverage and positive extents
in the [window contract](../windows.md). Reject mismatched shapes on
complete views before writing. A flat chunk of N samples can use extent
`[N]`. Each contiguous intersection is one run even across plane boundaries.
The slice loop is internal and has no spatial assumptions. After origin
and shape checks, one-dimensional views can use this loop directly.
Ignore unused capacity and reject nonzero origins even on this path.

With `let shape = Shape::new([3])?;`, `View::new(&[255, 256, 257], shape)?.compare_into(256, Comparison::Greater, ViewMut::new(&mut mask, shape)?)?` writes `[0, 0, 1]` into a three-byte mask. Select the comparison once per slice. All six operators must work at every UInt16 level, including strict comparison at 65535 and inclusive comparison at zero. Require only natural element alignment. Process partial final vectors without reading or writing beyond the slices. Check optimized code generation separately from the portable correctness tests.

For each output interval read only the matching input interval. No halo, reduction or shared mutable state is needed. The caller lends the input and byte mask and specifies the comparison. It writes one 0 or 1 per sample, performs no allocation and requires no scratch buffer. The [private Python adapter](../../bindings/README.md) validates and lends the Boolean destination directly.

The flat binding accepts two empty spans and rejects unequal lengths before any write. Rust views always have positive extents. The safe Rust signature excludes aliasing. The private ABI checks memory ranges before constructing slices. Python requires a finite level in the source range and an integer level for integer samples. See the [level rules](../scalar-types.md) for floating-point and Boolean inputs.

## Evidence

The [fixture](../../tests/fixtures/threshold-u16.json) includes the UInt16 extremes, repeated equality and two planes. The [reference checks](../../reference/README.md) verify each client's own expected result. The [Rust tests](../../crates/chunkprocessing/tests/threshold.rs) check both client masks across all flat chunk lengths and verify sentinel bytes around the destination. They also exercise all six comparisons over the full UInt16 domain at selected levels and check floating-point special values across layouts.
