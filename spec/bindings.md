# Synchronous CPU binding experiment

Scope is a private, versioned [C interface](../crates/chunkprocessing-ffi/include/chunkprocessing.h) for three kernels. P/Invoke and a temporary ctypes adapter exercise the same release binary on 64-bit hosts. The proposed PyO3 extension, generic execution descriptors, installed packages and client dispatch remain separate work.

## Matching builds

The wrapper, [C header](../crates/chunkprocessing-ffi/include/chunkprocessing.h) and native library form a versioned set. Keep the supported calls and limits fixed for each set and verify the exported functions with the [binding checks](../bindings/README.md) at build and packaging time. A client can select a route from the documented operation, dtype, layout and parameter rules. No runtime `supports(operation)` interface is needed.

Keep the existing missing-library and ABI guards. The experimental Python probe also tolerates an older v1 library lacking maximum. ABI version alone does not establish that all symbols are present. Validate each actual buffer before use. After a kernel starts, propagate errors and discard any partial result.

## Adapter signatures

The [managed wrapper](../bindings/dotnet/Native.cs) exposes synchronous static methods on `ChunkProcessing.Native`. Check `IsAvailable` before calling and deploy the matching native build. Each `Plane(ulong Z, byte[] Storage, int ByteLength)` describes one active rental. Dimensions and plane coordinates are in ZYX order. The method determines the sample type.

```csharp
void ThresholdInto(ReadOnlySpan<ushort> input, ushort level, Span<byte> output)
void MaximumPlaneInto(ulong depth, ulong height, ulong width, ulong z,
    ReadOnlySpan<Plane> planes, Span<ushort> output)
void ConvolvePlaneInto(ulong depth, ulong height, ulong width, ulong z,
    ReadOnlySpan<Plane> planes, ulong kz, ulong ky, ulong kx,
    ReadOnlySpan<float> weights, Span<float> output)
```

The [Python adapter](../bindings/python/_native.py) uses a private library handle. The host resolves public defaults before dispatch. A successful call returns the destination ndarray, allocating only the result when the optional output is omitted. For convolution, `window` is a list or tuple of ascending `(z, plane)` pairs with 2D NumPy planes and `weights` is a 3D NumPy kernel.

```python
threshold(lib, x, level, out=None)
maximum(lib, volume, size, *, output=None)
convolve_plane_into(lib, depth, z, window, weights, out)
```

The header defines the exact C prototypes. Status 0 means success. Invalid request (1) and overlap (2) map to ArgumentException or ValueError. A caught panic (3) invalidates the output and maps to InvalidOperationException or RuntimeError. Fallback is a host decision before execution.

## Behavior

- [Threshold](operations/threshold.md) accepts an active contiguous native u16 span and an equally long disjoint byte span. Empty spans succeed. .NET uses inclusive comparison and u8 values 0/1. Python uses strict comparison and writes 0/1 directly to a writable NumPy bool destination. Require a native, aligned C-contiguous ndarray, rank 1–4, integral Python int level in [0,65535]. An unavailable library or unsupported input returns NotImplemented to the Python caller before writes. An invalid explicit destination raises. Fallback belongs to the caller.
- [Maximum](windows.md#maximum-binding-subset) accepts clipped UInt16 source planes through the same descriptor convention. Python validates the complete volume for overlap before the first plane call.
- [Convolution](operations/convolution-3d.md) emits one XY f32 plane. Require ZYX dimensions and weights, full contiguous XY planes tagged by global Z, in order with exactly the clipped halo. Limit the prototype to odd kernel depth ≤ 11 to bound stack descriptors. Caller guarantees finite image data and representable sums. Validate weights, lengths, coverage, alignment and destination disjointness including the descriptor table before writes. Each plane may have a separate owner. No halo assembly, result copy or pixel scratch. Invalid arguments fail before mutation. An unexpected native failure invalidates the destination.
- The host keeps all storage alive, inputs immutable and the destination exclusive until synchronous return. Rust cannot establish allocation provenance from pointers. .NET uses active byte lengths, retains the actual pooled owners in the F# caller and pins for the call only. Python keeps the GIL and strong references. No concurrent mutation, asynchronous pointer use, or retry after execution starts.
- Verify shared fixture values, equality at the threshold, output addresses, native dispatch, unsupported input fallback, immutable sources, oversized rentals, split planes, physical ends and a missing interior neighbor. Check aliasing, length, alignment and shape failures with guarded destinations. Exercise pin cleanup and balanced F# references on success, exceptions and cancellation between calls. Keep timings outside routine tests.
