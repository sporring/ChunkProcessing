# Local .NET and Python checks

Both probes load the same Rust **release** library through the [private C header](../crates/chunkprocessing-ffi/include/chunkprocessing.h). The [contract](../spec/bindings.md) covers UInt16 threshold, [UInt16 neighborhood maximum](../spec/windows.md#maximum-binding-subset) and Float32 or UInt16 3D convolution. The portable Rust crate still forbids unsafe code. Pointer handling is isolated in the separate FFI crate and thin adapters.

The [C# wrapper](dotnet/Native.cs) takes typed spans for threshold, weights and output. For maximum and convolution the caller supplies an ordered span of plane records backed by byte arrays with active byte lengths. The wrapper pins each array, builds descriptors on the stack, invokes Rust once and releases the pins in a finally block. The F# caller keeps responsibility for pool references, metadata and cancellation between calls.

The [spatial methods](dotnet/Spatial.cs) add signed line windows for binary morphology, packed RGB8 split, join and lookup, and magnitude from separate Float32 spans. The [F# probe](dotnet/spatial.fsx) checks the active ranges, overlap handling and shared binary fixtures. See the [bounded ring example and component measurements](../benchmarks/EXTENSIONS.md) for complete managed calls using the StackProcessing pool.

The [byte logic and vector methods](dotnet/Logic.cs) wrap the existing scalar mask and planar Float32 kernels. The [standalone test](dotnet/logic.fsx) runs every byte pair, guard and overlap checks, parallel calls, GC lifetime checks and a warmed managed allocation check. It requires only the matching managed and native builds. Use the [StackProcessing comparison](../reference/README.md#byte-logic-and-planar-vectors) separately when refreshing compatibility evidence.

Call [Native.PlanGaussianAxis](dotnet/Gaussian.cs) once for each StackProcessing sigma and original optional window size, before renting images. Skip passes with `IsIdentity`. An all-identity stage can forward its original owners. Active `Taps` feed the [dedicated axis call](dotnet/Axis.cs) within its 63-tap limit. See [Gaussian planning](../spec/operations/gaussian-3d.md#identity-and-pass-planning).

The [median methods](dotnet/Median.cs) query the clipped Z interval and typed scratch length, then write one full XY plane from borrowed rentals. See the [numerical and ownership contract](../spec/operations/median.md) and [pinning comparison](../benchmarks/MEDIAN.md).

The [axis methods](dotnet/Axis.cs) report the required input planes and compute one typed XY output. The [pointwise methods](dotnet/Pointwise.cs) work on active spans of any chunk depth. The [reductions](dotnet/Reductions.cs) leave accumulator storage and ordering with the caller. See the [StackProcessing comparisons](../reference/README.md#axis-and-pointwise-compatibility) before selecting a route.

The [Python probe](python/_native.py) uses standard-library ctypes with the GIL held. This allows testing the same ABI without a new dependency or a wheel. NumPy strict threshold returns bool and reuses a supplied compatible destination by identity. The Float32 convolution probe takes a bounded list of (global Z, YX array) pairs and a writable YX array. Maximum takes a 3D UInt16 volume, integer size 3 and optional matching output. It makes one native call. The private slab entry point borrows a local list of independently owned ZYX arrays and emits a group of complete XY planes in one call. All require native-endian, aligned, C-contiguous data. The caller must guarantee genuine storage for those views and exclude concurrent mutation. Never pass out-of-bounds stride tricks. Unsupported threshold or maximum inputs return NotImplemented for host fallback. Do not retry a native execution error.

These harnesses leave both client repositories unchanged. They do not install a module in qim3d or a stage in StackProcessing. PyO3, NuGet assets, broader strides and deployment on other platforms remain future work.

## Reproduce

Use a fresh output directory so the first F# process can test the missing-library path. These POSIX commands run from the project root. Requirements are a 64-bit Rust toolchain, .NET 10 SDK, Python with NumPy and the sibling StackProcessing sources. No sibling build or native lowlevel library is needed. The reference comparison additionally uses [qim3d 1.7.0](../reference/README.md#qim3d).

```sh
out=$(mktemp -d)
cargo test --workspace --locked --target-dir "$out/rust"
cargo build --release --locked -p chunkprocessing-ffi --target-dir "$out/rust"
case $(uname -s) in
  Darwin) asset=libchunkprocessing_ffi.dylib ;;
  Linux) asset=libchunkprocessing_ffi.so ;;
  *) asset=chunkprocessing_ffi.dll ;;
esac
export CHUNKPROCESSING_LIB="$out/rust/release/$asset"
dotnet build bindings/dotnet/ChunkProcessing.csproj -c Release --artifacts-path "$out/dotnet"
managed="$out/dotnet/bin/ChunkProcessing/release"
dotnet fsi --lib:../stackProcessing/src/Chunk --reference:"$managed/ChunkProcessing.dll" --exec bindings/dotnet/check.fsx --missing
cp "$CHUNKPROCESSING_LIB" "$managed/"
dotnet fsi --lib:../stackProcessing/src/Chunk --reference:"$managed/ChunkProcessing.dll" --exec bindings/dotnet/check.fsx
dotnet fsi --reference:"$managed/ChunkProcessing.dll" --exec bindings/dotnet/spatial.fsx
dotnet fsi --reference:"$managed/ChunkProcessing.dll" --exec bindings/dotnet/logic.fsx
for script in axis pointwise reductions median gaussian; do
  dotnet fsi --reference:"$managed/ChunkProcessing.dll" --exec "bindings/dotnet/$script.fsx" || exit 1
done
dotnet fsi --lib:../stackProcessing/src/Chunk --reference:"$managed/ChunkProcessing.dll" --exec bindings/dotnet/stream.fsx
python -B bindings/python/test_native.py -v
# Optional upstream wheel comparison
python -B reference/qim3d/check.py
```

[The F# check](dotnet/check.fsx) loads the actual pool and threshold kernel from StackProcessing 27da9d6. The fallback runs in a fresh process because native availability is probed once per managed type. It compares with the frozen threshold fixture. The native run also checks overlapping windows, rejection of a partial pin setup, unexpected aliasing, metadata, cancellation, weak-reference collection and balanced retain/release counts. [Python tests](python/test_native.py) check direct addresses at the call boundary, Boolean bytes, guard values, split and dense input, source preservation and invalid layouts. The optional [qim3d comparison](../reference/qim3d/check.py) runs the original callable on fallback and checks native results against it.

See the [streaming contract](../spec/streaming.md) and [UInt16 checks and benchmarks](../benchmarks/BATCH.md) for the optional long stream, C++ comparison and SciPy oracle.

See the [opt-in timing comparison](../benchmarks/BINDINGS.md) for what the boundary costs on one host.
