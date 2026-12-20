# Float32 symmetric outer product

The [one-pass .NET call](../../spec/bindings.md#symmetric-outer-product-of-three-float32-components)
was close to the existing SIMD loop at 256² and 1024² on this machine.
The odd-sized plane and the smallest plane favored ChunkProcessing in all
three launches. **Both paths allocated zero managed bytes per warmed call**
for every size. Verify the complete streamed structure tensor in
StackProcessing before retiring its loop.

## One-worker measurements

Apple M1, macOS 26.7.4 arm64, rustc 1.100.1, .NET SDK 10.0.203 and runtime
10.0.7, Release, tiered compilation disabled. The SIMD width was four singles.
The Rust release binary also contained four-lane vector multiplies and a
scalar tail. This observation is specific to this build.

| Plane | F# warm-up µs | Native warm-up µs | F# M samples/s | Native M samples/s | Median speedup | Range |
|---|---:|---:|---:|---:|---:|---:|
| 16 × 16 | 0.478 | 0.348 | 563.9 | 678.7 | 1.20× | 1.14–1.23× |
| 64 × 64 | 10.17 | 8.95 | 425.5 | 493.4 | 1.03× | 0.97–1.19× |
| 256 × 256 | 172.01 | 163.23 | 409.1 | 407.7 | 1.01× | 1.00–1.02× |
| 513 × 257 | 216.90 | 225.16 | 541.6 | 618.5 | 1.11× | 1.07–1.24× |
| 1024 × 1024 | 2986.14 | 3101.85 | 271.2 | 292.4 | 1.00× | 0.93–1.08× |

[Per-launch data](macos-arm64.csv) include a first call, one warm-up
batch and the median per-call time of nine further batches.
Warm-up times above are per call. Each throughput column is the median
of three launches. Speedups are paired within each launch (F# median time
divided by native median time), then summarized across launches. This can
differ from dividing the displayed throughput columns. The first call in
each process at 16² included JIT and, for native, library loading and ABI
checks. First calls ranged from 2.32 to 3.92 ms for F# and 4.83 to 57.38 ms
for native. Timing variation was substantial, especially for large buffers.

The [F# driver](Program.fs) adapts the Vector and scalar tail loop from
[StackProcessing d1cda8f1, StackChunk.fs](https://github.com/sporring/stackProcessing/blob/d1cda8f184d3de83b1d41caf3590bb56babdf93f/src/StackProcessing.Core/StackChunk.fs#L1008)
under MPL-2.0. Both implementations operate on the same nine preallocated
arrays. Each timed native call includes span creation, pinning, P/Invoke,
validation and Rust computation. The driver alternates execution order,
fills destinations with NaNs before each batch and checks every output bit
against scalar products afterwards. A sample means one XYZ triple and
six products, or 36 logical bytes. Logical GB/s excludes cache effects
and write allocation. The driver checks calling-thread allocation deltas.
The [Rust allocation test](../../crates/chunkprocessing/tests/window_allocations.rs)
checks the kernel separately. No gradients, pooling, scheduling, smoothing
or I/O are timed.

## Reproduce from the repository root

```sh
out=$(mktemp -d)
cargo build --release --locked -p chunkprocessing-ffi --target-dir "$out/rust"
dotnet build benchmarks/outer-product/OuterProduct.fsproj -c Release --artifacts-path "$out/net"
bench="$out/net/bin/OuterProduct/release"
case "$(uname -s)" in
  Darwin) asset=libchunkprocessing_ffi.dylib ;;
  Linux) asset=libchunkprocessing_ffi.so ;;
  *) asset=chunkprocessing_ffi.dll ;;
esac
cp "$out/rust/release/$asset" "$bench/"
export DOTNET_TieredCompilation=0
dotnet "$bench/OuterProduct.dll" > "$out/first.csv"
dotnet "$bench/OuterProduct.dll" --reverse > "$out/reverse.csv"
dotnet "$bench/OuterProduct.dll" > "$out/third.csv"
```
