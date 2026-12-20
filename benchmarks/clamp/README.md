# Float32 clamp through .NET

On this Apple M1, both [clamp calls](../../spec/operations/pointwise-bindings.md#extended-float32-clamp)
had very similar ordinary-path throughput at 4,096 samples and above.
Both allocated **zero managed bytes per warmed call**. The pre-change
strict call was substantially slower. It selected a unary operation
inside the sample loop. Selecting the operation before traversal let
the compiler use four-lane comparisons for both APIs in this arm64
release build. This is a local compiler and CPU observation.

## Measurements

Times in µs per call. Warm-up is the first batch after one initial call.
The [raw results](macos-arm64.csv) also record the initial call in ns,
including any first-use library loading, JIT or symbol resolution.

| Active samples | Previous strict median | Strict warm-up | Extended warm-up | Strict median | Extended median |
|---:|---:|---:|---:|---:|---:|
| 256 | 0.295 | 0.063 | 0.058 | 0.064 | 0.058 |
| 4,096 | 4.228 | 0.570 | 0.580 | 0.573 | 0.567 |
| 65,536 | 67.546 | 9.426 | 9.417 | 9.040 | 9.063 |
| 131,841 | 135.586 | 19.638 | 19.974 | 19.407 | 19.384 |
| 1,048,576 | 1,094.448 | 147.396 | 148.490 | 149.354 | 147.875 |

macOS 26.7.4 arm64, rustc 1.100.1, .NET SDK 10.0.203 and runtime
10.0.7, Release, tiered compilation disabled. One worker. The
[driver](Program.cs) uses the same preallocated Float32 buffers and
finite bounds [−0.5, 0.75] for both calls. Inputs come from a seeded
uniform distribution over [−1, 1). Validate every sample by bits against
`Math.Clamp` after each batch, outside the timer. Each call includes
span creation, pinning, P/Invoke and native validation.

For the current library take the median over three launches, alternating
which method runs first within each process and reversing the starting
order in launch two. Each launch reports the median of nine timed batches.
The previous strict column is one separate launch with the local
pre-change release binary saved before rebuilding, using the same managed
driver and `--strict-only`. Treat that comparison as indicative. The
exceptional bounds are covered by [correctness tests](../../bindings/dotnet/pointwise.fsx).
There is no host scheduling, pooling or I/O in this benchmark.

## Reproduce from the repository root

```sh
out=$(mktemp -d)
cargo build --release --locked -p chunkprocessing-ffi --target-dir "$out/rust"
dotnet build benchmarks/clamp/Clamp.csproj -c Release --artifacts-path "$out/net"
bench="$out/net/bin/Clamp/release"
case "$(uname -s)" in
  Darwin) asset=libchunkprocessing_ffi.dylib ;;
  Linux) asset=libchunkprocessing_ffi.so ;;
  *) asset=chunkprocessing_ffi.dll ;;
esac
cp "$out/rust/release/$asset" "$bench/"
export DOTNET_TieredCompilation=0
dotnet "$bench/Clamp.dll" > "$out/first.csv"
dotnet "$bench/Clamp.dll" --reverse > "$out/second.csv"
dotnet "$bench/Clamp.dll" > "$out/third.csv"
```
