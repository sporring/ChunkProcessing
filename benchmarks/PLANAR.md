# Planar gradient check

This probe compares two ways of computing the X and Y derivatives of a
Float32 image. The rank-two call writes exactly those components.
A volume of depth one also computes Z. With zero exterior Z is zero.
The drivers check the entire result and alternate both calls. Timings
include binding validation and execution. All input and destination
buffers are allocated before timing. Each median uses 31 calls after
three warm-ups. The .NET driver rejects managed allocations in a timed
call. The Python driver does not measure interpreter allocations.

From the repository root on macOS, with NumPy and the .NET 10 SDK installed,
use a separate output directory so no other native build is loaded.

```sh
cargo build --locked --release -p chunkprocessing-ffi
out="$PWD/target/planar-probe"
dotnet build bindings/dotnet/ChunkProcessing.csproj -c Release -o "$out"
export CHUNKPROCESSING_LIB="$PWD/target/release/libchunkprocessing_ffi.dylib"
cp "$CHUNKPROCESSING_LIB" "$out/"
DOTNET_TieredCompilation=0 dotnet fsi --lib:"$out" --reference:"$out/ChunkProcessing.dll" --exec benchmarks/planar.fsx
PYTHONPATH="$PWD/bindings/python" python3 -B benchmarks/planar.py
```

Local Apple M1, development revision b19b744 with the planar binding changes,
API 11, Release builds. The 3D result in this table is specifically the
depth-one control. Its stencil operates entirely on a Z boundary. The ratio
does not estimate 3D volume throughput.

| Width and height | Python YX (ms) | Python 1YX (ms) | .NET YX (ms) | .NET 1YX (ms) | Output bytes YX / 1YX |
|---:|---:|---:|---:|---:|---:|
| 256 | 0.038792 | 1.531875 | 0.0291 | 1.5205 | 524288 / 786432 |
| 512 | 0.106209 | 6.130917 | 0.0919 | 6.0342 | 2097152 / 3145728 |
| 1024 | 0.412291 | 24.481916 | 0.3825 | 24.2307 | 8388608 / 12582912 |

Each route used zero managed bytes per timed .NET call. Output bytes are
the exact payloads of two or three Float32 arrays. They exclude input,
allocator capacity and process overhead. This is a local check on the
chosen shape and kernel. See the [3D study](layout/study/README.md)
for larger data, storage controls and process memory.

## 3D regression check, 30 December 2026

Run `sh benchmarks/layout/study/m1.sh --tool rust` from the repository
root. This includes Python and .NET. Allow about 20–25 minutes on the
M1 with the [study prerequisites](layout/study/README.md) in place.
The runner writes timestamped measurements under `target/manuscript`.

The comparison used one worker on AC power, release builds, the default
Apple Silicon target and Rust 1.100.1 for the main study, as recorded in
its host metadata. The reference was the 28 December
development campaign with its matching FFT supplement and the 29 December
direct-volume results. The new build used b19b744 plus the working tree.
The traversal instrument now reads a single sample using the rank-generic
accessor. The F# plane driver omits the former Boolean boundary argument
to keep zero exterior. After the F# driver failed to compile we repeated
the entire binding group and completed the depth control. External tools
were excluded. All 385 primary output digests matched their references.

| 3D comparison | Median change in time | Scope |
|---|---:|---|
| Convolution | +0.06% | 56 configurations |
| Resident layout | −0.93% | 90 cases |
| FFT | −0.03% | 12 cases |
| Direct volume | −5.97% | 6 cases |
| Affine shear, first run | +11.53% | 12 release layouts |
| Affine shear, corrected | −8.65% | Same layouts |
| Linear resize, repeat | +4.16% | Same layouts |

The median change in peak RSS over 97 comparisons was zero. The largest
increase was 2.31 MiB. Live pixel storage and allocation counts agreed.
The streamed depth control stayed near 2.45 MiB RSS from 16 to 1024 planes.

The first run revealed slower shear after generalizing the affine map.
Moving the 3D loop behind a concrete function preserved the arithmetic
and scratch requirements. We repeated all 120 traversal checks including
the instrumented variants. Digests and counters agreed. At width 256
the dense shear took 5.52 ms originally, 6.51 ms before the fix and
5.12 ms afterwards. The traversal supplement supersedes just those
rows. Linear resize was unchanged in source and its largest slowdown
in the repeat was 4.99%.

The traversal supplement and paired diagnostics used Rust 1.101.0
(compiler hash 4fe83d837), so the corrected traversal percentages
relative to the main study include a compiler change. An additional
same-compiler test at width 256 confirmed the direction of the shear
change. The dense medians were 5.508 ms for the previous source,
6.573 ms before correction and 4.821 ms after correction. Use the
separate diagnostic for this comparison.

Separate alternating builds on the same 32 × 128 × 128 fixtures
did not reproduce the first run's Python threshold slowdown. Uniform
random connected components remained slower by 5.2% through Python and
6.4% through the F# driver's private ABI call. The latter bypasses the
managed public wrapper. On that input the direct Rust label timings
at 256³ and 512³ improved by 6.5% and 6.1%. Track the small binding
case independently. The paired checks are diagnostics and leave the
original manuscript timings intact.
