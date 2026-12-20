# Harris and Förstner on independent planes

Use [plane composition](../../spec/operations/keypoints.md) for StackProcessing.
The existing Rust `TensorPlan` accepts independently allocated input slabs,
but needs six contiguous output regions per call, holds expanded gradient
fields and implements zero XY exterior. A rolling composition lets the host
reuse each stage across emit groups and choose replicated edges. It also
used less workspace and ran faster in the matched local comparison.
Keep the existing Rust plan available. There is no new whole-detector ABI.

## Measurements

Apple M1 arm64, macOS 26.7.4, Rust 1.100.1, .NET SDK 10.0.203, Release,
one synchronous worker, tiered compilation disabled, base `366d8a7` with
these changes. Each entry gives **warm-up / median of 11** in milliseconds.
The first call per case follows correctness checks, so warm-up excludes
process startup. Each run processes a full 64 × 64 × depth region. Input
planes are already Float32, σ = 3, ρ = 1.5, threshold = 0.1. Zero data
uses the StackProcessing audit's k = 0.04. The deterministic integer-valued
pattern uses k = 0.005 to exercise positive responses. See the
[parameter warning](../../docs/STACKPROCESSING_HANDOVER.md#harris-and-förstner).

| Depth | Data | XY | Response | Three axis differences | Fused gradient | Points |
|---:|---|---|---|---:|---:|---:|
| 16 | Zero | Replicate | Harris | 7.825 / 7.958 | 7.878 / 7.815 | 0 |
| 16 | Zero | Replicate | Förstner | 7.866 / 7.876 | 7.926 / 8.004 | 0 |
| 16 | Pattern | Zero | Harris | 6.484 / 6.516 | 6.506 / 6.479 | 11 |
| 16 | Pattern | Zero | Förstner | 6.779 / 6.673 | 6.590 / 6.537 | 43 |
| 16 | Pattern | Replicate | Harris | 7.951 / 7.992 | 7.956 / 7.862 | 1 |
| 16 | Pattern | Replicate | Förstner | 8.042 / 7.936 | 7.855 / 7.983 | 3 |
| 32 | Zero | Replicate | Harris | 12.172 / 12.251 | 12.050 / 12.146 | 0 |
| 32 | Zero | Replicate | Förstner | 12.205 / 12.572 | 12.469 / 12.407 | 0 |
| 32 | Pattern | Replicate | Harris | 12.759 / 12.269 | 12.134 / 12.105 | 5 |
| 32 | Pattern | Replicate | Förstner | 12.593 / 12.552 | 12.468 / 12.425 | 7 |

Both .NET variants call the same Rust Gaussian, outer product, response
and maxima kernels. Fusion here means one existing three-output gradient
call. Its impact on full pipeline time was small and varied in sign.
Prefer the simpler single call. The arm64 Release response loop contained
four-lane FMLA/FMLS and vector division for Förstner. Verify other targets
independently. The measured edge cost and different point sets are reasons
to compare identical boundary contracts.

For the 16-plane pattern with **zero XY**, [Rust TensorPlan](plan.rs)
plus the same Harris and selection kernels took **20.077 / 10.960 ms**.
The .NET fused-gradient composition took **6.506 / 6.479 ms**.
Both consume 48 source planes including shared virtual zeros and compute
18 response planes. All six integrated fields and scores matched bit for
bit, including the two halo responses. All 11 ordered (z, offset) pairs
matched. This comparison includes different workspace layouts and loop
implementations. It does not isolate interop overhead.

## Memory and scope

- [Rolling example](Streaming.cs) uses 101 Float32 planes plus 3,844
  Int32 offsets, **1,670,160 bytes** at either depth. Add one shared zero
  plane (16,384 bytes), the input planes retained by the caller, taps,
  array headers and descriptor tables. The verification harness keeps
  resident inputs. Only the current source plane is read at each step.
- For the 16-plane output, TensorPlan used 2,654,208 scratch bytes,
  2,064,384 bytes for the six tensor fields and response and 15,376
  index bytes, **4,733,968 bytes** total excluding source and metadata.
  Smaller output groups reduce its workspace at the cost of recomputing
  overlapping support.
- All timed .NET loops measured **zero managed bytes** with
  `GC.GetAllocatedBytesForCurrentThread` after planning, workspace
  allocation and warm-up. Pinning, dispatch, descriptor preparation and
  writing the returned index prefix are timed. Full captures, setup,
  reference checks, I/O and creation of managed point objects are excluded.
  These are calculated payload bounds and a thread allocation measurement.
  Peak RSS and process-wide host allocations remain unmeasured.
- The StackProcessing audit measured roughly 4.89 GB cumulative managed
  traffic including the host pipeline. Rerun its audit after integration.
  At depth 32 the example retains rings across the entire run. Restarting
  every 16 emitted planes would repeat halo work.

## Reproduce

From the repository root on macOS, with a matching Rust toolchain and
.NET 10. On Linux use libchunkprocessing_ffi.so and on Windows use
chunkprocessing_ffi.dll. No sibling repository is required.

```sh
out=$(mktemp -d)
cargo build --release --locked -p chunkprocessing-ffi --target-dir "$out/rust"
cargo build --release --locked --manifest-path benchmarks/Cargo.toml --bin cp-keypoints --target-dir "$out/rust"
dotnet build benchmarks/keypoints/Keypoints.csproj -c Release --artifacts-path "$out/net"
bench="$out/net/bin/Keypoints/release"
cp "$out/rust/release/libchunkprocessing_ffi.dylib" "$bench/"
dotnet "$bench/Keypoints.dll" --verify
DOTNET_TieredCompilation=0 dotnet "$bench/Keypoints.dll" --write "$out/zero-xy.bin"
"$out/rust/release/cp-keypoints" "$out/zero-xy.bin"
```

[Verification](Verify.cs) compares direct Float64 3D Gaussian sums and
an expanded determinant against the plane pipeline on constant, corner
and patterned images with both boundaries. It checks every tensor, score,
peak and source plane across independent windows of stride 1, 3 and 7,
including a one-plane tail. These tests run without timing in CI.
