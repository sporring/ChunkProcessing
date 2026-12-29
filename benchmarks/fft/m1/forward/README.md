# Preserving and destructive real forward FFT

On Apple M1, skipping the row copy saved a few percent on most of these
inputs. At 128³ the difference was within the observed variation. Use
the destructive path only when the real input is already disposable.
Copying an image just to make it disposable would add a full traversal.

29 December 2026, macOS 26.7.4, rustc 1.101.0, development tree based on
`acce3b0`, default release target, one computational worker. AC power was
checked before each launch and after the last. Low Power Mode was disabled.

| Shape Z × Y × X | Preserving (ms) | Destructive (ms) | Speedup (median) | Range across launches |
|---|---:|---:|---:|---:|
| 1 × 512 × 512 | 0.5006 | 0.4876 | 1.031× | 1.014–1.032× |
| 7 × 65 × 97 | 0.6520 | 0.6430 | 1.016× | 1.002–1.019× |
| 32 × 96 × 128 | 1.2276 | 1.2084 | 1.026× | 1.016–1.032× |
| 128³ | 6.3047 | 6.3011 | 1.001× | 0.994–1.007× |
| 32 × 512 × 512 | 24.2305 | 23.6836 | 1.024× | 1.023–1.025× |
| 256³ | 45.4872 | 44.2598 | 1.027× | 1.018–1.028× |

[Raw observations](paired.csv) include two warm-up visits and ten measured
visits per method and shape in each of three fresh processes. The
[driver](../../forward.rs) alternates which method runs first. Compute
each launch's median times and their ratio (preserving / destructive),
then take the median of each statistic over launches.

Time only the prepared forward call. Restore identical Float32 input
at the same address and poison the output before both methods. Exclude
planning, setup and verification. Every call matched the preserving
spectrum bit for bit and recorded zero heap allocations. The test checks
agreement between paths. The Rust FFT tests separately check the analytic
spectrum of an impulse.

The scratch column counts the required complex work and any real row.
The destructive call saves 4 × W bytes of workspace and avoids copying
4 × D × H × W bytes of input into that row over the full transform.
At 256³ this is 1 KiB of storage and 64 MiB of cumulative copying.
These counts exclude caller buffers, the plan and the verification data.

Run from the repository root with an idle CPU. The output files include
both warm-up and measured visits.

```sh
cargo build --manifest-path benchmarks/Cargo.toml --release --features fft --locked --bin cp-fft-forward
for launch in 1 2 3; do
    benchmarks/target/release/cp-fft-forward > "forward-$launch.csv"
done
```
