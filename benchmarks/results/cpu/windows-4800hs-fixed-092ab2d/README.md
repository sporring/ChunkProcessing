# Ryzen 7 4800HS fixed convolution handover

The guarded Float32 change in e777418 reproduced the Intel Mac speedup
on Windows 11 x64. Keep the existing guard. The generic release build
delivered the gain with no global CPU flags. No production changes here.

## Paired results

Times are milliseconds per call, with the median and range of four fresh
process medians. Speedup is the median of paired baseline/current ratios.

| Case | Baseline | Current | Speedup |
|---|---:|---:|---:|
| 256², 3×3 | 1.374 (1.373–1.377) | 0.0412 (0.0403–0.0422) | 33.43× |
| 512², 3×3 | 5.500 (5.492–5.525) | 0.1694 (0.1615–0.1817) | 32.53× |
| 7×64×129, 3³ | 3.283 (3.281–3.292) | 0.1169 (0.1163–0.1175) | 28.09× |
| 5×32×65, 5³ | 2.183 (2.181–2.188) | 0.0880 (0.0879–0.0882) | 24.82× |
| 512², three-tap X control | 0.0514 (0.0499–0.0523) | 0.0507 (0.0499–0.0518) | 1.01× |
| Separate cp-planar 512², 3×3 | 5.394 (5.366–5.408) | 0.1765 (0.1461–0.2026) | 30.84× |

[Dispatch](dispatch/launches.csv) alternated the two calls on the same
buffers by visit and process. The [separate executable check](planar.csv)
alternated process order using the exact [cbe7f7f Windows executable](../windows-4800hs-planar-cbe7f7f/20261231T080057448996Z/host.json)
by SHA-256, with FFT enabled. Both protocols retained seven samples after
two initial visits for paired calls or three warm-ups for cp-planar.

The [forced AVX+FMA control](fma/launches.csv) on old sources gave 36.48×
at 512². With [dispatch disabled](fallback/launches.csv), current fixed
times stayed within 3.4% of baseline by paired ratio. Disabling dispatch
also removes the pre-existing short-axis optimization, taking 1.783 ms
on that control. Only compare shipping axis performance in the dispatch pair.

All 1,080 paired batches passed full bit checks, including asymmetric 3D
kernels, clipped borders and odd widths. The driver uses independent scalar
fused sums and archived planar fixture hashes. It measured zero allocations
and zero caller workspace beyond input, taps and destination. The separate
80 planar visits reported zero allocations and each process returned the
expected output bytes.

The locked workspace suite and the dispatch-disabled convolution, generic
convolution and window allocation suites all passed after timing.

## Assembly and limits

[Linked excerpts](assembly.txt) from the measured pair match the register
sequences in the compiler's named base and dispatch assembly. The old
three-tap inner loop calls the imported CRT fmaf six times per two outputs.
This establishes an out-of-line call. The CRT's own instruction selection
was not measured. The guarded accumulate_plane loops use 12 and 20 packed
YMM FMA instructions respectively for 32 outputs per kernel row, with
scalar FMA tails in the compiler listing. No hardware counters were taken.
This is one Ryzen host on AC, Balanced, one worker. No conclusion about
other processors or the separate Gaussian, Sobel and typed candidates.

## Reproduction

The clean checkout advanced from e777418 to 092ab2d during initial setup
with only the Windows handover added. The Intel driver's b6d84e4 and the
requested cbe7f7f have identical crates trees, benchmark manifest and lock.
[Host metadata](host.json) lists crates tree IDs in cbe7f7f, b6d84e4,
092ab2d order. Feature columns are compiled and detected from the local
portable CPU probe. Each pair includes build hashes, raw data and launches.
The two Windows path fixes were applied in memory during measurement and
then saved in [run.py](../../../cpu/convolution/run.py).

Use a fresh target/fixed-fma with MSVC Rust and the planar Python environment.
Preserve the old cp-planar executable first. On this host it was still
under benchmarks/target/release. Run in PowerShell from the repository root.

```powershell
$py = (Resolve-Path target/planar-python/Scripts/python.exe).Path
$p = 'benchmarks/cpu/convolution'
$t = 'target/fixed-fma'
foreach ($name in 'fma','dispatch','fallback') {
    & $py -B "$p/run.py" $name "$t/results/$name"
    if ($LASTEXITCODE) { throw $name }
}
cargo build --manifest-path benchmarks/Cargo.toml --release --locked --bin cp-planar --features fft --target-dir "$t/planar"
& $py -B "$p/planar_check.py" benchmarks/target/release/cp-planar.exe "$t/planar/release/cp-planar.exe" "$t/results/planar.csv"
# Use the MSVC tools prompt or the full path to dumpbin.exe.
dumpbin /nologo /disasm:nobytes "$t/pair-dispatch.exe" > "$t/paired.txt"
cargo test --workspace --locked
cargo test --locked -p chunkprocessing --no-default-features --test convolution --test generic_convolution --test window_allocations
```
