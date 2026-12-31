# Fixed Float32 convolution on the Intel Mac

31 December 2026. A guarded AVX + FMA plane loop reduced the paired
512² median from 7.030 ms to 0.270 ms. Every measured fixed case improved
in all four processes. The smallest paired speedup was 15.56×.

## Machine and sources

- MacBookPro12,1, Intel Core i5-5287U at 2.90 GHz, 2 cores / 4 threads,
  16 GiB, macOS 12.7.6 x86-64. SSSE3, SSE4.1/4.2, POPCNT, AVX, FMA,
  AVX2, BMI1/2 and OSXSAVE reported. The pair runner requires runtime
  AVX and FMA. The production guard requires neither AVX2 nor BMI.
- AC power, 100% charged, AC low power mode off. Initial CPU speed
  and scheduler limits 100%, no thermal warning. A later reading during
  parallel compilation showed a speed limit of 96%. It returned to 100%
  before the fallback and planar checks. No fixed affinity or frequency.
  Desktop applications were active. Builds and tests ran outside timings.
- Rust 1.101.0 (4fe83d837d4fb63f0c49e9bf5c74ea07cb8ced25), LLVM 23.1.8,
  x86_64-apple-darwin, Cargo 1.101.0 (6b5fa4792), Python 3.15.3,
  NumPy 2.6.0. No new dependencies.
- Branch `version-0.1.1` started clean at
  `b6d84e488023bb8a22e45076860e5c0dc35b0470`. During setup HEAD advanced
  to `2abec72ace431b7b9885332f82a7807d5c063209` with Linux result files
  only. The core and planar sources also match the earlier `cbe7f7f`
  planar study. The controls used the unchanged checkout with the new
  benchmark untracked. The candidate includes local changes. See the
  [control](fma/build.json) and [candidate](dispatch/build.json) for
  Git status, source SHA-256, executable SHA-256 and fixture hashes.

## What executes

The [archived 512² result](../macos-i5-5287u-planar-cbe7f7f/20261231T080809140140Z/matrix.csv)
was 6.216642 ms. The original executable matched the [archived binary
hash](../macos-i5-5287u-planar-cbe7f7f/20261231T080809140140Z/host.json).
The YX call becomes a single Z plane. Both that call and the ZYX volume
use `float_window → accumulate_plane → accumulate_full_row` in the
[fixed kernel](../../../../crates/chunkprocessing/src/convolution/mod.rs)
before the change.
The 3-tap row visits increasing X with reversed coefficients.

- [Original linked loop](original-planar.txt) at 0x10005e080 has six
  scalar calls for two outputs per kernel row. The call destination
  0x1001b0928 resolves to the Mach-O `_fmaf` stub via `otool -Iv`.
  This proves out-of-line library lowering. It does not establish how
  macOS implements the library routine internally.
- [Forced AVX + FMA](fma/assembly.txt) replaces calls with packed
  `vfmadd213ps` and `vfmadd231ps`. Both core and non-generic caller have
  the feature flags because the consuming crate monomorphizes the loop.
- [Updated generic build](dispatch/assembly.txt) uses the existing
  `with_fma` guard once per eligible output plane. The specialized
  three-tap interior uses 12 YMM fused instructions and four vector
  stores per 32 outputs. Scalar `vfmadd…ss` covers clipped taps and
  short tails. The combined three/five-tap specialized symbol has
  no calls to `_fmaf`. The ordinary row still contains them.
  The short X plane control already has a separate fused symbol.
  Counts in the extracts are static instruction counts per symbol.

## Matched timings

Milliseconds per call. Each cell gives the median of four process
medians. Speedup is the median of the four paired process ratios.
Each comparison has its own original generic control. Compare within
pairs because clock and background load varied.

| Input and kernel | Original | Forced FMA | Ratio | Original | Guarded | Ratio |
|---|---:|---:|---:|---:|---:|---:|
| 256², 3² | 1.620 | 0.061 | 26.46× | 1.668 | 0.059 | 29.18× |
| 512², 3² | 6.801 | 0.288 | 23.94× | 7.030 | 0.270 | 25.86× |
| 7 × 64 × 129, 3³ | 3.834 | 0.196 | 19.52× | 4.049 | 0.160 | 24.58× |
| 5 × 32 × 65, 5³ | 2.597 | 0.135 | 19.22× | 2.701 | 0.118 | 23.26× |
| 512², short X plane, 3 taps | 0.134 | 0.122 | 1.06× | 0.093 | 0.089 | 1.03× |

[Forced launches](fma/launches.csv) · [Raw visits](fma/raw.csv) ·
[Guarded launches](dispatch/launches.csv) · [Raw visits](dispatch/raw.csv)

For 512² the guarded speedups ranged from 24.70× to 28.80×. The
short-axis control ranged from 0.99× to 1.06× in the guarded comparison.
Treat small differences as inconclusive. The short-axis operation has
three taps total and is a control for dispatch, not a 3 × 3 substitute.

## Independent checks and limits

The [actual planar executables](planar.csv) alternated order over four
pairs of fresh processes. These runs used the original ten visits per
launch, discarding the first three for the median. Addresses can differ
between processes. The original process medians were 7.212, 7.670,
7.080 and 7.063 ms. The rebuilt medians were 0.208, 0.572, 0.340 and
0.230 ms. The respective medians across launches were 7.146 and 0.285 ms.
Every output file matched the original reference byte for byte and
all visits reported zero allocations. The [rebuilt executable](updated-planar.txt)
also has a packed FMA interior and no library calls in the guarded symbol.

The [dispatch-disabled control](fallback/launches.csv) compared the
original shipping build with the changed core compiled without default
features. Median paired fixed-kernel ratios were 1.04×, 0.99×, 0.99×
and 1.02× in table order. Both [ordinary rows](fallback/assembly.txt)
have 210 static calls to the fmaf stub. The short-axis control loses its
pre-existing specialization when all dispatch is disabled, as expected.
See the [fallback visits](fallback/raw.csv) and [build](fallback/build.json).
This tests the portable implementation on the same Intel machine.
Performance and runtime feature rejection on physical non-FMA CPUs remain
unverified.

The workspace passed 556 tests including doctests. The targeted
dispatch-disabled run passed 45 tests. The new implementation adds no
unsafe code and uses the existing checked CPU helper. AArch64 has no
new dispatch. No other hardware or client bindings were benchmarked here.
Repeat the generic build and inspect the linked loop on Ryzen and EPYC
before extrapolating. The [Windows](../windows-4800hs-planar-cbe7f7f/20261231T080057448996Z/matrix.csv)
and [Linux](../linux-epyc7643-planar-cbe7f7f/20261231T080613302382Z/matrix.csv)
baselines were 5.390 and 5.730 ms respectively. The M1 figure of
approximately 0.135 ms is user-supplied context. Neither the absolute
gap to M1 nor the observed Intel speedup predicts other machines' gains.

## Verification and memory

The [driver](../../../cpu/convolution/compare.rs) alternates which build
runs first on each visit and launch. Each pair borrows identical input,
kernel and destination addresses on one thread. Destination poisoning,
full bitwise checks and logging are outside the timer. First visit, warm-up
and seven measured visits are retained. The slower warm-up sets a common
batch size with a 2 ms target. Timings include public validation.

The planar inputs and expectations come from the [planar study](../../../layout/planar/run.py).
The center weighs 6/32 and eight neighbors weigh 1/32. The independent
padded integer-valued sum divided by 32 is exact here. Both sides match
the archived SHA-256 values. The fractional 3D and axis cases use an
independent scalar coordinate walk, ascending ZYX, reversed weights,
omitted exterior samples and one Float32 mul_add per included tap.
The [cancellation test](../../../../crates/chunkprocessing/tests/convolution.rs)
also checks the exact unit left by 4097² − 16785408 at edges and inside
a row for both convolution and correlation.

All timed calls used zero caller workspace and zero counted Rust heap
allocations or allocated bytes. One input and one destination each
occupy 4 × D × H × W bytes plus 4 bytes per coefficient. The harness
retains another output for verification. The existing stack table holds
at most 11 borrowed plane slices. No padding, transpose or repacking
was added. Stack frame sizes, pool capacity and peak RSS were not measured.

## Reproduction on an Intel Mac

From the repository root, use a fresh results path and the existing
planar virtual environment, or a Python with NumPy 2.6.0. Use the
recorded Rust toolchain, no external RUSTFLAGS, the matching Git history
and Xcode command line tools. No sibling checkout is needed.
The [runner](../../../cpu/convolution/run.py) restores the original core
and locked benchmark manifest under `target/fixed-fma/original`. The
initial control builds were made before the source edit. For a replay
the archive supplies those same sources. Run the forced comparison
first to build the shared control.

```sh
git status --short --branch
git rev-parse HEAD
rustc -vV
cargo -V
sysctl machdep.cpu.brand_string machdep.cpu.features machdep.cpu.leaf7_features hw.model hw.memsize
pmset -g batt
pmset -g therm
pmset -g custom

p=benchmarks/cpu/convolution
py=target/planar-python/bin/python
d=benchmarks/results/cpu/intel-fixed-replay
t=target/fixed-fma
"$py" -B "$p/run.py" fma "$d/fma"
"$py" -B "$p/run.py" dispatch "$d/dispatch"
"$py" -B "$p/run.py" fallback "$d/fallback"
python3 -B "$p/check_asm.py" "$t/pair-fma"
python3 -B "$p/check_asm.py" "$t/pair-dispatch" --require-guard
python3 -B "$p/check_asm.py" "$t/pair-fallback"
```

The runner prints the exact Cargo and rustc options. It uses
`cargo rustc --manifest-path benchmarks/Cargo.toml --release --locked -p chunkprocessing --lib`
and `rustc -O` for the [caller](../../../cpu/convolution/kernel.rs).
The two controls use the default benchmark features, without FFT.
Only the forced build adds `-Ctarget-feature=+avx,+fma`. Separate
crate names and metadata let both versions link into one process.
[Assembly checks](../../../cpu/convolution/check_asm.py) use `nm`,
`otool -Iv` and `objdump -d --disassemble-symbols`. Loop recognition
is specific to the measured compiler. Inspect the disassembly if it
changes. Requiring a fixed guard on the original pair failed as expected
before implementation.

For the additional check with FFT enabled, the original study binary
was preserved before rebuilding. To regenerate it on another checkout,
restore the planar target into the archived source tree created above.

```sh
mkdir -p "$t/original/benchmarks/layout/planar"
for file in main.rs layouts.rs; do
    git show "b6d84e4:benchmarks/layout/planar/$file" > "$t/original/benchmarks/layout/planar/$file"
done
cargo build --manifest-path "$t/original/benchmarks/Cargo.toml" --release --locked --features fft --bin cp-planar
old="$t/original/benchmarks/target/release/cp-planar"
cargo build --manifest-path benchmarks/Cargo.toml --release --locked --features fft --bin cp-planar -j 2
new=benchmarks/target/release/cp-planar
python3 -B "$p/check_asm.py" "$old" --original
python3 -B "$p/check_asm.py" "$new" --require-guard
python3 -B "$p/planar_check.py" "$old" "$new" "$d/planar.csv"

cargo test --workspace --locked
cargo test --locked -p chunkprocessing --no-default-features --test convolution --test generic_convolution --test window_allocations
```
