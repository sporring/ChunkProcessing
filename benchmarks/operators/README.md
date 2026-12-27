# CPU operators on borrowed image buffers

**Apple M1, macOS arm64, 26 December 2026.** Rust 1.100.1, LLVM 23.1.5,
default target, one worker, AC power at the beginning and end. Compare
revision `262d89c` with the implementation described in the
[CPU notes](../../docs/CPU.md#arithmetic-and-instruction-selection).
All measurements are local kernel or native entry-point timings. They
exclude storage and scheduling. Cross-target assembly is separate evidence.

## Kernel comparisons

Each entry gives **baseline → candidate in µs per call (speedup)**.
The [driver](run.rs) uses the same deterministic input buffers and
caller-owned destinations for both implementations. Five fresh processes
each perform one warm-up and ten measured rounds with alternating order.
Divide batch nanoseconds by calls and 1,000. Take the median within each
process, then the median of those five values. Compute speedups before
rounding. Every batch must match all reference output bits. Input
generation, initialization and verification are outside the timer.
[Raw kernel observations](../results/m1-operators-kernels.csv).

| Operation | 64² | 256² | 257² | 512² | 1024² |
|---|---:|---:|---:|---:|---:|
| u16-u8 | 3.986 → 0.064 (62.31×) | 62.763 → 1.156 (54.28×) | 63.065 → 1.319 (47.83×) | 250.292 → 8.240 (30.38×) | 1002.000 → 33.125 (30.25×) |
| i16-u8 | 4.177 → 0.067 (62.44×) | 62.648 → 1.143 (54.80×) | 63.062 → 1.312 (48.05×) | 250.177 → 8.229 (30.40×) | 1002.167 → 32.896 (30.46×) |
| i32-u16 | 4.121 → 0.135 (30.55×) | 62.661 → 4.052 (15.46×) | 63.060 → 4.208 (14.98×) | 250.208 → 16.511 (15.15×) | 1005.917 → 71.770 (14.02×) |
| u8-u16 | 4.121 → 0.112 (36.64×) | 62.635 → 1.594 (39.30×) | 62.104 → 1.571 (39.52×) | 250.188 → 8.521 (29.36×) | 1007.292 → 35.438 (28.42×) |
| stats-u8 | 0.656 → 0.118 (5.57×) | 9.792 → 1.656 (5.91×) | 9.863 → 1.673 (5.90×) | 39.177 → 6.604 (5.93×) | 153.688 → 25.855 (5.94×) |
| stats-i8 | 0.642 → 0.093 (6.92×) | 9.794 → 1.328 (7.37×) | 9.863 → 1.345 (7.33×) | 39.166 → 5.292 (7.40×) | 155.167 → 20.875 (7.43×) |
| stats-u16 | 0.584 → 0.584 (1.00×) | 9.146 → 9.154 (1.00×) | 9.238 → 9.232 (1.00×) | 36.521 → 36.521 (1.00×) | 146.000 → 146.000 (1.00×) |
| project_into | 1.278 → 1.282 (1.00×) | 32.805 → 25.544 (1.28×) | 33.691 → 25.917 (1.30×) | 133.167 → 102.656 (1.30×) | 842.542 → 683.750 (1.23×) |
| cross_into | 0.843 → 0.844 (1.00×) | 25.008 → 20.367 (1.23×) | 25.878 → 20.705 (1.25×) | 101.323 → 80.094 (1.27×) | 613.229 → 593.271 (1.03×) |
| dilate-x | 0.627 → 0.423 (1.48×) | 4.539 → 2.201 (2.06×) | 4.092 → 1.771 (2.31×) | 18.469 → 7.229 (2.55×) | 69.771 → 23.958 (2.91×) |
| erode-y | 0.761 → 0.074 (10.25×) | 4.870 → 1.083 (4.50×) | 5.655 → 1.488 (3.80×) | 19.990 → 5.761 (3.47×) | 75.291 → 22.938 (3.28×) |
| dilate-z | 0.349 → 0.076 (4.60×) | 4.042 → 1.276 (3.17×) | 4.941 → 1.348 (3.66×) | 17.083 → 8.302 (2.06×) | 66.750 → 33.041 (2.02×) |
| erode-xyz | 1.123 → 0.418 (2.68×) | 6.323 → 2.875 (2.20×) | 6.649 → 1.500 (4.43×) | 21.407 → 10.209 (2.10×) | 79.167 → 38.792 (2.04×) |
| dilate-x4 | 1.507 → 1.336 (1.13×) | 9.156 → 6.904 (1.33×) | 8.268 → 5.949 (1.39×) | 36.375 → 25.125 (1.45×) | 137.271 → 90.937 (1.51×) |
| maximum-u16 | 3.698 → 3.436 (1.08×) | 26.781 → 25.203 (1.06×) | 29.253 → 27.226 (1.07×) | 88.239 → 80.656 (1.09×) | 323.354 → 288.979 (1.12×) |
| minimum-f32 | 8.691 → 7.767 (1.12×) | 125.708 → 111.495 (1.13×) | 129.586 → 114.723 (1.13×) | 505.760 → 449.021 (1.13×) | 2017.375 → 1832.146 (1.10×) |

* Integer casts use full-range pseudorandom samples. Making the saturation
  operation visible to LLVM removed scalar calls inside the cross-crate
  loop. The largest ratios occur with warm short buffers.
* Statistics include count, extrema, sum, mean and sample variance.
  Int32 byte partials feed the same exact block moments. UInt16 is a
  control for the existing Int64 accumulation.
* Projection and cross product read three Float32 spans and write three
  spans. An exploratory single-loop rewrite of the cross product was
  about 35% slower at 256² and 512². The retained AArch64 implementation
  instead processes blocks of 4,096 vectors with one loop per output.
  Small spans keep the direct path. The 1024² cross product is near parity.
* Binary tests time **one directional pass** using three independent
  mask planes. The first three use radius one, the body diagonal uses
  line 9 of radius five and X4 uses radius two. All combine the center
  and signed forward neighbor in one write. Longer lines fold remaining
  neighbors into that destination. The two-tap Y and Z cases can combine
  whole contiguous spans. For the two erosion controls, the development
  driver now uses an independent scalar reference with the corrected
  offsets. These rows have a different baseline from the archived table.
* Extrema produce the middle plane of a three-plane volume using all
  27 neighbors. Full rows start from the first group of available rows.
  Clipped outputs keep the existing halo and neutral initialization.
* The [operator tests](../../crates/chunkprocessing/tests/cpu_operators.rs)
  check independent oracles, exceptional values, cancellation, boundaries,
  odd widths and tails. [Allocation tests](../../crates/chunkprocessing/tests/window_allocations.rs)
  check the borrowed paths separately. No additional image buffers,
  repacking, kernel heap allocations or worker threads are required.

## Native casts

The [native driver](native_casts.py) loads both release libraries in each
process using Python 3.14.11 and NumPy 2.4.6. It verifies all 30 distinct
integer pairs on 1,048,576 samples against Int64 clipping with output
guards. The four measured calls include ctypes and native buffer
validation. Same timing protocol, one call per round, **µs per call**.
[Raw native observations](../results/m1-operators-native.csv).

| Operation | 1024² |
|---|---:|
| i16_u8 | 1005.750 → 35.959 (27.97×) |
| i32_u16 | 1011.270 → 78.084 (12.95×) |
| u8_u16 | 1002.854 → 38.395 (26.12×) |
| u16_u8 | 1002.917 → 35.249 (28.45×) |

All 535 exported names matched. In the baseline assembly, the 30 integer
cast functions each called `SaturatingFrom::saturated` inside the loop.
The candidate emitted no such calls and combined three widening functions
with equivalent signed-destination implementations. The local release
library grew from 4,047,296 to 4,109,536 bytes (+1.54%) across the changes.

## Packed mask control

[Prototype](packed.rs), one radius-one +X dilation on complete groups of
64 canonical mask bytes. The last sample of every row sees exterior zero.
The word path carries the first bit of the next word within that row.
Every output is checked against direct byte comparisons. The same
five-process protocol uses twelve measured rounds with rotating order.
Values are **µs per plane**. Compare only within this experiment.
[Raw packing observations](../results/m1-operators-packed.csv).

| Operation | 64² | 256² | 512² | 1024² |
|---|---:|---:|---:|---:|
| bytes | 0.553 | 2.745 | 10.297 | 31.833 |
| packed | 0.021 | 0.762 | 2.698 | 6.917 |
| converted | 0.315 | 4.551 | 20.167 | 73.500 |

* **bytes** uses the production UInt8 interface.
* **packed** assumes the caller already supplies and consumes packed words.
  Each 1024² plane occupies 128 KiB versus 1 MiB for bytes. Packing and
  output expansion for verification are outside the timer.
* **converted** packs and expands 64 samples at a time inside the timer
  with byte input and output and no intermediate image.

At 1024², packed-to-packed processing took about one fifth of the byte
time. Converting at both ends cost 2.31× the byte time. Conversion won
only at 64². Retain the byte interface. A future multi-pass study should
include non-word-aligned widths, streaming, all directions, masks retained
between passes and the cost of the two outer conversions. There is no
production packed-mask API.

## Cross-target checks

The [assembly probe](probe.rs) instantiates a second-crate caller. The
workspace including the bindings and tests passed `cargo check` for macOS
x86-64, Linux x86-64 and Windows MSVC x64. The core and probe compiled to
assembly for each. Only macOS arm64 ran the programs. The final column
describes Float32 arithmetic in UInt16 intensity stretch.

| Build | Narrow to UInt8 | UInt16 maximum | Stretch |
|---|---|---|---|
| macOS arm64 | `uqxtn`, `sqxtun` | `umax` | `fmla` |
| macOS x86-64 | `pminuw`, `packuswb` | `pmaxuw` | calls `fmaf` |
| Linux and Windows x86-64 | `psubusw`, `psubw`, `packuswb` | saturating subtraction and add | calls `fmaf` |
| x86-64 probe compiled with AVX2 and FMA | `vpminuw`, `vpackuswb` | `vpmaxuw` | `vfmadd213ps` |

The M1 core emitted `sdot` for both byte statistics loops. A second
optimized build with `-C target-feature=-dotprod` passed the same operator
and allocation tests. AVX2 and FMA were enabled only for the optional
assembly probes. No package flags changed. Repeat execution on Intel and
AMD hardware before drawing any conclusions about x86 speed.

## Reproduce

From the repository root with Rust, Python 3, Git and a POSIX shell,
run `sh benchmarks/operators/run.sh`. The script reads the baseline
sources using Git and writes only under `target/operators`. The raw
files contain the warm-up at round zero. The [summarizer](summary.py)
also accepts the stored CSVs with `--native` or `--packed` as applicable.

To include the native comparison, use a Python environment with NumPy
and supply two paths. The example uses macOS shared library names.

```sh
set -e
out="$PWD/target/operators"
mkdir -p "$out/base"
git archive 262d89c Cargo.toml Cargo.lock crates | tar -xf - -C "$out/base"
cargo rustc --release --locked --manifest-path "$out/base/Cargo.toml" --target-dir "$out/native-base" -p chunkprocessing-ffi -- --emit=asm,link
cargo rustc --release --locked -p chunkprocessing-ffi -- --emit=asm,link
sh benchmarks/operators/run.sh "$out/native-base/release/libchunkprocessing_ffi.dylib" "$PWD/target/release/libchunkprocessing_ffi.dylib"
```

With the corresponding Rust targets installed, inspect a baseline and
an optional feature build without executing the latter.

```sh
set -e
for t in x86_64-apple-darwin x86_64-unknown-linux-gnu x86_64-pc-windows-msvc; do
    out="target/operators/$t"
    mkdir -p "$out"
    cargo check --locked --workspace --all-targets --target "$t"
    rustc --target "$t" -O --edition=2021 --emit=asm,link --crate-name chunkprocessing --crate-type rlib crates/chunkprocessing/src/lib.rs --out-dir "$out"
    rustc --target "$t" -O --edition=2021 --emit=asm --crate-type lib --extern chunkprocessing="$out/libchunkprocessing.rlib" benchmarks/operators/probe.rs -o "$out/probe.s"
    rustc --target "$t" -O --edition=2021 --emit=asm --crate-type lib -C target-feature=+avx2,+fma --extern chunkprocessing="$out/libchunkprocessing.rlib" benchmarks/operators/probe.rs -o "$out/avx2.s"
done
```
