# Generic convolution on borrowed planes

The [driver](generic_convolution.rs) compares the generic Rust calls with
`a916f28` on Apple M1, macOS arm64, AC power, rustc 1.100.1, default
target, one worker. [Raw observations](results/m1-generic-convolution.csv)
include the warm-up batch (round zero). Each launch rotates route order
and measures 12 batches of six calls after warm-up. Times are microseconds
per 256 × 256 output plane, taking the median of three process medians.
Each new call writes the same amount of caller-owned output as its control.

## Plane calls

Fixed means one full cubic 3D application at the center Z of three or five
independent planes. X means one horizontal pass over one plane with three
or five coefficients. No separable approximation enters the fixed comparison.

| Samples | Width | Fixed previous (µs) | Fixed generic (µs) | X previous (µs) | X generic (µs) |
|---|---:|---:|---:|---:|---:|
| Float32 | 3 | 88.62 | 88.76 | 22.49 | 10.74 |
| Float32 | 5 | 293.32 | 293.32 | 31.48 | 14.11 |
| UInt16 | 3 | 182.04 | 147.57 | 21.76 | 18.32 |
| UInt16 | 5 | 811.68 | 667.36 | 30.97 | 27.10 |
| Int32 | 3 | 176.30 | 273.96 | 22.77 | 32.90 |
| Int32 | 5 | 770.16 | 1173.16 | 31.63 | 49.43 |

Float32 keeps the specialized full-plane implementation. Short X passes
accumulate directly across each tap group. The integer plane kernels
also group three or five adjacent taps within each partial-sum block.
Int32 now performs each multiply-add in Float64. The fixed Int32 calls
cost 52–55% more time and the X calls 44–56% more than the previous
Float32 arithmetic. Compare with the same-precision window results below.

## Window calls

Both builds use a slab per independent plane and request the middle
output plane. This includes validation of the borrowed support and kernel.
Descriptors, input, weights and output are prepared before timing.

| Samples | Kernel | Previous (µs) | Generic (µs) | Previous / generic |
|---|---|---:|---:|---:|
| Float32 | 3³ | 87.96 | 89.62 | 0.98× |
| Float32 | 5³ | 294.63 | 297.07 | 0.99× |
| UInt16 | 3³ | 370.52 | 175.88 | 2.11× |
| UInt16 | 5³ | 1655.31 | 781.88 | 2.12× |
| Int32 | 3³ | 360.42 | 331.24 | 1.09× |
| Int32 | 5³ | 1695.28 | 1373.79 | 1.23× |

The previous window call for Float32 was `convolve_into`. For integer
windows only `correlate_wide_into` was available, so that is the control.
Int32 retains Float64 window arithmetic. The UInt16 window comparison
includes a change from Float64 to Float32. Keep using `correlate_wide_into`
when the wider precision is required.

## Verification and limits

Inputs are deterministic integers in [0,96] and taps cycle through
[1,2,3] / 256. All terms and partial sums fit exactly in both precisions.
The driver checks every output after every batch against independent
integer enumeration with zero exterior and nearest-even integer stores.
Separate [numerical tests](../crates/chunkprocessing/tests/generic_convolution.rs)
cover full-range integers, fractional weights, seams, pitched storage
and cancellation. See the [numerical contract](../spec/numerics.md)
for changes affecting real data.

The [allocation tests](../crates/chunkprocessing/tests/window_allocations.rs)
check the kernels independently. Blocked loops use at most 512 bytes
of partial sums per invocation (128 Float32 or 64 Float64), plus local
indices and references. The existing Float32 window shortcut can also
hold 11 borrowed plane descriptors. There is no conversion image or heap
allocation. These are storage bounds, not process RSS measurements.
Timings exclude I/O and interop. Other targets and tap lengths need their
own measurements.

## Reproduction

Run from the root with the baseline Git object available. The historical
source uses the old view names only in the control calls.

```sh
set -e
out=target/conv-generic
mkdir -p "$out/original"
git archive a916f28 crates/chunkprocessing/src | tar -xf - -C "$out/original"
rustc --edition=2021 -O --crate-name baseline --crate-type rlib \
    "$out/original/crates/chunkprocessing/src/lib.rs" --out-dir "$out"
rustc --edition=2021 -O --crate-name chunkprocessing --crate-type rlib \
    crates/chunkprocessing/src/lib.rs --out-dir "$out"
rustc --edition=2021 -O benchmarks/generic_convolution.rs \
    --extern baseline="$out/libbaseline.rlib" \
    --extern chunkprocessing="$out/libchunkprocessing.rlib" -o "$out/run"
for i in 1 2 3; do
    "$out/run" > "$out/$i.csv"
    awk -v n="$i" 'NR==1 {if(n==1) print "launch," $0; next} {print n "," $0}' "$out/$i.csv"
done > "$out/observations.csv"
```
