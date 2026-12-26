# Named symmetric tensor components

The [driver](symmetric_tensor.rs) compares the array API at `a916f28`
with [named tensor components](../docs/API.md#named-symmetric-tensors-in-rust).
Both routes run in the same process, on the same six independently
allocated Float32 input planes and the same caller-owned destinations.
Each batch starts with NaN destinations. After timing, every output must
be finite and match the array reference bit for bit.

## Apple M1 results

Single worker, macOS arm64, AC power at the beginning and end, Rust
1.100.1 with the default CPU target and `-O`. The [raw observations](results/m1-symmetric-tensor.csv)
include warm-up round zero. For each of five processes, take the median
of twelve measured rounds, alternating which route runs first. Report
the median of those five medians in microseconds per call
(`batch_ns / calls / 1000`). Change is 100 × (named / array − 1) using
unrounded times. Negative values mean less elapsed time.

| Operation | Samples | Array (µs) | Named (µs) | Change |
|---|---:|---:|---:|---:|
| Outer product | 4096 | 2.566 | 2.572 | +0.2% |
| Outer product | 65536 | 53.013 | 52.154 | -1.6% |
| Outer product | 262144 | 210.406 | 208.562 | -0.9% |
| Harris | 4096 | 1.512 | 1.508 | -0.3% |
| Harris | 65536 | 24.034 | 24.047 | +0.1% |
| Harris | 262144 | 120.219 | 119.896 | -0.3% |
| Hessian blob | 4096 | 3.624 | 3.624 | +0.0% |
| Hessian blob | 65536 | 55.068 | 55.167 | +0.2% |
| Hessian blob | 262144 | 228.750 | 229.365 | +0.3% |
| Eigenvalues | 4096 | 97.719 | 72.068 | -26.2% |
| Eigenvalues | 65536 | 1532.042 | 1134.521 | -25.9% |
| Eigenvalues | 262144 | 6487.583 | 4800.041 | -26.0% |
| Eigenvector 1 | 4096 | 305.060 | 168.557 | -44.7% |
| Eigenvector 1 | 65536 | 4938.188 | 2710.521 | -45.1% |
| Eigenvector 1 | 262144 | 20062.334 | 11176.833 | -44.3% |
| Full eigensystem | 4096 | 374.872 | 327.404 | -12.7% |
| Full eigensystem | 65536 | 6106.458 | 5420.062 | -11.2% |
| Full eigensystem | 262144 | 25135.812 | 22217.959 | -11.6% |

Outer products and both scores were within 1.7% across all three sizes.
There was launch-to-launch variation, particularly for the 65,536-sample
outer product. The batched eigensolvers also changed how they load
components and inline the common root calculation. The time reductions
of 26% for values, 44–45% for the middle eigenvector and 11–13% for the
full system reflect the combined implementation changes. Naming fields
alone does not explain those gains. These measurements cover deterministic
matrices with dominant diagonals on one CPU. Other processors, compilers,
degenerate spectra and interop costs need separate measurements.

The driver checks that the borrowed tensor occupies the same space as six
slice descriptors (96 bytes on this host). [Borrow tests](../crates/chunkprocessing/tests/symmetric_tensor.rs)
check addresses and component identity. [Allocation tests](../crates/chunkprocessing/tests/window_allocations.rs)
check kernel execution separately. The descriptor needs no additional
sample storage. Input generation, output initialization and verification
are outside the timed interval.

## Reproduce from the repository root

```sh
set -e
out=target/symmetric
mkdir -p "$out/original"
git archive a916f28 crates/chunkprocessing/src | tar -xf - -C "$out/original"
rustc --edition=2021 -O --crate-name baseline --crate-type rlib "$out/original/crates/chunkprocessing/src/lib.rs" --out-dir "$out"
rustc --edition=2021 -O --crate-name chunkprocessing --crate-type rlib crates/chunkprocessing/src/lib.rs --out-dir "$out"
rustc --edition=2021 -O benchmarks/symmetric_tensor.rs --extern baseline="$out/libbaseline.rlib" --extern chunkprocessing="$out/libchunkprocessing.rlib" -o "$out/run"
for i in 1 2 3 4 5; do
    "$out/run" > "$out/$i.csv"
    awk -v n="$i" 'NR==1 {if(n==1) print "launch," $0; next} {print n "," $0}' "$out/$i.csv"
done > "$out/observations.csv"
```
