# Borrowing one plane interval for several outputs

The [driver](plane_window.rs) compares three ways of supplying independent
XY planes to the Rust kernels. **Previous** uses the exact input range
through the Rust API at `a916f28`. **Exact** constructs a checked
`PlaneWindow` for that same range inside each timed call. **Reuse**
borrows an existing eight-plane window validated before timing. Each
route writes four consecutive outputs at global Z = 42 through 45.
All output samples are checked against the previous route after every batch.

## Apple M1 results

Times are microseconds per output plane, median of nine process medians.
[Raw measurements](results/m1-plane-window.csv) include round zero for
warm-up and twelve measured batches, rotating route order. Divide
`batch_ns` by `calls` and 1,000 to obtain microseconds per plane.

| Operation | Width × height | Previous (µs) | Exact (µs) | Reuse (µs) |
|---|---:|---:|---:|---:|
| Binary dilation, +Z line | 32² | 0.424 | 0.420 | 0.418 |
| Fixed 3³ convolution | 32² | 2.603 | 2.574 | 2.575 |
| Three-tap Z pass | 32² | 0.310 | 0.303 | 0.301 |
| Laplacian | 32² | 1.549 | 1.293 | 1.286 |
| 3³ median | 32² | 35.615 | 35.266 | 35.224 |
| Binary dilation, +Z line | 256² | 7.143 | 7.150 | 7.151 |
| Fixed 3³ convolution | 256² | 89.247 | 89.277 | 89.202 |
| Three-tap Z pass | 256² | 22.650 | 22.637 | 22.672 |
| Laplacian | 256² | 29.445 | 27.613 | 27.551 |
| 3³ median | 256² | 1910.484 | 1895.713 | 1897.073 |

The Laplacian resolves each of its three inputs once before iterating
over rows, including physical edges. Both new routes benefit from that
change. The small differences between exact and reused windows give
little reason to hold extra input buffers solely for speed. Reuse is
useful when the host already holds a larger interval. Results cover
one worker on Apple M1, macOS arm64, AC power and rustc 1.100.1 with the
default compiler target. They exclude interop, scheduling, I/O and
allocation of caller data. The review baseline predates the generic
convolution API. The floating cases here use Float32 throughout.

## Storage and workload

Inputs are eight separately allocated planes at Z = 40 through 47 in
a depth-100 volume. Four Float32 operations use three active planes,
and binary dilation uses the four offsets −1, 0, 1, 2 of the radius-two
Z pass. All routes have the same backing storage for timing. At 256²
one Float32 plane is 256 KiB and one mask plane is 64 KiB. Retaining
eight planes instead of the minimum would add 1.25 MiB or 256 KiB
respectively. The window itself borrows the table and has constant
size. There is no halo copy. The median uses 27 Float32 scratch elements.
See the [allocation tests](../crates/chunkprocessing/tests/window_allocations.rs)
and [descriptor checks](../crates/chunkprocessing/tests/plane_window.rs).

## Reproduce from the repository root

```sh
set -e
out=target/plane-window
mkdir -p "$out/original"
git archive a916f28 crates/chunkprocessing/src | tar -xf - -C "$out/original"
rustc --edition=2021 -O --crate-name baseline --crate-type rlib \
    "$out/original/crates/chunkprocessing/src/lib.rs" --out-dir "$out/original"
rustc --edition=2021 -O --crate-name chunkprocessing --crate-type rlib \
    crates/chunkprocessing/src/lib.rs --out-dir "$out"
rustc --edition=2021 -O benchmarks/plane_window.rs \
    --extern baseline="$out/original/libbaseline.rlib" \
    --extern chunkprocessing="$out/libchunkprocessing.rlib" -o "$out/verify"
for i in 1 2 3 4 5 6 7 8 9; do
    "$out/verify" > "$out/verify-$i.csv"
    awk -v n="$i" 'NR==1 {if(n==1) print "launch," $0; next} {print n "," $0}' "$out/verify-$i.csv"
done > "$out/verify.csv"
```
