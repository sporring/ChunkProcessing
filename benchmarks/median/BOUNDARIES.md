# Median filters on borrowed planes

## Experiment contract

Time a single synchronous destination plane from independently allocated
inputs. Use the same input pixels, physical boundary and exact joint median
for both methods. Check every output against the other path by digest on
every visit. For the sparse experiment also require direct equality to an
independent sort on small images with extreme values, ties and X/Y borders.
No timed call may allocate. Do not select a production path based on a
presumed distribution of intensities.

For UInt32 and UInt64 compare the library's in-place rank selection to an
ordered sparse histogram, bounded by the number of votes. Slide across
each row by deleting the departing face and inserting the arriving face.
Count repeated keys and select the first key whose cumulative count exceeds
half the population. Compare uniform full-width noise, five widely spaced
levels and a ramp. Use radius 1–3, a central plane and zero exterior.

The rolling pivot control preserves face order in a circular buffer. It
counts samples strictly above and below the previous median. A tied pivot
may already cover the target rank. Otherwise it copies only the relevant
side into selection scratch and calls `select_nth_unstable` at the adjusted
rank. Both experimental methods live in [sparse.rs](sparse.rs).
The production Float32 kernel already uses a related four-pivot scheme.

## Reproduce

From the repository root with Rust, Python 3 and macOS or Linux, use a fresh
output directory for each command. The single-binary controls use the
candidate executable for both sides.

```sh
cargo test --locked --manifest-path benchmarks/Cargo.toml --features fft --bin cp-median-boundaries
cargo build --locked --release --manifest-path benchmarks/Cargo.toml --features fft --bin cp-median-boundaries
bin=benchmarks/target/release/cp-median-boundaries
python3 -B benchmarks/median/boundaries.py "$bin" "$bin" target/median-pivot --wide pivot
python3 -B benchmarks/median/boundaries.py "$bin" "$bin" target/median-sparse --wide sparse
python3 -B benchmarks/median/boundaries.py "$bin" "$bin" target/median-integer --scratch
```

For changes to the library, build and save a separate baseline binary with
the same driver before changing the kernel. Pass its path as the first
argument. For example, with NumPy, tifffile and the neighbouring qim3d
example data available, include two seven-plane UInt8 crops represented
exactly in Float32 files. They retain their original intensity range even
in the UInt16 tests.

```sh
python3 -B benchmarks/median/float_inputs.py target/median-inputs
python3 -B benchmarks/median/boundaries.py target/before "$bin" target/median-after \
  --paths u16 f32 min --full --inputs uniform ramp repeated \
  target/median-inputs/bone-128.raw target/median-inputs/fly-128.raw
python3 -B benchmarks/median/boundaries.py target/before "$bin" target/median-other \
  --paths f64 flat --inputs uniform ramp
```

The standard cases include central and first planes with zero exterior,
plus the first plane with half-sample reflection. `--full` adds periodic
extension at the first plane and reflection at the center. The `min` case
uses minimum UInt16 scratch for radii two and three. The `flat` control
uses one UInt16 plane, so the median runs in two dimensions.
`--scratch` compares generic selection with the preferred UInt8 and
UInt16 paths. For 3³, where the scratch lengths coincide, a noncanonical
stride along the unused output Z axis forces the generic path. The
physical addresses are identical.

## Measurements on Apple M1

Development tree based on `4c4e9b2`, Rust 1.101.0, macOS 26.7.4, AC power,
Low Power Mode off, one worker. Each case used 128 × 128 output pixels.
Five process pairs alternated launch order. Discard one warm-up per case,
take the median of five timed calls per process and the median of the five
paired time ratios. The CSV records candidate time divided by baseline
time. The speedups below are the reciprocals. The harness verifies a
digest of every plane and checks the allocation counter around each
kernel call. Process peak RSS includes setup and verification. The
scratch columns report caller storage only.

### Wide integer controls

Speedups over generic selection for a central 5³ median with zero exterior.
Values above one are faster. The repeated input uses five widely spaced
keys including zero and the type maximum. The ramp cycles over 256 levels.

| Input | UInt32 sparse | UInt32 pivot | UInt64 sparse | UInt64 pivot |
|---|---:|---:|---:|---:|
| Full-range uniform | 0.15× | 1.02× | 0.15× | 1.07× |
| Ramp | 0.55× | 0.89× | 0.54× | 0.95× |
| Five levels | 1.10× | 2.88× | 1.19× | 3.97× |

The sparse array must search for keys and shift entries on insertion and
removal. High local diversity makes this expensive. The pivot still scans
the ring but often skips partitioning on repeated values. For a cube of
N samples, selection uses N elements and the pivot uses 2N. The sparse
method uses N keys and a fixed local array of 343 UInt16 counts (686 bytes).
All keep only bounded row references. At 7³ the pivot took 14% longer on
uniform UInt32 and 19% longer on the UInt32 ramp. Keep both controls
experimental. The timings apply to these implementations and inputs.

### Production kernels

For full-range uniform noise on the central plane the preferred histogram
path beat generic selection by 8.10× and 15.31× for UInt8 at 5³ and 7³,
and by 2.97× and 4.13× for UInt16. Those ratios include the cost of
preparing the histogram and use the existing optional workspace.

The following changes in elapsed time compare the boundary optimization
with the preceding development implementation. Each entry is the median
across uniform noise, ramp, five repeated levels, bone and fly. The
preferred UInt16 measurements include processing two rows at a time
when both X coordinates are valid. The general and Float32 controls
were measured separately before that UInt16-only adjustment.

| Case | 5³ time change | 7³ time change |
|---|---:|---:|
| Preferred UInt16, central plane, zero | −5.8% | −15.3% |
| Preferred UInt16, first plane, zero | −10.7% | −24.9% |
| Minimum UInt16, first plane, reflect | −42.9% | −40.4% |
| Minimum UInt16, first plane, periodic | −42.2% | −40.1% |
| Float32, first plane, zero | −2.7% | −3.6% |

Mapped Y/Z coordinates now resolve once per output row when contiguous
X spans are available. At a zero exterior, rows with a strict majority of
exterior votes can be filled directly. The UInt16 histogram carries the
missing rows as constant votes. The unchanged UInt16 3³ network varied
by up to about 6% on the fly control. Small differences deserve caution.
Face timings do not predict whole-volume gains. The tests cover all six
boundary choices and fragmented windows. No production scratch lengths
or binding signatures changed.
