# Integer median trials on borrowed planes

For later Float32 results, see [exact sliding selection](FLOAT.md).
For the integrated integer algorithms, see the [production .NET measurements](PRODUCTION.md).
The following report records the earlier design experiment.

See [the experiment plan](TRIAL.md), [candidate algorithms](candidates.rs),
[driver and independent tests](trial.rs), [Rust observations](m1/trial.csv)
and [MATLAB observations](m1/matlab.csv). The exploratory implementations live in
the benchmark workspace.

## Findings

**Prioritize blocked UInt8 at 5³ and 7³, then hierarchical UInt16.**
The network is a useful independent 3³ specialization. Preserve the current
selection fallback for Float32, small scratch buffers and other cases.
All 1,680 timed Rust passes agreed exactly with production and recorded
zero Rust heap allocations during application. All 48 matched volume cases
agreed with MATLAB on every voxel. This is evidence for a production trial.
No host or library dispatch changed.

### Large XY planes

Warm milliseconds for **one** 1024 × 1024 interior plane, zero exterior
on XY. Each time pair is production selection → candidate. The same
candidate is used for both distributions. Ratios use unrounded timings.

| Type | K | Candidate | LMIP ramp (ms) | Gain | Full-range random (ms) | Gain |
|---|---:|---|---:|---:|---:|---:|
| UInt8 | 3 | Network | 42.14 → 22.05 | 1.91× | 133.91 → 21.39 | 6.26× |
| UInt8 | 5 | 64-column strip | 219.07 → 22.70 | 9.65× | 294.06 → 37.78 | 7.78× |
| UInt8 | 7 | 64-column strip | 506.28 → 27.12 | 18.67× | 584.74 → 40.57 | 14.41× |
| UInt16 | 3 | Network | 43.44 → 21.47 | 2.02× | 137.50 → 21.36 | 6.44× |
| UInt16 | 5 | Two-level faces | 221.60 → 47.42 | 4.67× | 300.09 → 99.17 | 3.03× |
| UInt16 | 7 | Two-level faces | 526.65 → 101.08 | 5.21× | 607.94 → 205.08 | 2.96× |

At 7³ this gives 38.7 and 25.8 million output voxels/s for UInt8 on the
ramp and noise respectively. UInt16 reached 10.4 and 5.1 million/s. The
ramp visits only one UInt16 high-byte group, reducing updates and keeping
the fine counts localized. The full-range result matters for deployment.

- The network has stable wide-plane cost and no additional caller scratch.
  Some ramp cases favor histograms at 3³. The network is a stronger general
  choice for the tested noisy inputs and avoids data-dependent dispatch.
- Across the twenty 5³ and 7³ byte comparisons, 128 columns reduced median
  time by about 3% relative to 64, at almost twice the scratch. Sixteen
  columns cost about 17% more time. Start with 64, needing 17 KiB at 5³
  and 17.5 KiB at 7³. A 16-column alternative takes 5.5 KiB at 7³.
- For UInt16 5³, compact counts halved scratch with timings within 3%
  of ordinary counts across ten comparisons. Prefer them for a production
  trial. Keep 16-bit counters for 7³. No inference about 9³ or larger.

### Matched MATLAB runs

Candidate speedup relative to `medfilt3`, min–max across the four
complete volumes. Same candidate choices as above. These comparisons
include a larger proportion of boundary work than a 1024³ volume.

| Type | K | Zero padding | Symmetric padding |
|---|---:|---:|---:|
| UInt8 | 3 | 2.67–3.44× | 1.79–3.82× |
| UInt8 | 5 | 2.21–4.44× | 2.56–4.17× |
| UInt8 | 7 | 2.56–5.41× | 3.44–5.98× |
| UInt16 | 3 | 3.83–4.71× | 3.13–4.74× |
| UInt16 | 5 | 1.58–2.89× | 1.62–2.95× |
| UInt16 | 7 | 1.58–2.19× | 1.59–2.39× |

For example, the reflected 7³ bone case cost 36.8 vs 220.0 ns/voxel
for UInt8 and 158.4 vs 277.8 for widened UInt16. High gains over the
current reflected Rust path also reflect its per-voxel boundary gather.

### Recommendations from the trial

The refreshed StackProcessing `benchmarks/results/raw.csv` at `ebe272f4`
confirms the reported 1024³ medians across three runs. Its timer includes
TIFF I/O. MATLAB uses symmetric borders there, runs without the single
computational thread flag and materializes a volume. StackProcessing
uses zero exterior. The new trials isolate compute. They do not predict
end-to-end speedup or identify MATLAB's internal algorithm.

At the time of the trial, `Native.MedianRequirementsFor` had no dtype argument.
Keep its minimum workspace valid. For the larger integer kernels add
an optional typed preferred-scratch query and accept larger active
scratch on the existing plane call, with explicit capacity and layout
validation. Check the managed and native length checks together before
changing either. Account for the actual pool rental capacity per worker.
StackProcessing still owns the clipped Z range, worker count, pinning and
buffer retirement. No histogram needs to cross a call boundary.

Repeat the full 1024³ host pipeline at matched padding, I/O and worker
settings, including a real high-bit-depth scan. Check throughput and live
memory on x86-64 and other ARM hosts before choosing defaults. The whole
Rust benchmark process peaked at 63.75 MiB on macOS (`ru_maxrss`).
That includes input generation buffers loaded from disk, verification
copies and several workspaces. It is not a per-kernel RSS measurement.

## What changes in each algorithm

| Method | Work | Additional caller scratch per active call |
|---|---|---:|
| `select` | Production gather and order statistic | K³ samples |
| `network` | 27 real votes and five maxima, odd-even merge network retaining wire 13 | None |
| `faces` UInt8 | Rolling 16 groups × 16 bins | 544 B |
| `faces` UInt16 | Rolling 256 groups × 256 bins | 131,584 B |
| `compact` UInt16, 5³ | Same groups with byte counters | 65,792 B |
| `col16`, `col64`, `col128` UInt8 | YZ histograms for a strip of B output columns plus both X halos | 256 × (B + K − 1) B |

The network processes 16 adjacent byte outputs or eight UInt16 outputs
together. Each lane selects its own exact 3D rank. Five maximum-valued
sentinels leave rank 13 unchanged even on all-maximum input. The code
uses safe Rust arrays. Apple arm64 release disassembly contains packed
`umin.16b`, `umax.16b`, `umin.8h` and `umax.8h`. Other compilers and
processors may vectorize differently.

The face algorithm initializes a cube once per row. It removes and
adds K² samples on each horizontal step. It updates group totals only
when a replacement crosses a group boundary, then finds the group and
the exact bin within it. Removing the last cube resets the counts without
clearing 65,536 bins per row. Counters start from zero on every plane.
The byte-count variant is restricted to 125 votes. Using it for 343
votes would allow overflow.

The blocked algorithm slides in Y within each X strip. Each column
contains at most 49 votes, so a byte per bin suffices. Change the
column by removing and adding K samples. Slide a separate 256-bin
UInt16 total across X by subtracting and adding entire column histograms.
The total and face lookups sum 16 bins at a time before scanning the
winning group. The fixed workspace depends on block width and radius.
No rolling state crosses a plane, no source is repacked, and no
worker pool or new dependency is required.

The table excludes caller input and output and fixed stack locals.
Examples include 512 bytes for the network wires or the column total,
and up to 49 borrowed row descriptors for faces. Compiler spills and
metadata can increase stack use. On a 1024² plane at radius 3, seven
borrowed input planes plus one output account for 8 MiB for UInt8 or
16 MiB for UInt16 before these workspace costs. Hosts can share retained
inputs between workers. Each simultaneous application needs separate scratch.

## Measurement protocol

Apple M1, macOS arm64, rustc 1.100.1 release, generic target, NumPy 2.5.5,
tifffile 2026.12.12 and MATLAB R2026b Update 1 (`-singleCompThread`).
ChunkProcessing base `761d2b3`. Single Rust caller, resident data, no I/O,
FFI or host scheduling in the clock. Input and output axes are ZYX with
X contiguous. MATLAB reads the identical bytes as XYZ in column-major
order. Cubic support and border policy are identical on every axis.

- `ramp` is `(3x + 5y + 11z) mod 256` as in StackProcessing's
  `benchmarks/tools/generate_tiff_stack.py`. `noise` is full-range
  uniform random with seed 42 + bit width. `smooth` applies [1,2,1]
  on each axis with wrapping, dividing once by 64 using integer floor.
  These volumes are 12 × 80 × 129.
- `bone` uses the central 12 × 128 × 128 slab of qim3d `5bb1a48`
  `qim3d/examples/bone_128x128x128.tif`. The scanner example is UInt8.
  The UInt16 case multiplies by 257 and still has at most 256 levels.
  No sample images are redistributed.
- `wide` and `wide_ramp` measure one interior output plane from
  7 × 1024 × 1024 input, full-range random and LMIP ramp respectively.
  Only the required Z planes are lent. Zero exterior on XY. MATLAB
  comparisons use complete volumes only.

The Rust driver checks the full selection result against saved MATLAB
output when requested. Each timed invocation writes a poisoned destination
and must agree with selection at every voxel. The zero reference uses
`median_plane_into`. Reflection uses `median_with_boundary_into` with
borrowed slabs, including constructing its stack descriptors inside the
timer. All paths include boundary handling and per-plane resets. The
candidates use prevalidated descriptors and omit general API validation.
Independent tests use full sorting and a separate coordinate fold.

Trial 0 is the first timed pass, trial 1 a further warm-up. Selection
also supplies the untimed reference. Report medians of trials 2–6.
Rotate Rust order within each case. MATLAB runs separately, checking all
repeats against its first result. MATLAB returns a newly allocated output
while Rust writes a reused destination. Thread limits are requested via
the MATLAB launch flag. CPU utilization was not independently measured.

## Reproduction

The `select` column calls the linked library with minimum scratch. With
the new implementation this runs the network at 3³. To reproduce the
historical selection timings, use the `e64ea29` core with this benchmark
workspace. For comparisons between production revisions use the
[separate F# driver](PRODUCTION.md#reproduce).

From the repository root with the read-only qim3d checkout and the data
dependencies above, run these commands. Adapt the executable path for
`CARGO_TARGET_DIR` if set.

```sh
work=$(mktemp -d)
cargo test --manifest-path benchmarks/Cargo.toml --release --locked --bin cp-median-trial
cargo build --manifest-path benchmarks/Cargo.toml --release --locked --bin cp-median-trial
python -B benchmarks/median/inputs.py "$work"
exe="${CARGO_TARGET_DIR:-benchmarks/target}/release/cp-median-trial"
"$exe" "$work" > "$work/trial.csv"
python -B benchmarks/median/summary.py "$work"
```

For the optional matched MATLAB run, use a fresh work directory with
the same generated inputs. Run before timing Rust to avoid competition
for cores and memory bandwidth.

```sh
matlab -singleCompThread -batch "addpath('benchmarks/median'); matched('$work')"
"$exe" "$work" --matlab > "$work/trial.csv"
python -B benchmarks/median/summary.py "$work"
```

Use `python -B benchmarks/median/summary.py` without arguments to
summarize the checked-in observations. The automated test itself needs
neither MATLAB nor the neighboring checkouts.
