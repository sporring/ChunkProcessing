# StackProcessing regression probes

## Production binding

[Paired M1 results](m1/binding/summary.csv) from the development workspace
based on `20aa80f3` include the new Rust kernels and the calls from F#
through [Native](../../bindings/dotnet/Labels.cs). See the [source and
binary hashes](m1/binding/sha256.txt), [process log](m1/binding/host.txt)
and [raw calls](m1/binding/observations.csv). The HEAD line in the log
records the base used for the earlier prototype. The binding includes
uncommitted source changes. The test used the default .NET tiered JIT and
one computational thread with independent input and output planes. The
reference is the pinned StackProcessing F# code described below.

| Pieces | Numerical stage | F# (ms) | .NET to Rust (ms) | Median paired speedup |
|---|---|---:|---:|---:|
| 512² × (22 + 21) | Local scans, compaction, remap | 52.760 | 23.387 | 2.26× |
| | One seam | 0.431 | 0.259 | 1.66× |
| | Final remap | 6.297 | 5.362 | 1.18× |
| 1024² × (6 + 5) | Local scans, compaction, remap | 53.841 | 23.198 | 2.27× |
| | One seam | 1.617 | 1.025 | 1.58× |
| | Final remap | 6.973 | 5.470 | 1.25× |

The small global compaction took under 2 µs in all four medians.
Both routes matched the independent flood fill on every visit. The
[driver](Binding.fs) reused 262,145 and 655,361 UInt32 parent entries
respectively (1 MiB and 2.5 MiB plus four bytes). Peak provisional counts
were 67,672 and 73,776. This choice leaves room for a worst-case plane
without a capacity prepass on this ramp. A fragmented mask can need more.
The binding allocated zero managed bytes during all measured calls after
warm-up. The Rust [allocation test](../../crates/chunkprocessing/tests/slab_allocations.rs)
also exercises a fixed-size rental over 4,096 planes. Global table space
depends on the data. Scheduling, pool activity, storage and replay I/O
remain to be measured in StackProcessing.

## Protocol

Isolate the public .NET plane calls in two release builds from git, using
the same Rust compiler, SDK and host. No TIFF, task queue or other worker.
Use 1024² independently allocated ramp planes, interior z, physical zero
XY borders, uniform Float32 3³, 5³ and 7³ coefficients. Include 1³ as a
conversion/dispatch control and UInt8 threshold as the upstream label stage.
Compare a fixed centre against consecutive centres in a sliding window.
Preallocate all inputs, outputs and descriptor scratch. Compare every output
bit outside timing to a direct Float32 FMA oracle, nearest-even for integers.
Rotate cases over six fresh pairs, alternating version order. Keep two warm-ups
and seven observations per case. Report the median of process medians and
the median and range of within-pair current/release ratios. Inspect optimized
instructions. Treat changes of cache reuse as sensitivity checks only.

Measure six-connected labelling on two adjacent pieces of the StackProcessing
thresholded ramp (>=128). Use independent inputs, preallocated destinations,
one worker and no spool. Compare UInt32 and native-word Rust labels. Measure
seam equivalences, compaction and remapping separately. Require exact compact
IDs against a separate flood fill, including a bridge across a seam, and
count Rust allocations only inside timed calls. No timing is a TIFF estimate.

## 26 December 2026 on Apple M1

The isolated UInt8 calls do **not** reproduce a 16% or 10% regression.
Keep the convolution implementations. The initial prototype below used a flat output. The new binding above
uses separate output planes and supports smaller rentals.

### Convolution

[Source builds](m1/planes/summary.csv) of v0.1.0 (`a2dbb1c6`) and
`20aa80f3` used the same compiler, .NET SDK and default CPU target.
All values below are milliseconds per 1024² plane with consecutive centres.
Percentages use the median of the six paired ratios, so they can differ
slightly from the ratio of the two displayed medians.

| Type | Kernel | v0.1.0 | Development | Change | Paired range |
|---|---:|---:|---:|---:|---:|
| UInt8 | 3³ | 2.726 | 2.743 | +0.7% | −6.6 to +2.3% |
| UInt8 | 5³ | 12.082 | 11.952 | −1.3% | −5.8 to 0.0% |
| UInt8 | 7³ | 32.391 | 32.742 | +1.1% | −1.3 to +5.1% |
| UInt16 | 3³ | 2.852 | 2.252 | −21.5% | −25.6 to −17.8% |
| UInt16 | 5³ | 12.670 | 9.368 | −25.9% | −29.0 to −24.1% |
| UInt16 | 7³ | 34.035 | 34.326 | +0.8% | −3.7 to +3.6% |
| Float32 | 3³ | 1.405 | 1.393 | −0.8% | −8.3 to +7.2% |
| Float32 | 5³ | 5.703 | 5.707 | +0.1% | −4.6 to +1.6% |
| Float32 | 7³ | 18.417 | 18.391 | −0.2% | −2.4 to +1.5% |

[Retained binaries](m1/retained/summary.csv) are the managed/native pairs
found at the paths in StackProcessing's December 22 and 26 raw CSVs.
Their hashes differ from the fresh builds. The host logs record the actual
loaded files. There is no independent historical hash attestation. The
[three-caller control](m1/three/summary.csv) uses the same retained pairs,
three dedicated .NET callers and overlapping read-only windows. Each thread
owns its destination and workspace. Report the interval from first start to
last finish of each group of three, excluding barriers and verification.
This omits StackProcessing dispatch, pooling, scheduling and I/O.

| UInt8 | Dec 22 single (ms) | Dec 26 single (ms) | Dec 22 group (ms) | Dec 26 group (ms) | Paired group change |
|---|---:|---:|---:|---:|---:|
| 3³ | 2.728 | 2.738 | 2.895 | 2.942 | +1.3% |
| 5³ | 12.057 | 11.945 | 12.894 | 12.771 | −1.0% |
| 7³ | 32.386 | 32.749 | 34.419 | 34.753 | +1.0% |

- `Probe.cs` uses (3x + 5y + 11z) modulo 256 for every type, depth
  1024, first centre 512, and 1/k³ in Float32. Each valid term depends
  only on the centre phase and offsets. The oracle enumerates each phase
  and XY clipping class independently. All outputs passed. Warm measured
  calls had zero managed allocation. Native descriptor validation borrows
  the table directly. The .NET probe does not instrument the native heap.
- In [blocked_plane](../../crates/chunkprocessing/src/filters/convolution/mod.rs),
  both integer builds keep 128 Float32 sums (512 bytes) on the stack.
  The new 3/5-tap X loops reuse each sum across adjacent taps. In the
  optimized UInt8 5-tap interior, four outputs share a vector loop with
  five overlapping byte loads, two widening steps per load, UCVTF and
  five dependent FMLA instructions. The 7-tap path retains the shifted
  row loop with independent vector accumulators. The final store uses
  FRINTX and FCVTZU. Slice and clipped-tail checks remain. The vector
  interior has a loop backedge and no per-lane bounds trap. Inspect with
  `otool -tvV target/stack-regressions/HEAD/host/libchunkprocessing_ffi.dylib`
  and follow `_cp_v1_convolve_u8` to the UInt8 monomorphization.
- Repeating a fixed window gave +1.2%, −1.5% and +1.0% for UInt8.
  Advancing by one plane reuses k−1 planes. Neither test measures cache
  misses directly. The 1³ diagnostic did slow down for UInt8 (0.217 to
  0.265 ms) and UInt16 (0.224 to 0.260 ms). It includes validation, looping,
  one FMA and final conversion. It cannot isolate conversion alone. The
  absolute difference is under 0.05 ms, small relative to 5³ and 7³.
  UInt8 threshold (k=0 in CSV) took about 0.024 ms in both builds.

### Connected components

StackProcessing `0549865e` and `6da38c0c` use the same
`StackProcessing.Benchmarks/Program.fs` TIFF route through
`StackChunk.threshold<uint8>` and
`connectedComponentsSauf3DUInt8UInt32ParallelCollect`. The file
`src/StackProcessing.Core/StackConnectedComponents.fs` is unchanged.
UInt32 provisional IDs, parents, offsets, maps, spool and output are used
throughout. Several indices have a signed Int32 limit. The separate
`connectedComponentsSauf3DUInt8()` widens the completed labels. That
wrapper cannot increase the algorithm's capacity. The benchmark skips it.

The Rust [component labeling implementation](../../crates/chunkprocessing/src/morphology/labeling.rs)
already had UInt32 and usize labels in v0.1.0. On this host usize is
64 bits. Issue #8 extended source types. The Python dense interface
selects 32 or 64 bits by sample count. Neither Rust label path runs in
the StackProcessing TIFF test. For a six-connected checkerboard, a
1024³ volume can produce up to 536,870,912 objects, within UInt32.

Use the first two adjacent worker pieces of the 64-plane and 16-plane
windows split over three workers, measured serially. The thresholded
ramp produces 18 and 32 objects respectively in these partial domains.
The [default .NET run](m1/labels-tiered/summary.csv) gives these medians
in milliseconds per pair of pieces.

| Pieces | Stage | F# | Rust | Paired speedup |
|---|---|---:|---:|---:|
| 512² × (22 + 21) | Local label and compact | 53.299 | 27.605 | 1.93× |
| | One seam | 0.431 | 0.192 | 2.27× |
| | Final remap | 6.392 | 4.569 | 1.41× |
| 1024² × (6 + 5) | Local label and compact | 53.899 | 27.743 | 1.94× |
| | One seam | 1.620 | 0.738 | 2.19× |
| | Final remap | 9.447 | 4.629 | 1.82× |

Compacting the small seam table took under 2 µs in all four medians.
Local label timings include the local compaction and remapping pass.
Rust 64-bit local output took 27.964 and 28.289 ms, paired increases
of 1.7% and 2.4%, with twice the label and parent bytes. This control
never widens or narrows the label image. [Disabling .NET tiered
compilation](m1/labels/summary.csv) increased the F# local times to
98.593 and 97.080 ms. The two runtime configurations are distinct
campaigns. Their sensitivity warrants logging the setting in StackProcessing.
We have no evidence that the earlier TIFF runs differed in this setting.

The benchmark extracts the numerical routines from the pinned MPL-2.0
StackProcessing source into ignored build storage. The F# shim supplies
preallocated independent planes. Rust uses the existing
`connected_components_into` on independent source planes and one flat
destination per piece. The Rust seam, compact and remap routines in
`slabs.rs` are benchmark prototypes only. They join directly into a
caller-provided table, skip repeated label pairs, then use a zero slot
per piece for unconditional in-place remapping. No pair list is built.
Table initialization and F# stitcher construction are outside seam timing.
Rust checks the narrow and wide results before final remapping, which
can affect cache state. This prototype calls Rust directly.
Treat substage times as directional. Both implementations matched every
flood-fill ID. Small Rust controls also covered empty, full, checkerboard,
late bridge and fragmented masks.

The Rust label and seam timers recorded zero heap allocations. The F#
local timers allocated about 3.0 MB cumulatively for these inputs. The
Rust caller reserves 4 × (ceil(n/2) + 1) bytes of parents for the largest
piece, **11 MiB + 4 bytes or 12 MiB + 4 bytes** per worker. Only the
used prefix is touched. A smaller managed allocation count does not
imply a smaller peak working set. The probe holds both label widths, a
worst-case seam table and an independent oracle for validation only.
CSV allocation fields are managed bytes for .NET and heap allocation
counts for Rust. For local64 the baseline is Rust local32.

### Interpreting the TIFF timings

StackProcessing's archived `benchmarks/results/raw.csv` shows 512³
component runs of 1.12–1.21 s versus 1.59–3.32 s and 1024³ runs of
8.97–11.66 s versus 11.51–12.05 s. The newer file groups repeats by
case. The earlier order interleaves sizes. Both use series publication.
At 1024³ the UInt32 labels occupy 4 GiB. Retaining the last 16 planes
means writing and reading 3.9375 GiB each way before final TIFF output.
At 512³ with a 64-plane window, each spool pass covers 448 MiB. These
are logical bytes. Cache and writeback determine physical traffic.
The spool policy is unchanged and cannot by itself explain the delta.

The 1024³ medians in StackProcessing's `6da38c0c` summary are 11.67 s
and 255 MiB RSS for StackProcessing, 9.96 s and 6,918 MiB for ITK,
12.11 s and 6,825 MiB for Python/SciPy and 34.47 s and 7,189 MiB for
MATLAB. External results were retained from earlier runs. Process RSS
excludes much of the filesystem cache.

Next, hold the host and input fixed while alternating matched binding
pairs. Time the queue and worker join around `filterChunks` versus the
older `parallelCollectPlanes`, TIFF read/write, local SAUF, spool write,
replay and remapping separately. Use the same runtime settings and
record physical I/O. For a Rust pilot, use the new UInt32 plane calls and reusable parent
storage. Avoid repacking. Keep
the global identities, lifetime of equivalence tables, scheduling and
spool under host control. If capacity requires it, use wider global
identities with compact local IDs. The host must budget global state
separately because it can grow with the number of provisional objects.
Test fragmented data and full end-to-end memory before adopting a change.

### Reproduce

From the repository root on Apple Silicon with Rust, .NET 10, Python 3,
AC power and Low Power Mode off, use a fresh `target/stack-regressions`
directory. The F# reference needs sibling StackProcessing commit
`6da38c0c40afdb518438ac85ae920bd9b3b6a846`. Omit CANDIDATE for current HEAD.

```sh
b=benchmarks/stack-regressions
CANDIDATE=20aa80f364df3bce105bf039e540de0820fce8e4 bash "$b/build.sh"
python3 "$b/run.py" planes
python3 "$b/run.py" labels components fsharp
python3 "$b/run.py" labels-tiered components fsharp --tiered
# Build the new binding from this working tree, independent of CANDIDATE.
bash "$b/binding.sh"
python3 "$b/run.py" binding binding fsharp --tiered
python3 "$b/summarize.py" target/stack-regressions
```

The optional retained controls need the two local directories in
`retained.sh`. Compare the loaded hashes with the archived host logs.

```sh
bash "$b/retained.sh"
python3 "$b/run.py" retained dec22 dec26
python3 "$b/run.py" three dec22 dec26 --three
python3 "$b/summarize.py" target/stack-regressions
```

Each folder under [m1](m1) includes the host log with AC samples at
process boundaries, raw observations in launch order (visits 0 and 1 are
warm-ups), and generated summaries. The initial planes and labels runs
used DOTNET_TieredCompilation=0 before the explicit log field was added.
For retained binaries the revision lines identify the source builds
used to compile the probes. The per-launch hashes identify the libraries
loaded. No result includes TIFF or pooled queue costs.
