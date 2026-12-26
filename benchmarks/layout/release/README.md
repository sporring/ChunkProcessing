# ChunkProcessing 0.1.0 report experiments

[Results and interpretation](RESULTS.md) · [Plan](PROTOCOL.md) · [Host and provenance](MANIFEST.txt) · [Source hashes](DRIVERS.sha256)

Numerical code from tag `v0.1.0`, commit
`a2dbb1c6d888d6dc5ef4b95ac967d90e5d98e9f7`. The driver base is
`c2be85e8c7981c04567cdc7ff886301b76243e5e`, whose only change from
the tag was README.md. The new benchmark files are identified by content
hash, independently of the library release. No report checkout is required.

## Matching drivers

The recorded hashes identify the drivers before the Rust view types were
renamed. For the original release, AC repeats and Linux replication, use
the companion archive or extract the matching drivers from Git. From the
repository root, set `RELEASE` to a separate, fresh v0.1.0 checkout with
full history and run

```sh
git archive a916f28 benchmarks | tar -xf - -C "${RELEASE:?}"
cd "$RELEASE"
```

Run the commands below there. The current development drivers use the
current Rust API and have different checksums.

## Using the data

Run from the repository root with Python 3.12. Summary regeneration needs
only the standard library. The audit checks coverage, values, join keys and
reproducibility against the archived tables.

```sh
dir=benchmarks/layout/release
python3 -B "$dir/test_release.py"
python3 -B "$dir/analyze.py" "$dir/raw" benchmarks/layout/build/regenerated
python3 -B "$dir/figure.py" benchmarks/layout/build/regenerated
python3 -B "$dir/verify.py"
shasum -a 256 -c "$dir/DRIVERS.sha256"
shasum -a 256 -c "$dir/DATA.sha256"
```

These commands also work from the root of the extracted companion ZIP.
To rebuild the executables, extract the archive over a fresh checkout of
`v0.1.0` with its Git history. Large arrays and binaries are excluded.
To regenerate the archive and both hash lists locally after verification,
run `python3 -B "$dir/bundle.py"`. The archive is written under
`benchmarks/layout/build/release`. To regenerate the preliminary tables
alone, use `python3 -B "$dir/analyze.py" "$dir/raw/preliminary" benchmarks/layout/build/preliminary`.

Join [runs](raw/runs.csv), [samples](raw/samples.csv) and [checks](raw/checks.csv)
on run_id. Each run is a fresh process. Times are milliseconds and memory
fields are bytes unless labelled MiB. Blank means inapplicable or unmeasured.
In A and D3, calls counts numerical invocations per sweep. In B, morphology and
the pilots it counts complete algorithm invocations, including multi-pass or
plane loops inside the timed routine. The FFT uses separate forward and inverse
measurements. Iteration is one-based. Warmup=1 marks excluded calls. Preserve failures and
retries separately. The order field is the position in the scheduled block,
including alternatives skipped on later repetitions. UTC timestamps give true
chronology. System load and vm_stat counter deltas cover the host, including
background services. Swapins and swapouts count pages, not bytes or process
faults. The peak is the child high-water RSS from wait4, including runtime,
setup and verification. It excludes the parent, filesystem cache outside
the process and any other processes a runtime might start. Darwin reports
bytes and Linux reports KiB.

[Process table](summary/processes.csv) records the first visit and warm
medians. [Matrix](summary/matrix.csv) reports the median of those medians
and their min/max across launches, and the same statistics over one RSS
peak per process. Mvox/s counts final voxels, uses complete sweeps in A
and numerical calls elsewhere (forward only for FFT). Repeated calls
within one launch never count as independent processes.

## Reproducing the runs

Use an otherwise idle Mac, the tool versions in MANIFEST.txt and a clean
build directory. Keep CP_RAW distinct from the archived data. Launches
resume by run ID, so use a new directory for changed tools or inputs.
The runner checks the source tree against the tag. Run serially. Several
GB of local disk and a few GB of free memory are needed. Do not mix hosts.
No target-cpu=native, worker pool or storage pipeline.

```sh
dir=benchmarks/layout/release
out="$PWD/benchmarks/layout/build/release"
mkdir -p "$out"
export CP_RAW="$out/repeat"
export CP_HOST=m1  # change to identify the actual host
export MATLAB=/Applications/MATLAB_R2026b.app/bin/matlab
sh "$dir/compile.sh"
sh "$dir/itk.sh" -DITK_DIR=/opt/homebrew/opt/itk/lib/cmake/ITK-5.4
python3 -B "$dir/external.py" all 256 512
python3 -B "$dir/stream.py" 512 512 1024 32 35
python3 -B "$dir/fft.py" build
python3 -B "$dir/fft.py" 512
sh "$dir/run-additional.sh"
python3 -B "$dir/extra.py" 512 prepare labels
curl -Lf https://ftp.ebi.ac.uk/pub/databases/emdb/structures/EMD-5880/map/emd_5880.map.gz -o "$out/emd_5880.map.gz"
sh "$dir/run-diagnostics.sh"
python3 -B "$dir/analyze.py" "$CP_RAW" "$out/repeat-summary"
```

The Python environment for measuring uses NumPy and SciPy. With those
packages installed run `python3 -B "$dir/test_verification.py"` for
adversarial checks on relabelling and non-finite round-trip errors. Set CP_FEED
to an offline NuGet feed containing the published package to avoid a new
download. The FFT application references exactly ChunkProcessing 0.1.0.
MATLAB runs in batch mode with Image Processing Toolbox. For the primary
matrix, `cpu` in place of `all` skips MATLAB. The additional drivers
accept a space-separated CP_TOOLS such as `rust itk scipy`. Mark those
matrices incomplete. Trials use one computational worker. OpenMP, MKL,
OpenBLAS, Accelerate and ITK thread limits are one, ITK also requests
and prints one work unit. MATLAB uses -singleCompThread. Runtime support
threads, start-up and JIT behaviour remain tool-specific.

## A · Matched sweeps

[sweep.rs](sweep.rs) extends the previous residency and layout designs in
a separate executable. Every route uses Rust convolve_into with 27 unit
weights, positive zero exterior and Float32 z+y+x. Width and height
are 512. The resident volume and list keep full output. Windows rotate
q+2 independent input buffers (capped by depth) and immediately consume
up to q output planes. Packed adds one reusable contiguous staging region.
The clipped support is in global coordinates. Each input plane is filled
once. Allocation precedes the sweep. Page faults on first use remain
in the first visit. The sweep timer starts before generation and ends
after reducing the last output plane. It includes descriptor construction,
window validation, packing, numerical calls, timer overhead and consumption.
The inner timers enclose only convolve_into and, separately, copying into
staging. All four measured sweeps use the same buffers. The first is excluded.

The ordered checksum accumulates the index-weighted Float32 bits of each
plane modulo 2⁶⁴, then mixes each plane in Z order. A fifth untimed
verification sweep checks every bit against the analytical clipped sum
using the count and first moment on each axis. All four checksums must
match that sweep. No in-process oracle array. Plane counts use the largest
clipped support plus the corresponding output group and optional staging.
Capacity uses actual Vec capacities. Storage fields exclude metadata,
stack variables, allocator rounding and the 27 kernel coefficients.
Numerical scratch is zero caller bytes and a counting allocator rejects
any Rust heap request within a sweep. Copied bytes count staged payload
once, excluding reads. For g calls the packed path copies d+2(g−1) planes.

[Plot points and ranges](summary/throughput-rss.csv) pair Mvox/s with
MiB. [Budget choices](summary/budgets.csv) require every process peak
to fit and choose the greatest median throughput. Omitted budgets admit
no measured setting. These are sample winners, not guaranteed optima.
[Volume/list ratios](summary/volume-list.csv) divide median volume time
by median list time for this convolution only.

## B · Five primary cases

[external.py](external.py) calls the original [run.py](../../run.py)
generators and backend command builder. Input and reference SHA256 files
identify each array. Timing excludes file I/O. Compare the complete tenth
destination byte for byte with the independent reference in the parent,
as in the historical protocol. Launches retain calls 4–10. At 256³ run
five processes for Rust, NumPy and ITK threshold and three for MATLAB and
the more expensive external operations. At 512³ run three per case.
Rotate case order and reverse or rotate backend order between launches.

| Measurement | Implementation and data handling |
|---|---|
| Threshold | Direct Rust threshold_into, UInt16 ≥128, one reused UInt8 output. NumPy greater_equal into a reusable Bool or UInt8 array. MATLAB allocates a logical comparison and converts to UInt8. ITK BinaryThresholdImageFilter emits UInt8. |
| Dilation, erosion | Direct Rust binary_lines with reusable rings, one pass for X, −Y and Z. Three sweeps produce the anchored eight-voxel support. SciPy maximum_filter/minimum_filter allocate the result. ITK uses grayscale morphology filters. MATLAB uses imdilate/imerode and corrects three erosion faces inside the timer for zero exterior. |
| Convolution | Direct Rust convolve_f32_plane_into called once per plane on independent inputs, reusing a dense output. SciPy ndimage.convolve and MATLAB convn allocate each output. ITK ConvolutionImageFilter uses a constant boundary. Same Float32 3³ filter with centre 6/32 and 1/32 elsewhere. |

ITK Update runs on a modified input each time. ITK manages its output
storage. Its build script only adds explicit one-work-unit selection and
logging to the existing driver. The ramp is (3x+5y+11z) mod 256.
Seed 20261219 controls random UInt16 values, block masks with sparse
flips, and the separate convolution input. All comparisons retain both
NumPy paths. [Reductions](summary/reductions.csv) uses the smallest
competitor median separately for time and RSS. Positive values favour Rust.
The last row per size is the unweighted median of five percentages.
Incomplete sets have no aggregate. Never combine these with the smaller
Python and .NET binding studies.

## C · Storage controls

[Morphology](summary/morphology.csv) pairs B's ring results with the
two full-volume intermediate arrays of the same line implementation.
Radius-three dilation has seven line operations and is outside the five
cases. The Rust scratch estimate is the logical intermediate payload,
three or twelve planes in ring mode versus two volumes in full mode.

[FFT driver](fft.py) uses the Stream method of [Program.cs](../../fft/Program.cs)
with a checksum added during untimed inverse validation. Real XY writes
into the final spectral planes and complex Z runs in place. The control
adds a contiguous spectral batch and copies both ways. Forward and
inverse timings include the corresponding copy, exclude planning,
generation and checking, and use rounds 2–4. A single high water mark
covers both directions. Each launch checks all four rounds against
the procedural real input and logs relative L2 norms. Managed bytes
count allocations on the calling thread. Scratch and descriptor/pin table
are separate. The original three-process series remains in
[fft/memory.csv](../../fft/memory.csv).

## Extended B · Separate pilots

[extra.py](extra.py) expands the original layout fixtures to cubic
domains. Generate the same ramp and NumPy default_rng(42) uniform draws
in [−1,1), stored as Float32. Set all six faces to +0 so ITK's replicated
median exterior votes agree with constant zero. For 5³ medians compare
every bit of the final result by SHA256 with independent NumPy full sorting
of the 125 votes. Rust median_into uses 500 bytes of scratch, SciPy
median_filter and Rust reuse the destination, ITK MedianImageFilter
manages it and MATLAB medfilt3 creates a new array.

Prepare the masks outside each timing with strict thresholds 127 and
0.125 respectively. Six-neighbour labeling counts the cost of the
dense label image. Rust connected_components_into reuses a UInt32
destination and a parent table of ceil(N/2)+1 UInt32 entries.
ITK ConnectedComponentImageFilter and SciPy ndimage.label output Int32.
SciPy reuses its destination. MATLAB converts the input to logical before
timing and bwlabeln returns Double. Check each final output against a
separate breadth-first flood fill. Require integer-valued IDs, identical
background and both directions of the ID bijection at every voxel.
Numeric label hashes can differ. Keep one initial and six retained
calls per launch, three launches per setting. The sample table refers
to the final destination for each launch.

## D · Additional controls

1. [Native Linux replication](linux.sh) builds the original d5d67cd,
   d5d67cd with owners.patch, and v0.1.0 separately. Run with
   `sh benchmarks/layout/release/linux.sh` on native x86-64 Linux
   in a full clone. Results are host-specific. The script prints a new
   output directory containing the host manifest, parity hashes, every
   timing round and process peaks. [replicate.py](replicate.py) reports
   layout times relative to the volume and fixed-address times relative
   to one slab. The paired comparisons use the historical convention
   of baseline time divided by candidate time. See the parent
   [layout protocol](../protocol.md) for timer boundaries.
2. [Traversal](controls.py) generates isolated benchmark copies of
   v0.1.0. Use the existing controls.rs integer-weight resize and
   affine shear references. Assert full equality every round. Use
   independent counter builds for view_at calls and resize position
   evaluations. These are source-level counts, including dense lookups,
   not CPU instructions. The timed builds use no counters. Compare
   12 warm calls per launch in five rotated launch blocks. Each variant
   changes one choice at a time. Per-tap lookup replaces resize row
   borrowing. Binary search replaces direct uniform slab indexing.
   Recompute repeats the Y/Z fraction coordinates inside the interpolation
   loop, allowing compiler hoisting. Uncached shear refreshes both Z
   owners instead of reusing them. Other operations in each build
   are controls for code placement and timing noise. A ratio above
   one means more time than unmodified release code.
3. [Acquired image](acquired.py) uses the entire
   [EMD-5880 deposited density reconstruction](https://www.ebi.ac.uk/emdb/EMD-5880)
   under the [EMBL-EBI CC0 statement](https://www.ebi.ac.uk/pdbe/about/public-data-access-statement).
   This is a reconstructed scientific image, not raw detector data.
   Check the mode-2 header, axis order and SHA256. Read the stored
   224³ little-endian Float32 values directly with no rescaling,
   quantisation or face modification. Preserve total order including signed
   zeros and any non-finites. The three timed layouts use the same Rust
   median_into with radius two on a resident volume, independent planes or
   clipped plane lists. The latter keeps the source and output resident.
   Compare each launch's four checksums and verify the final destination
   against a complete total-order sort. In a separate diagnostic, reconstruct
   the rotating face and four pivots from the full box and previous exact
   answer. Attribute a hit to the first successful pivot. On a miss count
   all votes strictly between the tightest lower and upper pivots. The
   edge is the two-voxel shell whose support crosses a physical boundary.
   These are algorithmic counts obtained by replay, outside the timer.

[Preliminary large sweeps](raw/preliminary) and their
[separate summaries](summary/preliminary) preserve the three initial
launches per configuration surrounding a change in competing load.
They have their own run IDs with a pre- prefix. The primary table uses
five independent launches per setting following the change. See
[the protocol log](PROTOCOL.md) for the separation criterion.
