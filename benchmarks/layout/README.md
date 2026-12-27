# Volumes and borrowed slices

For a fresh Apple M1 campaign see the [manuscript runner](study/README.md).
From the repository root, `sh benchmarks/layout/study/m1.sh --tool rust`
measures the current Rust kernels, Python and .NET bindings and the FFT.
The runner records which external measurements came from the archived AC studies.

Use the [AC power repeat](ac/README.md) for the Apple M1 release
measurements. It includes a [matched comparison](ac/summary/comparison.csv)
with the first campaign and a log of the machine's power source.

The [v0.1.0 report experiments](release/README.md) include matched
time and memory sweeps, independent external comparisons, storage
controls and diagnostic runs. Their [results](release/RESULTS.md)
and raw tables are separate from the earlier measurements below.

The Rust experiments separate descriptor count, pixel placement and
caller-managed streaming. The cross-language comparison measures a
5 × 5 × 5 Float32 median, strict thresholding and six-neighbour labelling. See [protocol.md](protocol.md) for the controls.
No manuscript or TeX installation is required to run the benchmarks.

The current Rust drivers use `View` and `ViewMut`. For historical comparisons
against d5d67cd or v0.1.0, use the [matching benchmark snapshot](release/README.md#matching-drivers)
at `a916f28` for both sides. The archived `owners.patch` still targets d5d67cd.

## Reproduce the summaries

Run from this directory. The scripts use only Python's standard library.

```sh
python3 -B controls.py
python3 -B tables.py
python3 -B package.py
```

The original layout and binding measurements are retained in `initial/`.
The first command prints the additional controls below. The second writes
seven LaTeX table fragments and two plot data files to `build/generated/`.
Use `tables.py --output DIR` to explicitly refresh those files elsewhere.
The third packages the experiment sources, licence and measurements as
`build/ChunkProcessing-experiments.zip`. An optional `--paper DIR` produces
a separate `build/ChunkProcessing-source.zip` from the top-level .tex and
.dat files in a local manuscript directory containing main.tex. Keep
the manuscript and the compiled PDF outside this benchmark directory.

The manuscript lives in the sibling repository `../ChunkProcessingReport`
relative to the ChunkProcessing root. From `benchmarks/layout`, use
`python3 -B package.py --paper ../../../ChunkProcessingReport` to read
the manuscript and write both archives locally. To check the tables before
packaging, run `tables.py` with a fresh output directory and compare its
nine files with the files beside `main.tex` in the report repository.

The local measurement bundle can include a source patch against
d5d67cd. To reproduce the tested tree without changing a checkout,
run the following in the extracted bundle, with REPO pointing at a
local ChunkProcessing repository containing that revision.

```sh
ROOT=$(mktemp -d)
git -C "$REPO" archive d5d67cd | tar -xf - -C "$ROOT"
patch -d "$ROOT" -p1 < kernels.patch
```

When building historical controls use `git -C "$REPO" archive` because
a temporary source tree has no Git metadata. The owners.patch and
kernels.patch files each apply to a fresh copy of the same revision.

## Reproduce the experiments

Trial or round zero is the initial run. Leave the archived records intact.
For new measurements, unpack the companion archive in a **fresh**
directory and run from there. If using a checkout directly, set REPO and ROOT to the absolute path of a
ChunkProcessing checkout containing the traversal changes. The historical
controls also require local Git object d5d67cd. Retiming replaces working copies
of the CSVs. Keep runs serial on an otherwise idle machine. Use Rust
1.100.1, Python 3.12 with NumPy 2.5.5 and SciPy 1.18.1, .NET 10,
CMake, a C++17 compiler and ITK 5.4. The MATLAB rows require the
Image Processing Toolbox. We used R2026b Update 1 on macOS arm64.
The Rust-only driver needs no installed packages. The slab control
was added after the initial five-route measurement. Its entry point
is selected by the extra argument. The extra mode check and table
preparation are outside timed regions.

```sh
set -e
rustc --edition=2021 -C opt-level=3 --crate-name chunkprocessing --crate-type rlib \
    "$ROOT/crates/chunkprocessing/src/lib.rs" -o libchunkprocessing.rlib
for driver in layout residency; do
    rustc --edition=2021 -C opt-level=3 --extern chunkprocessing=libchunkprocessing.rlib "$driver.rs"
done
./layout > layout.csv
./layout slabs > slabs.csv
python3 -B rss.py > rss.csv
```

rss.py uses POSIX wait4 with Darwin or Linux RSS units. The 1024-plane
resident case uses 512 MiB of active pixels. No part of this test needs
the neighbouring repositories.

```sh
cargo build --manifest-path "$ROOT/Cargo.toml" --locked --release \
    -p chunkprocessing-ffi --target-dir "$PWD/build/rust"
dotnet build "$ROOT/bindings/dotnet/ChunkProcessing.csproj" -c Release \
    --artifacts-path "$PWD/build" -p:UseSharedCompilation=false --disable-build-servers
export DOTNET_TieredCompilation=0
managed="$PWD/build/bin/ChunkProcessing/release"
cp build/rust/release/libchunkprocessing_ffi.dylib "$managed/"
export PYTHONPATH="$ROOT/bindings/python"
export CHUNKPROCESSING_LIB="$managed/libchunkprocessing_ffi.dylib"
cmake -S . -B build/itk -DCMAKE_BUILD_TYPE=Release \
    -DITK_DIR=/opt/homebrew/opt/itk/lib/cmake/ITK-5.4
cmake --build build/itk
for run in 1 2 3; do
    case "$run" in
      1) programs="arrays planes itk" ;;
      2) programs="planes itk arrays" ;;
      3) programs="itk arrays planes" ;;
    esac
    for program in $programs; do
        case "$program" in
          arrays) python3 -B arrays.py > "arrays-$run.csv" ;;
          planes) dotnet fsi --reference:"$managed/ChunkProcessing.dll" --exec planes.fsx > "planes-$run.csv" ;;
          itk) build/itk/itk_median > "itk-$run.csv" ;;
        esac
    done
done
export MANAGED="$managed" ITK_BIN="$PWD/build/itk"
sh run_masks.sh
for n in 1 2 3; do
    mode=--original-first
    if [ "$n" = 2 ]; then mode=--permuted-first; fi
    "$ITK_BIN/itk_masks" "$mode" > "threshold-control-$n.csv"
    modes="one-thread default-threads"
    if [ "$n" = 2 ]; then modes="default-threads one-thread"; fi
    for mode in $modes; do
        "$ITK_BIN/itk_masks" "--$mode" > "itk-$mode-$n.csv"
    done
done
for n in 1 2 3; do
    /Applications/MATLAB_R2026b.app/bin/matlab -singleCompThread -batch "compare_matlab($n)"
done
python3 -B tables.py
```

The two mask experiments use Float32 inputs. The threshold is strictly
greater than 127 or 0.125. The F# and ITK drivers pass the immediate
Float32 successor to inclusive operators. A scalar comparison and
a separate breadth-first search in masks.py generate all expected
bytes and component labels. The F# label driver pins checked fixture
arrays and calls cp_v1_label_u8 via a benchmark-only P/Invoke. The
raw records preserve this diagnostic. The comparison tables exclude
it because the binding has no corresponding public .NET volume call. ITK, SciPy and ChunkProcessing
return 32-bit dense labels. MATLAB bwlabeln returns doubles, which
are renumbered by first occurrence outside timing. MATLAB medfilt3
uses explicit zero padding. Its input has dimensions X,Y,Z so linear
storage matches the other drivers. Each MATLAB process runs all three
operations. The median and mask trials ran separately in
the other hosts. See protocol.md for timing and verification details.

Use a POSIX shell such as bash. The initial Python process creates
the same two raw inputs and independent references as all subsequent
Python processes. The C++ and F# programs read them before timing.
The three formal runs exclude a separate compilation and setup pilot.
Timing precision and outliers on the measured host are visible in
the raw records. These experiments do not establish end-to-end speedups
or performance on another processor.

## Float32 threshold controls

The original [ITK filter timer](itk_masks.cpp) covers only Update().
The Apple Clang release build used `-O3 -DNDEBUG`. The timer excludes
compilation, loading, filter construction, Modified() and verification.
All CSV times are **nanoseconds**. The first call is trial 0, excluded
from the process medians. On the ramp, those first calls took
1.32–1.98 ms and the three retained process medians ranged from
1.27 to 1.30 ms. On the uniform input the corresponding ranges
were 2.85–3.02 ms and 2.88–2.98 ms.

The separate order control uses the same standard ITK filter and
timer. It reorders samples and reference mask bytes together outside
the timed region. The second launch tests the permuted image first.
All 84 complete mask comparisons passed. These measurements are
separate from the original cross-language rows.

| Input order | Median (ms) | Range of process medians (ms) |
|---|---:|---:|
| Ramp | 1.238 | 1.236–1.445 |
| Shuffled ramp | 3.058 | 3.046–3.270 |
| Uniform | 2.838 | 2.835–2.847 |
| Sorted uniform | 1.186 | 1.184–1.193 |

The Apple M1 release binary's scanline loop contains scalar comparisons
and conditional branches for ITK's inclusive interval. Sample order
changes the time even at fixed foreground count. Branch prediction is
one plausible explanation. We did not measure hardware counters.

The thread control used the same binary for both settings. The standard
ITK configuration on this machine allowed eight threads and 32 work
units. These are configuration limits. Actual simultaneous CPU use can
vary. Each row summarizes three process medians, with all 84 outputs
checked across the two images and settings.

| Input | One thread (ms) | Default (ms) | Default range (ms) | Speedup |
|---|---:|---:|---:|---:|
| Ramp | 1.242 | 0.284 | 0.277–1.084 | 4.38× |
| Uniform | 2.860 | 0.621 | 0.553–1.336 | 4.60× |

The main comparison uses one ITK thread and work unit, MATLAB with
one computational thread and synchronous ChunkProcessing calls.
NumPy and SciPy use their default settings without a forced thread cap.

## Matched descriptor experiment

The threshold and maximum follow-up compares two Rust builds. The included
owners.patch contains the changes to view.rs and window.rs relative to
d5d67cd, under the project's MPL-2.0 licence (see LICENSE). Starting
from the extracted experiments archive with ROOT set as above, use
fresh source trees. These commands leave the checkout untouched.

```sh
set -e
work=$(mktemp -d)
mkdir -p "$work/base" "$work/candidate"
for v in base candidate; do
    git -C "$REPO" archive d5d67cd crates/chunkprocessing/src | tar -xf - -C "$work/$v"
done
patch -d "$work/candidate" -p1 < owners.patch
for v in base candidate; do
    rustc --edition=2021 -C opt-level=3 --crate-name chunkprocessing --crate-type rlib \
        "$work/$v/crates/chunkprocessing/src/lib.rs" -o "$work/lib$v.rlib"
    rustc --edition=2021 -C opt-level=3 --extern chunkprocessing="$work/lib$v.rlib" \
        owners.rs -o "$work/driver-$v"
done
python3 -B owners.py "$work/driver-base" "$work/driver-candidate" > owners.csv
python3 -B tables.py
```

owners.py alternates launch order over four pairs of processes. For each
of 44 cases per process, owners.csv records the initial sweep separately
from the median of the next eleven. The driver checks every output
against a scalar reference outside timing. The paper reports medians
across the four process medians. Use the archived CSV for the original
numbers. Rerunning the timings will produce different values.

## Additional fixed-address controls

Single worker on Apple M1, macOS arm64, rustc 1.100.1, optimization level 3,
d5d67cd with owners.patch. Timings in microseconds for one Float32
32 × 128 × 128 buffer, partitioned into equal contiguous Z slabs.
One descriptor uses the dense path. All cases share the same pixel addresses.
Each entry is the median of three process medians, each over twelve timed
sweeps with rotated order. The range gives the three processes' smallest
and largest 32-to-1 ratios. All 1,404 sweeps including warm-ups matched
independent scalar references.

| Operation | 1 view | 8 views | 32 views | 32 / 1 | Range |
|---|---:|---:|---:|---:|---:|
| Crop | 55.85 | 97.19 | 123.23 | 2.21× | 2.18–2.24 |
| Gaussian X | 413.75 | 806.46 | 1062.56 | 2.57× | 2.56–2.57 |
| Gaussian Z | 468.25 | 791.62 | 1040.56 | 2.22× | 2.21–2.22 |
| Gaussian XYZ | 934.17 | 1338.98 | 1587.52 | 1.70× | 1.69–1.70 |
| Nearest resize | 265.27 | 817.04 | 1168.52 | 4.41× | 4.40–4.47 |
| Linear resize | 1922.60 | 5849.77 | 9024.65 | 4.69× | 4.65–4.69 |

Crop selects 30 × 120 × 120 at offset (1, 4, 4). Each Gaussian pass
uses [1, 2, 1]/4 and zero exterior. Resize maps endpoints to 17 × 65 × 65.
The dimensions give exact binary fractions for all interpolation weights.
The table compares layouts within each operation. Output sizes differ
across operations. Planning and allocation are excluded.

The baseline resize kernel resolved a source span per sample, up to
eight times per linear output. For axis-aligned resize a whole output
row shares at most two source Z planes and four source rows. Resolve
these once for complete rows in Z slabs. A general affine transformation
can cross many planes along X and needs a separate analysis. Crop can
traverse intersections. Gaussian can reuse the owner for the first
pass, or a bounded set of owners for Z taps. See the matched traversal comparison below.
The measured ratios include all traversal differences between layouts.
They do not isolate search instructions or predict a realized speedup.
The Rust Window experiment does not measure host-specific plane APIs.

To repeat after building the paired drivers above in a fresh directory,
use the same candidate library and a separate process for each run.

```sh
rustc --edition=2021 -C opt-level=3 --extern chunkprocessing="$work/libcandidate.rlib" controls.rs -o "$work/controls"
for run in 1 2 3; do
    "$work/controls" > "controls-$run.csv"
done
python3 -B controls.py
```

## Files

- layout.rs and layout.csv cover the resident routes. slabs.csv holds the fixed-address experiment.
- residency.rs, rss.py and rss.csv cover the separate memory experiment.
- arrays.py, planes.fsx and itk_median.cpp measure the median filter.
- masks.py builds the threshold and label references. run_masks.sh runs the Python, F# and ITK drivers.
- compare_matlab.m measures all three operations in one MATLAB process per round.
- arrays-N.csv, planes-N.csv, itk-N.csv, mask-*-N.csv and matlab-N.csv retain the individual calls including warm-up.
- tables.py regenerates the new measurement tables and graph coordinates.
- protocol.md records the initial comparison design.
- package.py builds source and measurement archives from explicit lists.


## Traversal across operations

The matching baseline for this comparison includes the threshold and
maximum changes in owners.patch. Build it as libcandidate.rlib above.
Compile the library under test and the drivers separately as follows.
Run from an extracted copy of the experiment archive. ROOT points to
the checkout containing the generalized traversal changes.

```sh
rustc --edition=2021 -C opt-level=3 --crate-name chunkprocessing --crate-type rlib \
    "$ROOT/crates/chunkprocessing/src/lib.rs" -o "$work/libnew.rlib"
for v in candidate new; do
    for driver in controls owners parity; do
        rustc --edition=2021 -C opt-level=3 --extern chunkprocessing="$work/lib$v.rlib" \
            "$driver.rs" -o "$work/$driver-$v"
    done
    "$work/parity-$v" > "$work/$v.raw"
done
cmp "$work/candidate.raw" "$work/new.raw"
python3 -B owners.py "$work/controls-candidate" "$work/controls-new" extra > traversal.csv
python3 -B owners.py "$work/owners-candidate" "$work/owners-new" > retention.csv
python3 -B compare.py traversal.csv
python3 -B compare.py retention.csv
```

The off-timer parity driver compares 28 shapes in dense and uneven
storage, both resize modes, a shear and all eight subsets of Gaussian
axes in each profile. The 1,064 calls produced identical Float32 bits
across both builds. Independent checks run in the measurement drivers.

[Measurements](traversal.csv) on Apple M1 in microseconds per complete
Float32 call. For each of four pairs of fresh processes the runner
alternates launch order. Each process rotates six layouts, excludes the
first visit to each case and takes the median of twelve subsequent
visits. This table uses the median of those four process medians.
Speedup is baseline divided by the new time for **32 independent planes**.
The dense columns use one input view in a singleton list, the direct
dense path. Every output in 11,232 sweeps matched the scalar checks.

| Operation | Width | Dense before | Dense after | Planes before | Planes after | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| crop | 128 | 57.36 | 47.71 | 123.03 | 46.82 | 2.63× |
| gauss_x | 128 | 418.82 | 282.57 | 1083.79 | 285.41 | 3.80× |
| gauss_z | 128 | 477.24 | 320.68 | 1051.62 | 323.33 | 3.25× |
| gauss_xyz | 128 | 959.74 | 818.74 | 1618.36 | 819.25 | 1.98× |
| gauss_y | 128 | 473.45 | 300.85 | 1068.11 | 303.09 | 3.52× |
| reflect_xyz | 128 | 917.29 | 809.59 | 1591.57 | 812.38 | 1.96× |
| nearest | 128 | 263.54 | 45.86 | 1183.09 | 49.34 | 23.98× |
| linear | 128 | 1999.78 | 301.17 | 9106.36 | 307.02 | 29.66× |
| shear | 128 | 2908.37 | 1393.46 | 10362.17 | 1492.83 | 6.94× |
| crop | 256 | 163.35 | 148.25 | 296.08 | 151.74 | 1.95× |
| gauss_x | 256 | 1644.27 | 1119.33 | 4232.58 | 1127.83 | 3.75× |
| gauss_z | 256 | 1864.05 | 1277.80 | 4213.56 | 1285.23 | 3.28× |
| gauss_xyz | 256 | 3795.46 | 3227.31 | 6394.11 | 3221.31 | 1.98× |
| gauss_y | 256 | 1867.41 | 1193.57 | 4294.99 | 1201.37 | 3.58× |
| reflect_xyz | 256 | 3518.25 | 3135.85 | 6349.16 | 3134.16 | 2.03× |
| nearest | 256 | 1040.67 | 177.80 | 4693.66 | 187.04 | 25.09× |
| linear | 256 | 7990.60 | 1177.66 | 35716.52 | 1173.60 | 30.43× |
| shear | 256 | 11719.97 | 5525.99 | 41528.23 | 6244.20 | 6.65× |

The inputs have depth 32, square planes and the same five-bit sequence
as the original Float32 probe. Crop removes one plane and four rows or
columns from each side. Resize and shear produce 17 × (W/2 + 1) × (W/2 + 1)
samples. The shear uses source (Z + X/16, Y + 1/2, X + 1/4).
Gaussian X, Y, Z and XYZ use zero exterior. The reflected case uses
ZYX order. Both use the same three taps. The four remaining layouts
are 16 or 32 views at fixed addresses, nine unequal Z slabs of depths
1, 3, 2, 7, 2, 1, 6, 9, 1 and two views split halfway along X.
Timings include window validation and exclude planning, construction
of input views, allocations, reference checks and language bindings.

The improvement combines direct indexing of uniform slabs with changes
in traversal. In particular resize reuses Y and Z coordinates and row
addresses and validates partial coverage at the extremes. This explains
why the gains can exceed the old partition penalty. Direct plane and
axis calls such as StackProcessing's resize pair already receive
resolved buffers. No pipeline speedup can be inferred for them.

[Threshold and maximum controls](retention.csv) compare the same two
builds using the 11-layout driver. For separately allocated planes
both operations were within 1.3% at both widths. The 16-view maximum
on 128-wide rows took 330.19 versus 307.31 µs, a 7.4% increase.
At width 512 the 16- and 32-view threshold times rose 7.0% and 5.3%.
A [repeat](retention-repeat.csv) found a 6.4% increase for the
16-view maximum and about 3% increases for both threshold layouts.
The 32-plane maximum stayed within 2% in the repeat. Track them separately from the independently allocated
case. The wide-support Gaussian fallback and dense-volume bindings
need their own measurements on each target.
