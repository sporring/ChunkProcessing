# CPU and streaming benchmarks

[Mixed stretch and field cross products](fields/README.md) compare pooled and fused .NET calls, same-type controls and F# vector kernels.

[Histogram queries and selection](histogram/README.md) compare explicit and implicit coordinates, view reuse and lower medians from raw samples.

[StackProcessing regression probes](stack-regressions/README.md) compare UInt8 convolution through .NET and six-connected slab labelling on the M1.

[CPU probe](cpu/README.md) compares portable, shipping and host-tuned builds on macOS, Linux and Windows. Start here for a new machine.

[Unequal matching and sparse filters](PERF45.md) compares compact pair records and filter metadata, sparse medians and mixed-output extrema.

[CPU operators](operators/README.md) compares saturation, statistics, vector arithmetic, binary masks and extrema, with a separate packed-mask control and cross-target assembly probes.

[Packed morphology](packed/README.md) measures full line chains with byte endpoints, UInt16 thresholding, and packed endpoints. Separate streaming processes measure peak RSS.

[Named matrix components](SYMMETRIC_TENSOR.md) compares six borrowed component slices with the ordered array interface.

[Plane windows](PLANE_WINDOW.md) compares exact and reused input intervals for morphology, convolution, Laplacian and median.

[Generic convolution](GENERIC_CONVOLUTION.md) compares 3D windows, fixed planes and individual axis calls at the specified arithmetic precision.

[Owner lookup](WINDOWS.md#threshold-and-maximum-owner-lookup) compares fixed addresses, independent slabs, clipped halos, packing and X splits for threshold and maximum.

[HDF5 region I/O](hdf5/README.md) compares h5py with the Rust adapter.
[TIFF Deflate backends](tiff/DEFLATE.md) compare throughput,
compressed size and live codec storage.

[Zarr resident I/O](zarr/VOLUME.md) compares raw, Zstd and Blosc transfers in qim3d with controlled concurrency.

[Zarr block I/O](zarr/README.md) measures the optional binding in the StackProcessing pipeline.

[TIFF and BigTIFF](TIFF.md) measures the optional production page APIs,
independent verification, codec allocations and a 4 GiB stack.

[Whole-array filters and borrowed channels](QIM_BUFFERS.md) cover issues #4–6.

[Int64 and UInt64 image samples](INTEGER64.md) cover thresholds,
point sampling and sparse replay, with a separate qim3d integration trial.

[Batched eigensystems and prepared equalization](batched/README.md)
compare the current host arithmetic with the matched .NET bindings and
include an independent LAPACK validation step.

[FFT plans](fft/README.md) compare dense and split passes, with a separate
large-volume memory check and an opt-in FFTW reference.

[Array revision 2](ARRAY_ROUND_TWO.md) measures complete Python calls
with fresh and reused storage. [Scale detectors](keypoints/README.md#scale-detectors)
covers the Hessian, LoG and stateless DoG plane calls.

[Harris and Förstner](keypoints/README.md) compares a rolling .NET
composition with separate and fused gradients and Rust `StructureTensor`.
The correctness-only mode uses direct Float64 Gaussian sums.

See the [in-memory comparison](RESULTS.md), [convolution and raw I/O study](CONVOLUTION.md) and [raw CSV files](results/). These opt-in benchmarks live in a separate Cargo workspace. Routine library tests do not compile them, time code or start clients. The CPU benchmark depends only on the local crate. No application or binding code changes are required.

See [additional CPU measurements](EXTENSIONS.md) for the standalone Rust driver, complete .NET binary chains, packed RGB lookup, independent vector chunks and the impact of tiered compilation.

The [Float32 clamp benchmark](clamp/README.md) compares strict and extended bounds on identical finite inputs through .NET.

The [outer product benchmark](outer-product/README.md) compares one pinned .NET call with the StackProcessing F# SIMD loop, including allocation checks and first-call timings.

The [ordered equalization and noise benchmark](REPLAY.md) compares the three host mappers and checks seeded noise across partitions.

The [typed span measurements](TYPED.md) compare statistics, projections, left-edge histograms, casting and fused stretch with managed and composed baselines.

The [plane and slab comparisons](PLANES.md) cover geometry, signed distance, Sobel, fused derivatives and additive histograms against the StackProcessing native library and F# entry points.

The [single-axis benchmark](AXIS.md) compares complete typed XYZ chains through .NET against StackProcessing C++ and the fixed-plane API, with the same borrowed planes and intermediate storage.

The [wide correlation and reflected Gaussian comparison](WIDE.md) separates Float64 fused arithmetic from contiguous row reuse.

The [separable Gaussian benchmark](GAUSSIAN.md) compares reflected ZYX passes against SciPy on UInt16 volumes, including single-axis timings and a width sweep.

The [Float32 median trials](median/FLOAT.md) compare exact ranks, SIMD partitioning and reuse of neighboring samples.

The [production integer median benchmark](median/PRODUCTION.md) compares .NET plane calls with the previous build.
The [integer median experiment](median/README.md) tests SIMD networks and rolling histograms against selection and MATLAB.

The [median comparison](MEDIAN.md) includes a Rust-only dense and slab benchmark and an optional .NET rolling-window benchmark with StackProcessing's native library.

[Non-flat morphology row cache](WIDE_MORPHOLOGY.md#row-cache-comparison) compares sparse and dense supports on deep and shallow volumes.

## Managed timing policy

For steady-state measurements use Release and disable tiered compilation
before process startup. [Directory.Build.props](Directory.Build.props)
sets this default for benchmark executables built here. F# Interactive,
generated projects and binaries supplied by another checkout can use
`DOTNET_TieredCompilation=0` in the launching environment. For a separate
production-style comparison set it to `1` on .NET 10. Record the setting
with each run. Keep earlier data under its original settings.

Keep the first visit and warm-ups separate. Exercise each measured method,
type and native entry point before summarizing warm calls. First-use JIT,
pinning setup, native loading and faults can remain in cold measurements.
For end-to-end startup studies include those costs explicitly. Keep
ReadyToRun at the runtime default. Turning off tiering still permits JIT
compilation. Native AOT would require a separately published executable
and a distinct measurement series. The library imposes no runtime policy
on applications.

See the [.NET runtime compilation settings](https://learn.microsoft.com/en-us/dotnet/core/runtime-config/compilation)
and [Native AOT deployment](https://learn.microsoft.com/en-us/dotnet/core/deploying/native-aot/).

## TIFF and Zarr

The [storage results](STORAGE.md) compare full-block reads, writes and streaming copies with the [optional storage harness](storage/README.md). Its isolated Cargo workspace includes format libraries. The [archived Zarr.NET error report](https://github.com/sporring/ChunkProcessing/blob/75ed471/docs/ZARRNET_BLOSC_REPORT.md) describes the Blosc cases excluded from those measurements.

## Run Rust only

Run from the repository root on a little-endian host. The driver needs Python 3.12 and NumPy. Use a temporary build directory and the Python environment described in the [reference instructions](../reference/README.md). The commands here use a POSIX shell and a single-configuration CMake generator.

```sh
out=$(mktemp -d)
cargo build --manifest-path benchmarks/Cargo.toml --release --locked --target-dir "$out/rust"
python -B benchmarks/run.py "$out" --backends rust > "$out/rust.csv"
python -B benchmarks/summarize.py "$out/rust.csv"
```

Use `--size 32` for a quick sanity check or `--size 512` for a larger run. The default is 256. The side must be a positive multiple of eight. Each trial uses a cube with X contiguous. The runner creates temporary raw inputs and independent expected volumes, invokes each backend in a fresh process, checks the complete final output and writes one CSV row per successful case. A mismatch stops the run. The parent holds whole test volumes and needs extra RAM and temporary disk space. Its memory is excluded from the child measurements.

## Threshold SIMD

The [threshold comparison](THRESHOLD.md) measures two builds in the same process, on the same buffers as NumPy. Build each revision with `cargo build --release --locked -p chunkprocessing-ffi` and save the two native libraries under distinct paths. Pass the corresponding DLL or shared library on other systems.

```sh
python -B benchmarks/threshold.py "$out/baseline.dylib" "$out/candidate.dylib" > "$out/threshold.csv"
```

## Typed convolution and batching

The [M1 measurements](BATCH.md) compare UInt16 convolution with the actual StackProcessing C++ kernel and record the historical savings from batching maximum. Current Python benchmarks use whole volumes. The same report covers bounded source and sink checks including cancellation.

## Borrowed windows

The [layout experiments](layout/README.md) compare dense volumes, borrowed
slices, clipped lists and packing. They include fixed-address controls for
descriptor overhead, live-memory measurements and a cross-language median
comparison. Regenerate the summaries directly from the archived CSVs.

The [maximum and convolution SIMD study](FILTER_SIMD.md) compares revised loops with the previous Rust implementation and isolates the effect of grouping rows. Its speedups are specific to the measured Apple M1 host.

After building the benchmark workspace, use these commands for the [window comparison](WINDOWS.md). The convolution sweep accepts the same shape and kernel options as the original resident sweep. The standalone maximum host checks every output against a direct cube oracle and includes thread creation and joining.

```sh
python -B benchmarks/sweep.py "$out" --backends rust rust-window > "$out/windows.csv"
python -B benchmarks/summarize.py "$out/windows.csv"
"$out/rust/release/cp-maximum" > "$out/maximum.csv"
```

## Refresh external measurements

Record the StackProcessing revision and implementation for every refreshed row. At `37b8a8a7`, the `stack` threshold in [StackBench.fs](StackBench.fs) and the four `stack` stencils in [stencils.fsx](stencils.fsx) call Rust through the host. Compare these as host overhead, including rentals, against direct calls. The histogram route in the stencil script still uses the managed `addDenseChunkInto` helper. Keep historical [C++ measurements](PLANES.md) separate. See [reference pins](../reference/README.md#historical-references) before running legacy probes.

Only build the backends you intend to run. Use the same host, power policy, software versions and worker settings across comparisons. Avoid other CPU-intensive jobs. Build products and raw inputs stay outside both read-only client checkouts.

- **StackProcessing.** Set `assemblies` to the absolute path of a matching Release build as described in [public stages](../reference/README.md#public-stages). If that example set `out` for another build, use a fresh output directory for the commands below. The benchmark host uses .NET 10 and the same AsyncSeq package as StackProcessing.
- **ITK.** Supply the installed native ITK CMake package. The path shown is for the measured Apple Silicon host.
- **Python.** Use the [pinned environment](../reference/README.md#qim3d). The backend called `scipy` uses NumPy for threshold, as in StackProcessing's Python benchmark. `numpy-bool` measures a second destination type.
- **MATLAB.** Set `MATLAB` to the executable if absent from PATH. Image Processing Toolbox is required for the morphology rows.

```sh
dotnet build benchmarks/StackBench.fsproj --artifacts-path "$out/stack" -c Release -p:StackDir="$assemblies"
cmake -S benchmarks -B "$out/itk" -DCMAKE_BUILD_TYPE=Release -DITK_DIR=/opt/homebrew/opt/itk/lib/cmake/ITK-5.4
cmake --build "$out/itk" --config Release
export MATLAB=/Applications/MATLAB_R2026b.app/bin/matlab
python -B benchmarks/run.py "$out" > "$out/all.csv"
python -B benchmarks/run.py "$out" --ramp > "$out/ramp.csv"
python -B benchmarks/summarize.py "$out/all.csv" "$out/ramp.csv"
```

To select backends, append e.g. `--backends stack rust`. The `--ramp` switch runs only threshold on the StackProcessing ramp. To repeat the JIT sensitivity check, compare `DOTNET_TieredCompilation=0` and `1` for StackProcessing runs with and without `--ramp`. Keep the two series separate.

## Convolution and raw I/O

The [convolution results](CONVOLUTION.md) include separate in-memory, copy and file-backed cases. Build as above with the matching native lowlevel library beside StackProcessing.dll. ITK also needs the ITKConvolution module. The F# project copies lowlevel into the benchmark output directory. The raw format and rolling buffer requirements are in the [stream specification](../spec/operations/raw-stream.md).

```sh
python -B benchmarks/run.py "$out" --convolution --backends rust > "$out/conv-rust.csv"
python -B benchmarks/run.py "$out" --convolution --backends stack scipy itk matlab > "$out/conv-clients.csv"
python -B benchmarks/summarize.py "$out/conv-rust.csv" "$out/conv-clients.csv"
```

The runner supplies synthetic, separate input and output paths. The low-level benchmark executables truncate their output on every file trial. Invoke them through the runner. They assume a validated shape and fresh temporary paths.

## Asymmetric kernel sweep

See the [binding measurements](BINDINGS.md) for running the same Rust kernel from F# and NumPy.

The [kernel size study](SWEEP.md) uses the same builds, worker settings and ten calls per process. The default runs Rust alone with a 64 × 96 × 128 ZYX input and cubic kernels of side 3, 5, 7 and 11. Supply `--kernels 3 7` to select a subset. Run each command separately to avoid contention.

```sh
python -B benchmarks/sweep.py "$out" --staged > "$out/sweep-rust.csv"
python -B benchmarks/sweep.py "$out" --backends stack scipy itk matlab > "$out/sweep-clients.csv"
python -B benchmarks/sweep.py "$out" --shape 64 96 127 --backends stack rust > "$out/sweep-odd.csv"
python -B benchmarks/sweep.py "$out" --io --staged --backends rust stack > "$out/sweep-io.csv"
python -B benchmarks/summarize.py "$out/sweep-rust.csv" "$out/sweep-clients.csv"
```

The harness writes the same Float32 samples and weights for each backend. It verifies the complete last output against a Float64 FFT reference outside the timer. The reference uses several padded whole-volume arrays, so keep the validation host's available memory in mind when changing the shape. The measured Rust driver uses a rolling input of k planes plus one output for `--io`. The `--staged` option adds a second Rust case that copies the window on every plane.

## Interpreting a new run

Compare matching case, shape, machine, build flags and runtime versions. Read the [protocol and limitations](RESULTS.md#measurement-protocol) before comparing memory or speed. The summarizer checks output digests across related rows within each CSV and prints a Markdown table. For the asymmetric sweep, it checks input and kernel hashes across clients and exact output hashes across buffering choices within a client. Keep each file to one runtime configuration. Preserve previous baselines when refreshing the originals. The [roadmap](../docs/ROADMAP.md#performance-and-memory-tests) describes the proposed regression policy.

See [whole-array filter comparisons](ARRAY_FILTERS.md) for the opt-in
SciPy timing and scratch measurements covering footprints, grayscale
opening, Gaussian boundaries and reflected Sobel.

[Dense derivatives and rectangles](ANALYSIS.md) includes the qim3d
public 7³ comparison, the larger size sweep, integer Sobel, shared
smoothing accuracy and tensor memory measurements.

See the [qim3d extension measurements](QIM3D_EXTENSIONS.md) for whole-array shear, Gaussian derivatives, structured morphology, cubic interpolation and floating eligibility checks.

The [widened morphology benchmark](WIDE_MORPHOLOGY.md) compares both
integer arithmetic profiles and reports the row-cache bytes separately.
