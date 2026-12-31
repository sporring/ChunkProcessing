# Benchmarks

Run from the root of a Git checkout. Release archives omit this directory
and the [development notes](../notes/README.md). Use a fresh output directory,
record the source revision, compiler, host and power settings, and check
the complete output before comparing timings.

| Question | Start here |
|---|---|
| Which CPU paths work best on this host? | [Cross-platform probe](cpu/README.md) and [current planar results](layout/planar/cross-platform.tex) |
| What still needs Windows verification? | [Platform decisions](cpu/CPU_REVIEW.md) and [Ryzen measurements](https://github.com/sporring/ChunkProcessing/tree/084a587/benchmarks/results/cpu) |
| How do volumes, planes and windows compare? | [Manuscript protocol and runner](layout/README.md) |
| What does reusing the real input save on a forward FFT? | [Preserving and destructive calls on M1](fft/m1/forward/README.md) |
| How much memory does a real FFT need? | [Matched FFT controls](layout/study/external.md#resident-itk-fft) and [latest ITK comparison](fft/m1/report/itk/README.md) |
| How do the median algorithms compare? | [Integer trials](median/TRIAL.md), [Float32 controls](median/FLOAT.md) and [boundary and wide-integer trials](median/BOUNDARIES.md) |
| What does packed morphology cost? | [Packed mask protocol](packed/protocol.md) |
| Does explicit padded mesh extraction reproduce StackProcessing's triangle order? | [Reference and timing driver](geometry/compare.py). Run `python3 -B benchmarks/geometry/compare.py --help` for the required release assemblies. |
| How do I measure storage? | [TIFF and Zarr harness](storage/README.md), [TIFF codec and heap probes](tiff/README.md), [Zarr](zarr/) and [HDF5](hdf5/) |

## Retaining evidence

Keep the current baselines, unresolved Windows comparisons and the AC
datasets used by manuscript replay. Add new measurements in a separate
directory and record what they supersede. Keep reusable drivers and
correctness fixtures independent of old timing files.

The [previous benchmark tree](https://github.com/sporring/ChunkProcessing/tree/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks)
contains the superseded reports, observations and commands. To replay a
historical analysis with its matching data and source, extract that snapshot
into a fresh directory. Do this before running scripts that read old CSVs
by convention, such as the original layout table generators.

```sh
history_dir=$(mktemp -d)
git archive 2bb1331 | tar -xf - -C "$history_dir"
```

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

The [threshold comparison](threshold.py) measures two builds in the same process, on the same buffers as NumPy. Build each revision with `cargo build --release --locked -p chunkprocessing-ffi` and save the two native libraries under distinct paths. Pass the corresponding DLL or shared library on other systems.

```sh
python -B benchmarks/threshold.py "$out/baseline.dylib" "$out/candidate.dylib" > "$out/threshold.csv"
```

## Planar images

The [planar check](PLANAR.md) measures Python and .NET Float32 gradients,
verifies both XY fields and checks managed allocations after warm-up.
It compares against an explicit singleton Z dimension. Use the
[manuscript runner](layout/study/README.md) to check ordinary 3D workloads.

## Borrowed windows

Use [maximum_batch.py](maximum_batch.py) for the Python volume check.
The [reference digests](maximum_hashes.csv) preserve the six input and
output pairs from the maximum comparison at `2bb1331`.

After building the benchmark workspace, use these commands for the window comparison. The convolution sweep accepts the same shape and kernel options as the original resident sweep. The standalone maximum host checks every output against a direct cube oracle and includes thread creation and joining.

```sh
python -B benchmarks/sweep.py "$out" --backends rust rust-window > "$out/windows.csv"
python -B benchmarks/summarize.py "$out/windows.csv"
"$out/rust/release/cp-maximum" > "$out/maximum.csv"
```

## Refresh external measurements

Record the StackProcessing revision and implementation for every refreshed row. At `37b8a8a7`, the `stack` threshold in [StackBench.fs](StackBench.fs) and the four `stack` stencils in [stencils.fsx](stencils.fsx) call Rust through the host. Compare these as host overhead, including rentals, against direct calls. The histogram route in the stencil script still uses the managed `addDenseChunkInto` helper. Keep historical [C++ measurements](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/PLANES.md) separate. See [reference pins](../reference/README.md#historical-references) before running legacy probes.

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

The convolution driver includes separate in-memory, copy and file-backed cases. Build as above with the matching native lowlevel library beside StackProcessing.dll. ITK also needs the ITKConvolution module. The F# project copies lowlevel into the benchmark output directory. The raw format and rolling buffer requirements are in the [stream specification](../spec/operations/raw-stream.md).

```sh
python -B benchmarks/run.py "$out" --convolution --backends rust > "$out/conv-rust.csv"
python -B benchmarks/run.py "$out" --convolution --backends stack scipy itk matlab > "$out/conv-clients.csv"
python -B benchmarks/summarize.py "$out/conv-rust.csv" "$out/conv-clients.csv"
```

The runner supplies synthetic, separate input and output paths. The low-level benchmark executables truncate their output on every file trial. Invoke them through the runner. They assume a validated shape and fresh temporary paths.

## Asymmetric kernel sweep

See the [binding measurements](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/BINDINGS.md) for running the same Rust kernel from F# and NumPy.

The [kernel sweep](sweep.py) uses the same builds, worker settings and ten calls per process. The default runs Rust alone with a 64 × 96 × 128 ZYX input and cubic kernels of side 3, 5, 7 and 11. Supply `--kernels 3 7` to select a subset. Run each command separately to avoid contention.

```sh
python -B benchmarks/sweep.py "$out" --staged > "$out/sweep-rust.csv"
python -B benchmarks/sweep.py "$out" --backends stack scipy itk matlab > "$out/sweep-clients.csv"
python -B benchmarks/sweep.py "$out" --shape 64 96 127 --backends stack rust > "$out/sweep-odd.csv"
python -B benchmarks/sweep.py "$out" --io --staged --backends rust stack > "$out/sweep-io.csv"
python -B benchmarks/summarize.py "$out/sweep-rust.csv" "$out/sweep-clients.csv"
```

The harness writes the same Float32 samples and weights for each backend. It verifies the complete last output against a Float64 FFT reference outside the timer. The reference uses several padded whole-volume arrays, so keep the validation host's available memory in mind when changing the shape. The measured Rust driver uses a rolling input of k planes plus one output for `--io`. The `--staged` option adds a second Rust case that copies the window on every plane.

## Interpreting a new run

Compare matching case, shape, machine, build flags and runtime versions. The summarizer checks output digests across related rows within each CSV and prints a Markdown table. For the asymmetric sweep, it checks input and kernel hashes across clients and exact output hashes across buffering choices within a client. Keep each file to one runtime configuration. Preserve previous baselines when refreshing the originals. The [roadmap](../notes/ROADMAP.md#performance-and-memory-tests) describes the proposed regression policy.
