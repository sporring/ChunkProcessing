# Release experiment drivers

For current measurements use the [manuscript runner](../study/README.md).
The [protocol](PROTOCOL.md) defines the original controls.
The [original campaign](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/layout/release/README.md)
includes the data manifest, driver hashes, summaries and full reproduction
instructions. Use the [historical snapshot](../../README.md#retaining-evidence)
to run analyses against that dataset.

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

## Reproducing the runs

Use an otherwise idle Mac, the tool versions in the [manifest](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/layout/release/MANIFEST.txt) and a clean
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

## Extended B · Separate pilots

The [pilot procedure](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/layout/release/README.md#extended-b--separate-pilots)
defines the additional sizes and separate process groups.

## D · Additional controls

See the [input and control definitions](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/layout/release/README.md#d--additional-controls)
for EMD-5880, shear, traversal and platform replication.
