# Isolated x86-64 image trials

Run `--isolate-images --sweep` on a clean revision with AC power and
Rust 1.101.0. The four release configurations keep the ordinary target, FFT and CPU
dispatch. In this mode, `shipping` names the baseline from the
[original isolation study](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/results/cpu/x86-ae04e2a.md). The `count`
profile adds only packed counting. Use the [ordinary probe](README.md)
to measure the current defaults and the [native probe](NATIVE.md)
for the fixed binding configurations.

| Profile | Additional core feature | Numerical operation |
|---|---|---|
| shipping | none | Pre-promotion baseline, POPCNT where available |
| maximum | x86-maximum-trial | Full-width 3D UInt16 maximum under AVX2 |
| count | x86-packed-count | AVX2 packed count from 16 words, POPCNT fallback |
| axis | x86-axis-trial | Five-tap Float32 X grouping under AVX and FMA |

Preserve the existing numerical contracts, including partial words,
physical edges, fused order and tails. No additional application
scratch or allocations. Keep the ordinary computational API unchanged.

## Commands

From the repository root, use the same revision on each machine.
Select the line for the host. The extra profiles build locally with
Cargo and the paired executable links with the same `rustc`.

| Host | Command |
|---|---|
| Linux EPYC | `bash benchmarks/cpu/linux.sh --sweep --isolate-images --store epyc7643` |
| Intel Mac | `bash benchmarks/cpu/macos.sh --sweep --isolate-images --store i5-5287u` |
| Windows Ryzen | `./benchmarks/cpu/windows.ps1 --sweep --isolate-images --store 4800hs` |

On Linux the driver uses the first permitted logical CPU by default.
Append `--cpu 8` to select CPU 8 if it is idle and permitted. The
driver restricts affinity after compilation and release tests. The
children inherit it. macOS and Windows retain OS scheduling. Record
any competing load. Run natively with AVX, AVX2, FMA and POPCNT. No
separate disassembly command is needed. A missing disassembler leaves
the loop widths unknown and does not invalidate timings.

The driver prints the result directory and Git commands after verification.
Keep all five files under `benchmarks/results/cpu/<os>-<cpu>-<revision>/<UTC>/`.

| File | Contents |
|---|---|
| `host.json` | Host, compiler, revision, dirty state, profiles, executable and library hashes, launch order, test command and any loop diagnostics |
| `raw.csv` | Independent processes, 23,328 observations in a full sweep |
| `summary.csv` | Per-profile times and paired shipping/candidate ratios for all 162 cases |
| `fixed-raw.csv` | Within-process visits, 3,024 observations in a full sweep |
| `fixed-summary.csv` | 42 comparisons, with separate rows for each image offset and each FFT candidate |

## Independent processes

Run the same input generators and full checks as the standard probe,
with 162 cases in a sweep. Require exact agreement with shipping on
fingerprints and scratch, including FFTs. Inspect the axis loops when
possible. Rotate the four builds so each occupies each launch position
once. Use the existing first visit, warm-up, seven samples, four
processes and median paired shipping/candidate time ratios. Record
affinity on Linux and pin the timed children to one allowed CPU.

## Shared buffers

Link the four Cargo-built libraries into one probe. Use exactly the
same input, destination and numerical workspace addresses for each
paired comparison. Build independent plane descriptors outside timing.
Alternate the first implementation between visits and between launches.
Use equal calls within each pair after calibration. Record the order,
address offsets, elapsed time, calls, allocations and complete-output
fingerprints. Check fingerprints and scratch against the independently
verified process measurements. Reject missing cases, altered order,
inconsistent layouts or mismatched outputs.

Compare maximum for dense and independent planes, both standalone
packed count and threshold plus count, and the five-tap X pass.
Use the standard small and large shapes at the natural start and one
element later. As a control, reuse the same data and scratch for
dense Z transforms in each build at 512 points with 2047, 2048 and
4099 signals in the sweep. Plan construction, input reset and output
verification remain outside timing. Report the two experiments
separately. Shared allocations remove one source of variation while
linking all four libraries together can change code layout.

Use `--quick` for one process per profile, the small images, a 256-point
FFT and three samples. On hosts without the target instructions only
allow a labelled quick control to exercise the protocol. Such a run
cannot support an x86 speed claim.

## Interpretation

The raw layout field lists input, destination and work addresses modulo
4096 bytes, in that order. Independent planes report one input offset
per plane. Ignore the final field for zero scratch. Offset 1 advances
each image input and image destination by one element within its own
allocation. An offset comparison can involve different allocations.
Only the two implementations within a pair share the physical buffers.

Compute each process median from elapsed ns per call, then take the
median and range of the four paired shipping/candidate ratios. Ratios
above one favour the candidate. Keep the original and fixed-address
summaries separate. Check the maximum and count rows against their own
candidate, then check every candidate's five-tap and FFT controls. A
loss confined to separate executables warrants examining linked code
and data placement before changing the algorithm. Scratch and allocation
checks cover kernel calls. Validation copies, reference images and
resident process memory are outside that measurement.
