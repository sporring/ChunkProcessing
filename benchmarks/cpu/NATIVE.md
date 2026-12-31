# Native image comparison

Compare four independently built release versions of the binding
library on identical borrowed storage. Preserve the four profiles of the
original study with explicit Cargo features and the ordinary compiler target.
Here `control` uses POPCNT where available, `shipping` adds AVX2 packed count,
`maximum` also enables AVX2 maximum and `grouped` additionally groups the
five-tap X pass at every width. For the [current platform defaults](../../notes/CPU.md#default-image-kernels-by-build-target)
use the regular CPU probe.
Verify the actual Cargo features, binary hashes, ABI and API revision.
Use full comparisons against independent scalar oracles after each
visit, including first and warm-up calls. Require exact Float32 bits,
UInt16 maxima, UInt64 counts and intact output guards. Reject missing
rows, failed calls, mismatched results or inconsistent order.

Measure the direct native exports for the dense and independent-plane
UInt16 maximum, packed count, and three- and five-tap Float32 X passes.
Use the isolated trial input sequence and both natural and displaced
starts. Keep the 256 × 512 Intel control. Rotate the four configurations
in balanced order across four launches and visits. After first and warm-up
visits use seven samples. Report per-launch median nanoseconds per call
and matched ratios across launches. Compare maximum to the packed-count baseline
and grouping to ordinary convolution with maximum enabled. Enable maximum by default on targets where it wins in both layouts
without a repeatable regression in other calls. Treat grouped convolution as a separate experiment.

## Commands

Use the same clean revision on all three machines. Run from the repository
root with AC power and no other work running. Use Rust 1.101.0, a native
linker, Cargo and Python 3.10+ as for the [general probe](README.md).
No .NET SDK, Python packages or consumer checkout required.

| Host | Command |
|---|---|
| EPYC | `bash benchmarks/cpu/linux.sh --native-bindings --store epyc7643-native` |
| Ryzen | `./benchmarks/cpu/windows.ps1 --native-bindings --store 4800hs-native` |
| Intel Mac | `bash benchmarks/cpu/macos.sh --native-bindings --store i5-5287u-native` |

Linux pins timed processes to the first allowed CPU. Override with
`--cpu N`. The other systems use OS scheduling. Native x86-64 AVX,
AVX2, POPCNT and FMA are required for performance evidence.
`--quick` allows a one-process protocol check on other machines.
An unavailable disassembler only affects the optional axis loop
diagnostic. It uses `nm` and per-symbol `objdump` with a timeout.

## Interpretation

The Rust driver calls these exports using the private C ABI, with descriptor
construction outside the timer. Times include validation, dispatch, the
kernel and status check. They exclude language wrappers, library load,
oracle construction and output verification. For each shape, the four
profiles use identical input and destination addresses. Offsets 0 and 1
select different starts within allocations. The raw addresses field gives
pixel buffer addresses modulo 4096, destination last.

| Case | Export | Data per call |
|---|---|---|
| packed_count | cp_v1_packed_count | One UInt64 result from validated packed rows |
| maximum_dense | cp_v1_maximum_volume_u16 | All five planes of a contiguous volume |
| maximum_plane | cp_v1_maximum_u16 | One centre output from three separate plane allocations |
| axis3_fma_f32, axis_fma_f32 | cp_v1_convolve_axis_f32 | One centre plane, three or five taps |

Use the same LCG and central plane as the [isolated controls](ISOLATION.md).
Image sizes are 32 × 257 and 256 × {128, 512, 1024}. Packed sizes are
32 × 257, 512 × 1024 and 2048 × 4096. The maximum oracle enumerates
in-bounds neighbours directly, equivalent to radius-one reflection.
The X oracle uses zero exterior and increasing tap order with Float32 FMA.
The count oracle counts UInt16 values ≥ 32768 before packing. Reset
the destination and check every output and both guards outside each
timed batch. Batches target roughly 2 ms based on the slower warm-up,
with the same number of calls for all builds.

A complete run produces 5,472 visits for 38 cases under
`benchmarks/results/cpu/<os>-<cpu>-native-<revision>/<UTC>/`.
Keep `host.json`, `raw.csv` and `summary.csv` together. The 114 summary
rows compare adjacent configurations. For each case take the median
of seven elapsed times per call in each launch, then the median and
range of four paired baseline/candidate ratios. Above one favours
the candidate. Compare within each case since the two maximum routes
write different numbers of planes. The driver checks all return codes
and verifies the numerical result of each batch. The [isolated study](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/results/cpu/x86-ae04e2a.md)
covers core allocation counts. This native timing probe does not track
allocations inside shared libraries or process RSS.

## Local verification before hardware runs

With Rust 1.101.0 and LLVM 23.1.8 on Apple M1, the quick command
passed 200 visits. Exercising the driver and summary code directly
over all shapes passed 5,472 visits. The 219 instruction words in
`BinaryView::count` matched between control and shipping on AArch64.
The x86-64 macOS builds passed 360 visits under Rosetta with POPCNT
available and AVX2 and FMA unavailable. Linux and Windows x86-64
passed compile checks for all four profiles.

The x86-64 macOS shipping build contained both the AVX2 byte shuffle
and sum instructions and POPCNT fallback. Across three axis symbols per
library the five-tap loop processed 16 pixels per iteration in control,
shipping and maximum, and 32 in grouped. The three-tap loop processed
32 throughout. These checks establish code generation and fallback
correctness. See the [native x86-64 results](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/results/cpu/x86-3fc118f.md)
for measured times on all three hosts.

## Axis placement experiment

The [completed Ryzen and Intel Mac comparison](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/results/cpu/x86-bf45051.md)
records the timings, instruction comparisons and decisions for the
general build. The following instructions reproduce that study.

The [native results](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/results/cpu/x86-3fc118f.md) showed small losses
in three-tap Ryzen and five-tap Intel Mac controls when enabling maximum.
Test the same four native libraries on the same hosts. Time only
`cp_v1_convolve_axis_f32` with three and five taps on 256 × 512 and
256 × 1024 planes at both offsets. Keep the same driver, scalar oracles,
guard checks, batching, first and warm-up visits and seven samples.

Cross four library load orders with four independent timing rotations
in 16 fresh processes. Each build occupies each load position four times.
Use the same buffers for all four profiles within a case. Validate the
original library hashes before reuse and after timing. Label any fresh
build separately. Compare the output fingerprints to the original study.
Record code bytes and placement for both inner loops where identifiable.
Compare shipping with maximum for each load order separately before
aggregating. A library can move by whole pages while its internal
alignment stays fixed. Load order alone cannot test that alignment.

Run on the original Ryzen and Intel Mac checkouts after updating the
source. Keep `target/cpu-probe/native-bindings` in place. There is no
need to rerun `--native-bindings` first.

| Host | Command from the repository root |
|---|---|
| Ryzen | `./benchmarks/cpu/windows.ps1 --axis-placement --store 4800hs-placement` |
| Intel Mac | `bash benchmarks/cpu/macos.sh --axis-placement --store i5-5287u-placement` |

The runner looks for all four cached libraries and checks their SHA-256
digests against the committed `3fc118f` host record for the target triple.
If any is missing or changed, it builds the complete set in
`target/cpu-probe/axis-placement` and marks the result as a fresh build.
The source revision in the top-level record identifies the driver.
For reused libraries, `placement.reference` identifies the original build.
Allow about a minute for the cached run and several extra minutes for
a rebuild. Keep the usual power and scheduling controls.

A full run records 4,608 visits in `raw.csv`. Join the launch number
to `runs` in `host.json` for the actual load order and positions.
`by-order.csv` contains 96 rows, with four launches for each load order.
`summary.csv` contains 24 rows pooled across all 16 launches. Inspect
`shipping` → `maximum` first. Compare the four ratios for the same
shape, offset and tap count. Check that the mapped positions actually
varied before attributing a difference to load order. `--quick` runs
four smoke launches with one small shape and omits the per-order table.

The runner records addresses modulo 2 MiB. On macOS, `nm` identifies
the Float32 axis export and the fused CheckedPlane function. The driver
uses the mapped export to relocate the loop addresses from `objdump`.
On Windows, the DLL base supplies the relocation. A short signature
checks adjacent three- and five-tap loops in the PE code section using
the back edge, index step, vector stores and FMA count. This avoids
requiring an external disassembler. Multiple matches are **candidates**.
The order of matches cannot identify the called specialization.
`placement.loops` retains instruction bytes and offsets, or a diagnostic
when inspection is inconclusive. The numerical and order checks remain
mandatory.

In local x86-64 macOS cross-builds with Rust 1.101.0, the shipping and
maximum CheckedPlane inner loops had identical instruction bytes for
three taps (135 bytes) and five taps (97 bytes). Their starting offsets
modulo 64 changed from 32 to 0 for both. The Windows cross-compiled
Rust archives also gave identical candidate bytes (143 and 101 bytes).
Archive offsets cannot establish final DLL placement. These observations
motivate the experiment. Only measurements on the original hosts can
show whether the timing differences persist.
