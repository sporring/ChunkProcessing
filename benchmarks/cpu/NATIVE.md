# Native image comparison

Compare four independently built release versions of the binding
library on identical borrowed storage. Run the pre-promotion control,
the current default (AVX2 packed count), the default plus AVX2 maximum,
and that pair plus grouped five-tap X convolution. No target-cpu=native.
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
and matched ratios across launches. Compare maximum to the new default
and grouping to ordinary convolution with maximum enabled. Keep maximum
experimental until it wins in both layouts without a repeatable regression
in other calls. Treat grouped convolution as a separate experiment.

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
and verifies the numerical result of each batch. The [isolated study](../results/cpu/x86-ae04e2a.md)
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
correctness. Native x86-64 timings remain outstanding.
