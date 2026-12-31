# Guarded x86 FMA comparison

Run from the root of ChunkProcessing on an Intel Mac with AVX and FMA.
Use the normal generic x86_64 Rust target and no target-feature overrides.
The driver checks the host. The assembly report uses macOS tools.
Use fresh result paths and keep compilation and tests separate from timings.

On Apple Silicon the same paired driver compares the pre-change core,
the current core and the current core without default features. Run the
same build and collection commands below, then use `verify.py OUT
--no-assembly`. The x86 assembly audit does not apply to this comparison.
Both ARM profiles use their normal target and no x86 dispatch.
On Linux x86-64, use the same commands without `caffeinate` and check
the recorded orders with `verify.py OUT --no-assembly`. The current
assembly audit uses macOS tools. Record the CPU, governor and other
system activity separately.

```sh
git status --short --branch
git rev-parse HEAD
rustc -vV
cargo -V
sysctl machdep.cpu.brand_string machdep.cpu.features machdep.cpu.leaf7_features hw.model hw.memsize
pmset -g batt
pmset -g therm
p=benchmarks/cpu/intel_guarded
python3 -B "$p/build.py"
python3 -B "$p/run.py" target/intel-guarded/new-run
python3 -B "$p/run.py" target/intel-guarded/new-run --summary-only
python3 -B "$p/verify.py" target/intel-guarded/new-run
python3 -B "$p/check.py" target/intel-guarded/new-run
cargo test --workspace --locked
cargo test --locked -p chunkprocessing --no-default-features --test guarded_runs --test axis --test convolution --test generic_convolution --test gaussian
```

[build.py](build.py) extracts the shipping core and benchmark manifest at
`092ab2d95eb505e00aa14c81ae2ef340aa85f2cc` under `target/intel-guarded`.
The other two cores use the working tree. Shipping and guarded use Cargo
release defaults in the locked benchmark workspace with distinct metadata
for linkage. Portable uses the same workspace with default features off.
That disables other CPU dispatch too, including the existing Float32 fixed
and short X specializations. The primary comparison is shipping vs guarded.
All three generic callers use `rustc -O` with the same target as the cores.
The driver links all three. No library uses global FMA flags. The build
prints the full commands. Use a fresh target tree when changing toolchains.

## Measurement stages

The first run used the [shared changes](https://github.com/sporring/ChunkProcessing/blob/084a587/benchmarks/results/cpu/intel-guarded-092ab2d/shared/shared.patch)
on the baseline. Its command was `python3 -B "$p/run.py" "$out/shared" --shared`.
That switch selects the smaller case set only. To reproduce that stage,
use the baseline core plus the saved patch before building. The patch
is relative to the repository root. The final driver also includes a
Float32 control wrapper added after that run. Compare ratios within a run.
The second run (saved as `interior`) added edge-column guards, typed
fixed convolution and the first 3D Sobel guard. It used the full case
set. The final change forces inlining of the clipped Sobel helper on
generic x86_64 dispatch builds. To reproduce the intermediate source
remove just the comment and cfg_attr immediately above `fn sobel_at`.
For both earlier runs we used `build.py shipping` followed by
`build.py guarded portable link`. The last run rebuilt the affected
crate and relinked with `build.py guarded link`. The additional attribute
is disabled in the portable build. Both full runs used
`python3 -B "$p/run.py" "$out/final"` in a fresh destination.
The host stage field distinguishes the two case sets.
Build metadata records the actual library and executable hashes. The
core diff hash covers tracked files under crates/chunkprocessing/src.

## Interpretation

One worker, six process launches, all six orders cycled across launches
and visits. The same source, destination and scratch addresses are used
across profiles within each case. Each profile gets a first call, a warm-up
and seven batches. The slowest warm-up sets a common batch size targeting
1 ms, clamped to 1–100 calls. Raw time is for the batch. Launch time is
the median of seven per-call times. Summary times and paired ratios are
medians over launches. Min and max refer to shipping divided by guarded.

[measure.rs](measure.rs) reuses the [filter](../intel_filters/oracle.rs)
and [candidate](../intel_candidates/oracle.rs) scalar references. The
three shapes are 128², 512² and 9 × 64 × 129. Every visit poisons the
destination and workspace, then checks every output bit after the timed
batch. All builds must agree on scratch, allocation count, allocated bytes
and fingerprint. Workspace excludes input, output, stack, prepared plans,
the oracle and driver allocations. Heap counts cover timed Rust calls only.
No client integration, RSS, worker scaling or I/O was measured.

Axis cases use independent plane references, asymmetric three- or nine-tap
weights and zero exterior. The X control is the existing three-tap path.
Gaussian cases use σ = 1 with default radius four, zero or reflected
exterior, an explicit whole window, or compact radius one. Derivatives
use the indicated axes and orders. Partial is the first Y difference.
Tensor cases use no initial smoothing and either no integration or compact
radius-one integration. Sobel is the normalized zero-exterior magnitude.
Typed controls and trials use asymmetric 3² or 3³ kernels. The Float32
control uses a singleton Z view for images.

[assembly.py](assembly.py) identifies core symbols by the crate tag from
each wrapper and uses `otool -Iv` to resolve the direct calls in
`objdump -d`. Counts include alternate branches and tails. A library
call alone cannot establish the instructions used inside the system
library. Static instruction counts are independent of execution frequency.


[check.py](check.py) compiles the independent test file against the
three measured release libraries after checking their hashes. Run it
before rebuilding. [verify.py](verify.py) checks all orders, matched
batch lengths and the linked FMA sites in a full results directory.
Symbol matching targets Rust 1.101.0 on macOS and may need updating on
other compilers or platforms. Review the disassembly if a symbol changes.
