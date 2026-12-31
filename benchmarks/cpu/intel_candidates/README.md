# Intel Mac candidate sweep

Run in ChunkProcessing on x86_64 macOS with AVX2 and FMA. Use the same
Rust toolchain and source state as [the handover](../INTEL_CANDIDATES_HANDOVER.md).
Keep the machine on AC power and run correctness tests separately.

```sh
git status --short
git rev-parse HEAD
git diff HEAD -- crates | shasum -a 256
rustc -vV
sysctl machdep.cpu.brand_string machdep.cpu.features machdep.cpu.leaf7_features hw.model hw.memsize
pmset -g batt
pmset -g therm
python3 -B benchmarks/cpu/intel_candidates/study.py build
out=target/intel-candidates/new-run
python3 -B benchmarks/cpu/intel_candidates/study.py "$out"
python3 -B benchmarks/cpu/intel_candidates/assembly.py > "$out/assembly.csv"
python3 -B benchmarks/cpu/intel_candidates/study.py "$out" --summary-only
```

Choose a fresh output directory for each run. The [build script](../intel_filters/build.py)
uses the locked benchmark workspace and reuses Cargo targets under
`target/intel-filters`. Use a fresh target tree if more than one core
rlib is present per profile. The study puts its six wrappers, their
assembly and one generic driver under `target/intel-candidates`. Use
`study.py link` only with up-to-date libraries. Flags and hashes are in
host.json. Shipping uses defaults, portable disables default features,
and native uses the host CPU. FMA enables AVX and FMA. Compare AVX2
with explicit -fma against AVX2 with +fma to control vector width.
Runtime dispatch is still available in default-feature builds.

## Protocol

One worker, six process launches. Each case rotates six variants in
balanced order across visits and launches. Every variant sees the same
buffers. After one first call and one warm-up, seven timed batches use
a common call count targeting 1 ms based on the slowest warm-up, bounded
to 1–100 calls. Each process contributes the median per-call time.
Summary ratios are medians of paired process ratios. Raw times include
the public operation and destination view setup inside the closure.
Input construction, prepared plans, buffer allocation, poisoning, output
checks and reporting are outside timing. Every visit checks the entire
final output bitwise and requires zero timed Rust heap allocations.
Workspace is the caller-provided Float32 scratch in bytes, excluding
stack, plan, input, destination and verification buffers. No RSS sampling.

## Cases and independent checks

* Dense images are 128² and 512², with a 9 × 64 × 129 volume. The
  Float32 spatial cases use seeded small integer samples and zero exterior.
  Check Y differences, Sobel magnitude by direct weighted neighborhoods,
  all Cartesian Hessian and gradient-product components, and products
  integrated with a radius-one Gaussian at σ = 1 without presmoothing.
  The latter uses the previous scalar pass reference. Affine translation
  by (¼, ½) or (¼, ½, ¾) uses direct bilinear or trilinear weights
  and zero outside the valid sampling domain.
* Harris (k = 0.005), Förstner, blob and tube (σ = 1) and eigenvalue
  calls always process **3 × 3 symmetric matrices**. Image shape gives
  the batch count only. Six input slices hold Q diag(a,b,c) Qᵀ with
  orthogonal columns of length three. The analytic eigenvalues 9a, 9b,
  9c give the trace, determinant and responses directly.
* Fixed convolution uses asymmetric 3² and 3³ kernels with fractional
  weights. Check each pixel with reversed taps in raster order and fused
  accumulation. UInt16 uses Float32, Int32 uses Float32 weights with
  Float64 accumulation and Float64 uses double throughout. Integer stores
  round ties to even and saturate. Inputs come from a deterministic
  32-bit generator. See [measure.rs](measure.rs) and [oracle.rs](oracle.rs).

The assembly script resolves direct library calls via Mach-O stubs and
identifies core variants from the Harris call in each wrapper. Counts
are static sites in linked symbols including alternate branches. They
exclude indirect calls and do not estimate dynamic instruction frequency.
