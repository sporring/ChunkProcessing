# Rust core and native boundary audit

See the [subsequent typed API audit](TYPE_AUDIT.md) for the call mapping and performance checks.

21 December 2026 · Baseline `1b2cb73` · Apple M1, macOS arm64, Rust 1.100.1

The review covered the two Rust source trees, the changed numerical paths,
the private C exports and the matching Python and .NET smoke tests. It
preserves existing public calling conventions. No new dependencies or
runtime dispatch were introduced.

The two `src` trees shrank from 16,280 to 14,979 Rust source lines.
Most of the difference comes from moving tests. This measures source
organization, with no inference about binary size.

## Changes and evidence

| Area | Finding and action |
| --- | --- |
| Test separation | Moved all 33 unit tests out of `src` into the [core](../crates/chunkprocessing/tests/unit/) and [ABI](../crates/chunkprocessing-ffi/tests/unit/) test directories. Four conditional module declarations keep private access. The [allocation counter](../tests/support/allocations.rs) is shared by test binaries only. The original tests were already excluded from production builds. |
| Plane and slab extrema | The UInt16 slab adapter allocated a temporary descriptor array above three owners. [One implementation](../crates/chunkprocessing-ffi/src/extrema.rs) now checks the entire borrowed table and rolls three view slots across it. Each output sample is emitted once. Plane calls still require exactly the clipped neighborhood. The [slab contract](../spec/bindings.md) allows extra coverage. |
| Pointwise compatibility | The Float32 to UInt8 and UInt16 helpers now use the generic saturating cast. The inclusive byte threshold delegates to the common threshold loop and retains its original error type. |
| Histogram replay | Dense, prepared and sparse paths share occurrence advancement, including zero counts and wraparound. Prepared replay still checks only visited bins after checking the header. [64-bit sparse interpolation](../crates/chunkprocessing/src/reductions/integer64.rs) retains exact integer mass and rounding. |
| Visibility | Six methods on the internal fixed-width integer type were declared public despite their containing type being crate-private. They now have explicit crate visibility. The safe core still forbids unsafe code and has no default runtime dependencies. |

The [allocation regression](../crates/chunkprocessing-ffi/tests/unit/extrema.rs)
uses all 55 nonempty output ranges of a ten-plane input split across six
uneven slabs. The original adapter made 55 Rust heap allocations. The new
adapter made zero. It also rejects missing halos, late overlap and bad
ordering before writing. The caller still owns one descriptor per slab
and retains the inputs for the synchronous call. The count excludes caller
storage and measures allocations on the test thread. Peak RSS was outside this check.

## Remaining memory considerations

1. **Unequal point sets can dominate registration memory.**
   [Matcher::new](../crates/chunkprocessing/src/registration/mod.rs) reserves
   `n × m` distance/index records plus two vectors for sets of unequal
   sizes. On the checked 64-bit target the [compact records](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/PERF45.md)
   now need 16 bytes each, down from 24. Check that budget before using
   this route at scale. Equal-size matching uses linear
   auxiliary storage.
2. **Pixel workspace does not cover every metadata allocation.**
   [General footprint median and compound morphology](../crates/chunkprocessing/src/morphology/neighborhood.rs)
   use row offsets or cache keys during application. The
   [non-flat path](../crates/chunkprocessing/src/morphology/structured.rs)
   also builds cache keys for compound operations. The
   [contract](../spec/operations/array-filters.md#neighborhoods) allows
   metadata proportional to the active footprint. The [allocation follow-up](PERFORMANCE_AUDIT.md#sparse-morphology-allocation-follow-up)
   keeps up to 128 entries local, with one checked heap request for larger
   tables. The pixel workspace query is unchanged.
3. **Some algorithms require the full domain.**
   [Connected components](../crates/chunkprocessing/src/morphology/labeling.rs) needs
   labels and a parent table. The workspace query still checks UInt32
   capacity, including with wider label storage. Use the existing banded
   signed-distance interface for bounded slabs when its semantics apply.

## Deliberately retained interfaces

- [Dense `fft::FftPlan`](../crates/chunkprocessing/src/fft/spectra.rs) supports
  independent depth batches with Float64 internal arithmetic. The
  [optional FFT plan](../spec/operations/fft-plans.md) serves the bindings
  and supports separate XY and Z passes. Substituting one for the other
  would change the transform contract.
- Fully checked histogram replay validates externally supplied state.
  Prepared replay is appropriate for repeated spans with an immutable
  prefix. Its documented partial-error behavior still applies.
- The private slab maximum remains available to native callers. Python
  continues to use the whole-volume entry point.

## Verification

| Check | Result |
| --- | --- |
| `cargo test --workspace --locked`, debug and release | 192 passed in each configuration. All 191 baseline cases retained, plus the allocation regression. |
| `cargo test --locked -p chunkprocessing --no-default-features` | 160 passed |
| Matching bindings | 91 Python tests, Python doctests and 17 .NET scripts passed |
| Native surface | All 496 exported names matched the baseline library and the preprocessed C header. Header syntax and generated scalar bindings checked. Name matching alone cannot verify signatures. |
| Additional numerical check | 400 seeded UInt16 volumes with independent allocations, uneven cuts, clipped output and guards matched NumPy radius-one neighborhood maxima exactly. |
| Static checks | Formatting, strict workspace Clippy, rustdoc with missing documentation denied, and core `unreachable_pub` check passed |

Windows and Linux, installed packages, downstream pipelines and elapsed-time
regression benchmarks remain unverified in this pass. The allocation result
applies specifically to the measured adapter.
