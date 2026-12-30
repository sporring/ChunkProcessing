# Intensity, masks and generators

**Status** — Draft contracts from API 230–246, 597–760 and 854–858, StackChunk, Chunk and ChunkFunctions. Use the [entry point index](../stackprocessing.md) and [common rules](../README.md#family-specifications). See [threshold](threshold.md) and [CPU interfaces](cpu-extension.md) for the Rust subsets.

## Arithmetic

For a scalar image A and scalar s, distinguish A op s from s op A. The F# façade converts a double parameter to the image type before calling the typed stage. Keep the image shape and sample type. For two inputs require the same grid, shape, dtype and matching global regions. Compute A op B, min(A,B) or max(A,B) pointwise. Do not broadcast, apply a footprint or exchange operand order.

Propose finite f32 with nonzero divisors first. Read one or two borrowed spans, write one disjoint result, constant scratch. Check A = [2,4] and s = 8. Subtraction gives [−6,−4] or [6,4], division [¼,½] or [4,2]. Pairwise maximum with [3,1] gives [3,4]. Mismatched final chunks fail before writing. Characterize integer overflow, division by zero, signed minima and NaN ordering separately. Python promotions, broadcasting and ufunc casting stay with NumPy unless explicitly matched.

## Masks and comparisons

Keep all six typed pair comparisons, including equality, distinct. Emit u8 0/1 on the StackProcessing path. The range operation casts samples and both bounds to f32 and accepts both endpoints. A reversed finite range yields all zeros. Test [1,2,3,4] with [2,3] → [0,1,1,0] and a pair near 2²⁴ where conversion collapses distinct integers. Located Zarr threshold retains index and layout and sets the output pixel type to u8. Internal same-type threshold writes numeric 0/1 in the input type. For the public scalar-to-byte integer route check ceiling and clamping of fractional and out-of-range levels before broadening the existing subset.

StackChunk 1936–1951 uses byte-wise AND, OR and XOR. NOT maps zero to foreground and every other byte to zero. A masking operation selects the outside value where the mask is zero. Keep the direct fast path on canonical bytes, with no rescan per pixel per stage. Test the four truth-table pairs, noncanonical behavior on the original route, and a final short span. These are pointwise operations with one output. Preserve Python Boolean results and strict comparison in the adapter. A grayscale input requires a separate foreground rule.

## Unary math and conversion

| Operation | Source behavior and proposed checks |
|---|---|
| abs, log, sqrt, square | Preserve unsigned identity and the signed minimum error of Math.Abs. Natural log and square root accept f32/f64. Square is f32. Check ±0, 4, −1, infinity, NaN and a SIMD tail. Keep unsupported integer log/sqrt errors. |
| shiftScale and clamp | StackChunk 2068 and 2425 evaluate (x + shift) × scale or min(upper,max(lower,x)) in f32. Other types pass through f32 and back. Check 2 with shift 3 and scale 4 → 20. Check values on and outside both bounds. |
| invertIntensity | StackChunk 2100 and 2476 subtract x from the supplied maximum in f32, using casts for other types. Test maximum 10 and [0,4,12] → [10,6,−2] in f32. |
| intensityStretch | For increasing input bounds map the interval linearly onto the specified output endpoints and clamp exterior values. Reject equal input endpoints. Check [0,1,2] mapped from [0,2] to [8,2] → [8,5,2]. Preserve separate vector dispatch. Pin reversed input bounds and NaNs before enabling them. |
| cast and vectorCast | Match K 2235–2550 for each source/destination pair, including vectorized and tail paths. Start with exact u8/u16 → f32. Probe −1, halfway ties, out-of-range values and nonfinite values for every narrowing path. Do not inherit convolution rounding by assumption. |

Use one read and one write with scalar temporaries when fusion reproduces intermediate precision. An identity may forward an owner only if the caller permits it. Otherwise fill the caller destination. qim3d scale_to_float16 can require a maximum reduction before conversion. Its scaling, allocation and overflow behavior are a separate contract.

For Rust, use `View::clamp_into([lo, hi], dst)` for the [lower-then-upper Float32 clamp](pointwise-bindings.md#extended-float32-clamp), including reversed and nonfinite bounds. Clamping is separate from the `Unary` operations. See [stretching](typed-spans.md#fused-intensity-stretch) for numeric and binary inputs and `types::SaturatingFrom` for scalar casts.

## Generators

Emit zero, or the selected global X, Y or Z coordinate converted to the requested scalar type. Use the original index across subregions. For a Z window starting at 7 expect [7,8] for two slices. For a polygon in XY use even–odd crossings at (x+½,y+½), with the strict comparisons in StackChunk 114. Fewer than three vertices give background. A unit square at the origin covers only pixel (0,0). Reject zero width or height. Keep vertex storage proportional to vertex count and avoid full coordinate grids.

Repeat reproduces the seed per plane. The F# stage can materialize copies. Preserve independence if callers mutate a result. A streaming alternative retains the seed until the last use and fills a rented output per request. Keep arbitrary mapi and vectorMapElements callbacks in the host. Characterize index reset on a chunk split before lowering a known callback. qim3d synthetic scenes, noise fields and object placement have their own seed, label and coordinate contracts.

## Noise

Normal noise adds a draw parameterized by mean and standard deviation. Salt and pepper replaces selected samples with the supplied levels. Poisson adds a draw with the supplied lambda. Preserve typed output and reference conversion. Test probability 0 and 1, equal replacement levels, zero variance with nonzero mean, zero lambda, negative parameters and saturation. Check copy ownership on no-op routes. K 2586–2657 uses shared random state. The [Rust and .NET noise calls](equalization-noise.md#caller-owned-random-generator) advance a caller-owned generator across spans. The host chooses replacement levels and can request seeded replay.

## Rust source organization

Group pointwise arithmetic, conversion, transforms, thresholding, mask
logic under `src/types/`. Pointwise methods on views use operators
from `types`. Histogram construction, threshold estimation and ordered
equalization live in `reductions`. Its private files `equalization.rs`
and `integer64.rs` share validation and rank advancement. Import
`HistogramView` and `SparseKey` from `reductions`. Shared sample ordering, rank storage and rounding
policies stay in `src/types/scalar.rs` for all algorithms. Keep scratch, alias
checks and per-sample arithmetic unchanged.
