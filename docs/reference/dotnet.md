# .NET API reference

Import the `ChunkProcessing` namespace and use `Native` for synchronous
numerical operations. The [API guide](../API.md) introduces the design and
provides examples. This reference describes v0.2.0 in development, including
the separate TIFF, Zarr and HDF5 packages.

For pooled buffers, pass a span over the active elements. Keep inputs unchanged
and keep output and scratch spans disjoint until the call returns. `Shape3`
uses depth, height, width order, with X contiguous. Plane descriptors refer to
managed byte arrays, so their offsets and lengths are measured in bytes. Typed
span lengths are measured in elements. The [binding contract](../../spec/bindings.md)
describes supported types, required coverage and error handling.

Overloads that share a contract are documented together. Check each declaration
for its return type and optional arguments. Generic constraints describe the
managed representation, and each operation specifies its supported numeric types.

If `Native.IsAvailable` is false, inspect `Native.UnavailableReason` before
calling a numerical method. Invalid spans, kernels and overlapping buffers can
raise `ArgumentException`. Discard partial results after an execution failure,
including accumulators after overflow. Dispose readers, writers and FFT plans
when they are no longer needed.

## Contents

- [Native](#native)
- [Arithmetic](#arithmetic)
- [Axis](#axis)
- [BinaryFilter](#binaryfilter)
- [BinaryPass](#binarypass)
- [Boundary](#boundary)
- [CriticalKind](#criticalkind)
- [CriticalPoint](#criticalpoint)
- [CriticalPoint2](#criticalpoint2)
- [DistanceScratch](#distancescratch)
- [ExtremaBatch](#extremabatch)
- [FftPlan](#fftplan)
- [GaussianPass](#gaussianpass)
- [Hdf5Options](#hdf5options)
- [Hdf5Reader](#hdf5reader)
- [Hdf5Writer](#hdf5writer)
- [HessianResponse](#hessianresponse)
- [HistogramView](#histogramview)
- [Interpolation](#interpolation)
- [IntersectionBatch](#intersectionbatch)
- [Line2](#line2)
- [Line3](#line3)
- [Logic](#logic)
- [MeshBatch](#meshbatch)
- [Moments3](#moments3)
- [NeighborhoodOp](#neighborhoodop)
- [Plane](#plane)
- [PlaneBoundary](#planeboundary)
- [Point2](#point2)
- [Point3](#point3)
- [Projection](#projection)
- [RandomGenerator](#randomgenerator)
- [Relation](#relation)
- [Shape2](#shape2)
- [Shape3](#shape3)
- [Statistics](#statistics)
- [SurfaceFace](#surfaceface)
- [TensorKeypointPlan](#tensorkeypointplan)
- [TensorResponse](#tensorresponse)
- [TiffFinished](#tifffinished)
- [TiffLayout](#tifflayout)
- [TiffOptions](#tiffoptions)
- [TiffPageInfo](#tiffpageinfo)
- [TiffReader](#tiffreader)
- [TiffResolution](#tiffresolution)
- [TiffWriter](#tiffwriter)
- [Triangle](#triangle)
- [Unary](#unary)
- [ZSpan](#zspan)
- [ZarrAccess](#zarraccess)
- [ZarrArray](#zarrarray)

## Native

Synchronous numerical kernels. Keep active inputs alive and writable spans disjoint until the call returns.

- `MaxAxisTaps` — Upper bound on tap count. Actual storage must be addressable.
- `MaxMedianRadius` — Largest representable radius. Validate the required scratch before allocation.
- `ApiRevision` — Numerical contract implemented by this managed binding.
- `UnavailableReason` — Cached initialization failure, or null for a compatible numerical library.
- `IsAvailable` — True for ABI 3, a sufficient API revision and all required numerical exports.

- [AccumulateBinnedInto](#nativeaccumulatebinnedinto) · [AccumulateHistogramInto](#nativeaccumulatehistograminto) · [AccumulateProjection](#nativeaccumulateprojection) · [AddNormalInto](#nativeaddnormalinto) · [AddPoissonInto](#nativeaddpoissoninto)
- [AffineInto](#nativeaffineinto) · [AffineWindowInto](#nativeaffinewindowinto) · [ArithmeticInto](#nativearithmeticinto) · [AxisInputRange](#nativeaxisinputrange) · [BinaryPlan](#nativebinaryplan)
- [BinaryPlanXY](#nativebinaryplanxy) · [BoundingBoxesInto](#nativeboundingboxesinto) · [BoxInto](#nativeboxinto) · [CastInto](#nativecastinto) · [ClampExtendedInto](#nativeclampextendedinto)
- [ClampInto](#nativeclampinto) · [CompactLabels](#nativecompactlabels) · [CompareInto](#nativecompareinto) · [ComparePackedInto](#nativecomparepackedinto) · [ConnectedComponentsInto](#nativeconnectedcomponentsinto)
- [ConnectedComponentsWindowInto](#nativeconnectedcomponentswindowinto) · [ConvolveAxisInto](#nativeconvolveaxisinto) · [ConvolveAxisPlaneInto](#nativeconvolveaxisplaneinto) · [ConvolveAxisWindowInto](#nativeconvolveaxiswindowinto) · [ConvolveInto](#nativeconvolveinto)
- [ConvolvePlaneInto](#nativeconvolveplaneinto) · [ConvolveWindowInto](#nativeconvolvewindowinto) · [CorrelateInto](#nativecorrelateinto) · [CorrelateWindowInto](#nativecorrelatewindowinto) · [CountPacked](#nativecountpacked)
- [Covariance3Into](#nativecovariance3into) · [CropInto](#nativecropinto) · [CropWindowInto](#nativecropwindowinto) · [Cross3Into](#nativecross3into) · [DerivativeInto](#nativederivativeinto)
- [DerivativeWindowInto](#nativederivativewindowinto) · [Determinant](#nativedeterminant) · [DiskInto](#nativediskinto) · [DiskWorkspaceLength](#nativediskworkspacelength) · [DistanceScratchFor](#nativedistancescratchfor)
- [Dot2Into](#nativedot2into) · [DrawInto](#nativedrawinto) · [EditInto](#nativeeditinto) · [EditWindowInto](#nativeeditwindowinto) · [EdtInto](#nativeedtinto)
- [EqualizeBinsInto](#nativeequalizebinsinto) · [EqualizeDenseInto](#nativeequalizedenseinto) · [EqualizeKeysInto](#nativeequalizekeysinto) · [EqualizePreparedDenseInto](#nativeequalizeprepareddenseinto) · [Euler2DInto](#nativeeuler2dinto)
- [ExtremaInto](#nativeextremainto) · [ExtremaPlaneInto](#nativeextremaplaneinto) · [FastExtremaInto](#nativefastextremainto) · [ForstnerResponse2Into](#nativeforstnerresponse2into) · [GaussianPartialInto](#nativegaussianpartialinto)
- [GaussianYxInto](#nativegaussianyxinto) · [GaussianZyxInto](#nativegaussianzyxinto) · [GaussianZyxWindowInto](#nativegaussianzyxwindowinto) · [GradientInto](#nativegradientinto) · [GradientPlaneInto](#nativegradientplaneinto)
- [GradientWindowInto](#nativegradientwindowinto) · [HarrisResponse2Into](#nativeharrisresponse2into) · [HessianAtInto](#nativehessianatinto) · [HessianInto](#nativehessianinto) · [HessianPlaneAtInto](#nativehessianplaneatinto)
- [HessianPlaneInto](#nativehessianplaneinto) · [HessianResponse3Into](#nativehessianresponse3into) · [HessianWindowInto](#nativehessianwindowinto) · [HistogramInto](#nativehistograminto) · [IntersectLineSurfaceInto](#nativeintersectlinesurfaceinto)
- [IntersectLinesInto](#nativeintersectlinesinto) · [IntersectSurfacesInto](#nativeintersectsurfacesinto) · [JoinRgbInto](#nativejoinrgbinto) · [LabelInto](#nativelabelinto) · [LabelParentLength](#nativelabelparentlength)
- [LaplacianInto](#nativelaplacianinto) · [LaplacianPlaneInto](#nativelaplacianplaneinto) · [LaplacianWindowInto](#nativelaplacianwindowinto) · [Length](#nativelength) · [LogicInto](#nativelogicinto)
- [LogicPackedInto](#nativelogicpackedinto) · [MagnitudeInto](#nativemagnitudeinto) · [MapRgbInto](#nativemaprgbinto) · [MarchingTetrahedraPaddedPlaneInto](#nativemarchingtetrahedrapaddedplaneinto) · [MarchingTetrahedraPlaneInto](#nativemarchingtetrahedraplaneinto)
- [MaximumInto](#nativemaximuminto) · [MaximumPlaneInto](#nativemaximumplaneinto) · [MaximumWindowInto](#nativemaximumwindowinto) · [MedianInto](#nativemedianinto) · [MedianPlaneInto](#nativemedianplaneinto)
- [MedianPreferredScratchLength](#nativemedianpreferredscratchlength) · [MedianRequirements](#nativemedianrequirements) · [MedianRequirementsFor](#nativemedianrequirementsfor) · [MedianWindowInto](#nativemedianwindowinto) · [Merge](#nativemerge)
- [MergeCounts](#nativemergecounts) · [MergeLabelFaces](#nativemergelabelfaces) · [MinimumInto](#nativeminimuminto) · [MinimumPlaneInto](#nativeminimumplaneinto) · [MinimumWindowInto](#nativeminimumwindowinto)
- [MomentsThreshold](#nativemomentsthreshold) · [NeighborhoodInto](#nativeneighborhoodinto) · [NeighborhoodWorkspaceLength](#nativeneighborhoodworkspacelength) · [NotInto](#nativenotinto) · [NotPackedInto](#nativenotpackedinto)
- [OtsuThreshold](#nativeotsuthreshold) · [OuterProduct3Into](#nativeouterproduct3into) · [PackMaskInto](#nativepackmaskinto) · [PackedZonohedralInto](#nativepackedzonohedralinto) · [PlanGaussianAxis](#nativeplangaussianaxis)
- [PlanKeypointGaussian](#nativeplankeypointgaussian) · [PlanTensorKeypoints](#nativeplantensorkeypoints) · [PlaneWorkspaceBytes](#nativeplaneworkspacebytes) · [PrepareEqualization](#nativeprepareequalization) · [Project2Into](#nativeproject2into)
- [Project3Into](#nativeproject3into) · [Quantile](#nativequantile) · [RangeInto](#nativerangeinto) · [RectangleInto](#nativerectangleinto) · [RemapLabels](#nativeremaplabels)
- [Resample2DInto](#nativeresample2dinto) · [ResizeInto](#nativeresizeinto) · [ResizePairInto](#nativeresizepairinto) · [ResizeWindowInto](#nativeresizewindowinto) · [SaltAndPepperInto](#nativesaltandpepperinto)
- [SampleInto](#nativesampleinto) · [ScaleExtremaInto](#nativescaleextremainto) · [ShiftScaleInto](#nativeshiftscaleinto) · [SignedDistanceInto](#nativesigneddistanceinto) · [SignedDistanceSlabInto](#nativesigneddistanceslabinto)
- [SignedDistanceWindowInto](#nativesigneddistancewindowinto) · [SobelMagnitudeInto](#nativesobelmagnitudeinto) · [SobelMagnitudePlaneInto](#nativesobelmagnitudeplaneinto) · [SobelMagnitudeWindowInto](#nativesobelmagnitudewindowinto) · [SortByZInPlace](#nativesortbyzinplace)
- [SplitRgbInto](#nativesplitrgbinto) · [SquaredMagnitudeInto](#nativesquaredmagnitudeinto) · [StatisticsOf](#nativestatisticsof) · [StretchInto](#nativestretchinto) · [StrictMaximaPlaneInto](#nativestrictmaximaplaneinto)
- [StrictScaleExtremaPlaneInto](#nativestrictscaleextremaplaneinto) · [StructureTensorInto](#nativestructuretensorinto) · [StructureTensorWindowInto](#nativestructuretensorwindowinto) · [StructureTensorWorkspaceLength](#nativestructuretensorworkspacelength) · [SurfaceArea](#nativesurfacearea)
- [SurfaceCapsPlaneInto](#nativesurfacecapsplaneinto) · [SymmetricEigensystem3Into](#nativesymmetriceigensystem3into) · [SymmetricEigenvalues3Into](#nativesymmetriceigenvalues3into) · [SymmetricEigenvector3Into](#nativesymmetriceigenvector3into) · [TensorResponse3Into](#nativetensorresponse3into)
- [ThresholdInto](#nativethresholdinto) · [ThresholdPackedInto](#nativethresholdpackedinto) · [ThresholdWindowInto](#nativethresholdwindowinto) · [Trace](#nativetrace) · [TransformInPlace](#nativetransforminplace)
- [TryLabelPlaneInto](#nativetrylabelplaneinto) · [UnaryInto](#nativeunaryinto) · [UnpackMaskInto](#nativeunpackmaskinto) · [UpdateCovariance3](#nativeupdatecovariance3) · [Volume](#nativevolume)
- [WindowWorkspaceBytes](#nativewindowworkspacebytes) · [ZOrder](#nativezorder)

### `Native.AccumulateBinnedInto`

Add samples to caller counts using sorted left bin edges. Initialize counts before the first call.

```csharp
public static void AccumulateBinnedInto(
    ReadOnlySpan<byte> src,
    ReadOnlySpan<double> leftEdges,
    Span<ulong> counts)
```

<details><summary>Show 7 other overloads</summary>

```csharp
public static void AccumulateBinnedInto(
    ReadOnlySpan<sbyte> src,
    ReadOnlySpan<double> leftEdges,
    Span<ulong> counts)
public static void AccumulateBinnedInto(
    ReadOnlySpan<ushort> src,
    ReadOnlySpan<double> leftEdges,
    Span<ulong> counts)
public static void AccumulateBinnedInto(
    ReadOnlySpan<short> src,
    ReadOnlySpan<double> leftEdges,
    Span<ulong> counts)
public static void AccumulateBinnedInto(
    ReadOnlySpan<uint> src,
    ReadOnlySpan<double> leftEdges,
    Span<ulong> counts)
public static void AccumulateBinnedInto(
    ReadOnlySpan<int> src,
    ReadOnlySpan<double> leftEdges,
    Span<ulong> counts)
public static void AccumulateBinnedInto(
    ReadOnlySpan<float> src,
    ReadOnlySpan<double> leftEdges,
    Span<ulong> counts)
public static void AccumulateBinnedInto(
    ReadOnlySpan<double> src,
    ReadOnlySpan<double> leftEdges,
    Span<ulong> counts)
```

</details>

- `src` — Active input samples in logical order, excluding pool capacity.
- `leftEdges` — Increasing left edges in input intensity units, one per bin.
- `counts` — Running bin totals. Clear before the first span.

### `Native.AccumulateHistogramInto`

Add sample counts to existing dense bins. Discard partial counts on overflow.

```csharp
public static void AccumulateHistogramInto(ReadOnlySpan<byte> src, Span<ulong> bins)
```

<details><summary>Show 3 other overloads</summary>

```csharp
public static void AccumulateHistogramInto(ReadOnlySpan<sbyte> src, Span<ulong> bins)
public static void AccumulateHistogramInto(ReadOnlySpan<ushort> src, Span<ulong> bins)
public static void AccumulateHistogramInto(ReadOnlySpan<short> src, Span<ulong> bins)
```

</details>

- `src` — Active input samples in logical order, excluding pool capacity.
- `bins` — One counter per representable input value, in increasing order.

### `Native.AccumulateProjection`

Add one plane to a running sum projection. Transform samples in Float64, then round each term to Float32 and add it to the Float32 sum.

```csharp
public static void AccumulateProjection(ReadOnlySpan<byte> plane, Projection op, Span<float> sum)
```

<details><summary>Show 7 other overloads</summary>

```csharp
public static void AccumulateProjection(ReadOnlySpan<sbyte> plane, Projection op, Span<float> sum)
public static void AccumulateProjection(ReadOnlySpan<ushort> plane, Projection op, Span<float> sum)
public static void AccumulateProjection(ReadOnlySpan<short> plane, Projection op, Span<float> sum)
public static void AccumulateProjection(ReadOnlySpan<uint> plane, Projection op, Span<float> sum)
public static void AccumulateProjection(ReadOnlySpan<int> plane, Projection op, Span<float> sum)
public static void AccumulateProjection(ReadOnlySpan<float> plane, Projection op, Span<float> sum)
public static void AccumulateProjection(ReadOnlySpan<double> plane, Projection op, Span<float> sum)
```

</details>

- `plane` — Active samples of one projection plane.
- `op` — Transformation applied to each sample before accumulation.
- `sum` — Running sum, one entry per pixel. Clear before the first plane.

### `Native.AddNormalInto`

Add Gaussian noise. Supply the global firstSample index to preserve the stream across partitions.

```csharp
public static void AddNormalInto(
    ReadOnlySpan<byte> src,
    double mean,
    double stddev,
    ulong seed,
    ulong firstSample,
    Span<byte> dst)
```

<details><summary>Show 7 other overloads</summary>

```csharp
public static void AddNormalInto(
    ReadOnlySpan<sbyte> src,
    double mean,
    double stddev,
    ulong seed,
    ulong firstSample,
    Span<sbyte> dst)
public static void AddNormalInto(
    ReadOnlySpan<ushort> src,
    double mean,
    double stddev,
    ulong seed,
    ulong firstSample,
    Span<ushort> dst)
public static void AddNormalInto(
    ReadOnlySpan<short> src,
    double mean,
    double stddev,
    ulong seed,
    ulong firstSample,
    Span<short> dst)
public static void AddNormalInto(
    ReadOnlySpan<uint> src,
    double mean,
    double stddev,
    ulong seed,
    ulong firstSample,
    Span<uint> dst)
public static void AddNormalInto(
    ReadOnlySpan<int> src,
    double mean,
    double stddev,
    ulong seed,
    ulong firstSample,
    Span<int> dst)
public static void AddNormalInto(
    ReadOnlySpan<float> src,
    double mean,
    double stddev,
    ulong seed,
    ulong firstSample,
    Span<float> dst)
public static void AddNormalInto(
    ReadOnlySpan<double> src,
    double mean,
    double stddev,
    ulong seed,
    ulong firstSample,
    Span<double> dst)
```

</details>

- `src` — Active input samples in logical order, excluding pool capacity.
- `mean` — Mean of the added noise in intensity units.
- `stddev` — Standard deviation. Nonpositive values copy the input without adding the mean.
- `seed` — Seed shared by all pieces of the same indexed random sequence.
- `firstSample` — Zero-based global index of the first sample in this span.
- `dst` — Writable result, disjoint from the inputs and workspace.

Add Gaussian noise with a caller-owned generator. Active calls advance it by the span length.

```csharp
public static void AddNormalInto(
    ReadOnlySpan<byte> src,
    double mean,
    double stddev,
    RandomGenerator rng,
    Span<byte> dst)
```

<details><summary>Show 7 other overloads</summary>

```csharp
public static void AddNormalInto(
    ReadOnlySpan<sbyte> src,
    double mean,
    double stddev,
    RandomGenerator rng,
    Span<sbyte> dst)
public static void AddNormalInto(
    ReadOnlySpan<ushort> src,
    double mean,
    double stddev,
    RandomGenerator rng,
    Span<ushort> dst)
public static void AddNormalInto(
    ReadOnlySpan<short> src,
    double mean,
    double stddev,
    RandomGenerator rng,
    Span<short> dst)
public static void AddNormalInto(
    ReadOnlySpan<uint> src,
    double mean,
    double stddev,
    RandomGenerator rng,
    Span<uint> dst)
public static void AddNormalInto(
    ReadOnlySpan<int> src,
    double mean,
    double stddev,
    RandomGenerator rng,
    Span<int> dst)
public static void AddNormalInto(
    ReadOnlySpan<float> src,
    double mean,
    double stddev,
    RandomGenerator rng,
    Span<float> dst)
public static void AddNormalInto(
    ReadOnlySpan<double> src,
    double mean,
    double stddev,
    RandomGenerator rng,
    Span<double> dst)
```

</details>

- `src` — Active input samples in logical order, excluding pool capacity.
- `mean` — Mean of the added noise in intensity units.
- `stddev` — Standard deviation. Nonpositive values copy the input without adding the mean.
- `rng` — Caller-owned sequence. Reuse in logical sample order for reproducible partitioning.
- `dst` — Writable result, disjoint from the inputs and workspace.

### `Native.AddPoissonInto`

Add Poisson noise. The indexed overload uses the global sample position.

```csharp
public static void AddPoissonInto(
    ReadOnlySpan<byte> src,
    double lambda,
    ulong seed,
    ulong firstSample,
    Span<byte> dst)
```

<details><summary>Show 7 other overloads</summary>

```csharp
public static void AddPoissonInto(
    ReadOnlySpan<sbyte> src,
    double lambda,
    ulong seed,
    ulong firstSample,
    Span<sbyte> dst)
public static void AddPoissonInto(
    ReadOnlySpan<ushort> src,
    double lambda,
    ulong seed,
    ulong firstSample,
    Span<ushort> dst)
public static void AddPoissonInto(
    ReadOnlySpan<short> src,
    double lambda,
    ulong seed,
    ulong firstSample,
    Span<short> dst)
public static void AddPoissonInto(
    ReadOnlySpan<uint> src,
    double lambda,
    ulong seed,
    ulong firstSample,
    Span<uint> dst)
public static void AddPoissonInto(
    ReadOnlySpan<int> src,
    double lambda,
    ulong seed,
    ulong firstSample,
    Span<int> dst)
public static void AddPoissonInto(
    ReadOnlySpan<float> src,
    double lambda,
    ulong seed,
    ulong firstSample,
    Span<float> dst)
public static void AddPoissonInto(
    ReadOnlySpan<double> src,
    double lambda,
    ulong seed,
    ulong firstSample,
    Span<double> dst)
```

</details>

- `src` — Active input samples in logical order, excluding pool capacity.
- `lambda` — Poisson rate, at most 2^40. A nonpositive rate copies the input.
- `seed` — Seed shared by all pieces of the same indexed random sequence.
- `firstSample` — Zero-based global index of the first sample in this span.
- `dst` — Writable result, disjoint from the inputs and workspace.

Add Poisson noise with a caller-owned generator. Active calls advance it by the span length.

```csharp
public static void AddPoissonInto(
    ReadOnlySpan<byte> src,
    double lambda,
    RandomGenerator rng,
    Span<byte> dst)
```

<details><summary>Show 7 other overloads</summary>

```csharp
public static void AddPoissonInto(
    ReadOnlySpan<sbyte> src,
    double lambda,
    RandomGenerator rng,
    Span<sbyte> dst)
public static void AddPoissonInto(
    ReadOnlySpan<ushort> src,
    double lambda,
    RandomGenerator rng,
    Span<ushort> dst)
public static void AddPoissonInto(
    ReadOnlySpan<short> src,
    double lambda,
    RandomGenerator rng,
    Span<short> dst)
public static void AddPoissonInto(
    ReadOnlySpan<uint> src,
    double lambda,
    RandomGenerator rng,
    Span<uint> dst)
public static void AddPoissonInto(
    ReadOnlySpan<int> src,
    double lambda,
    RandomGenerator rng,
    Span<int> dst)
public static void AddPoissonInto(
    ReadOnlySpan<float> src,
    double lambda,
    RandomGenerator rng,
    Span<float> dst)
public static void AddPoissonInto(
    ReadOnlySpan<double> src,
    double lambda,
    RandomGenerator rng,
    Span<double> dst)
```

</details>

- `src` — Active input samples in logical order, excluding pool capacity.
- `lambda` — Poisson rate, at most 2^40. A nonpositive rate copies the input.
- `rng` — Caller-owned sequence. Reuse in logical sample order for reproducible partitioning.
- `dst` — Writable result, disjoint from the inputs and workspace.

### `Native.AffineInto`

Sample a plane by bilinear interpolation under an inverse XY affine map.

```csharp
public static void AffineInto(
    Shape2 shape,
    ReadOnlySpan<float> src,
    Shape2 output,
    ReadOnlySpan<double> rows,
    float background,
    Span<float> dst)
```

- `shape` — Image dimensions in YX order.
- `src` — Active input samples in row-major order, without pool padding.
- `output` — Destination dimensions in YX order.
- `rows` — Two rows of three coefficients mapping output XY to source XY, translation last.
- `background` — Value returned outside the image.
- `dst` — Disjoint writable result for the active samples.

Resample the volume using an inverse affine transform in XYZ coordinates and a constant background.

```csharp
public static void AffineInto(
    Shape3 shape,
    ReadOnlySpan<float> src,
    Shape3 output,
    ReadOnlySpan<double> rows,
    float background,
    Span<float> dst)
```

- `shape` — Logical depth, height and width in pixels, including planes outside this call.
- `src` — Active input samples in logical order, excluding pool capacity.
- `output` — Global output dimensions. A window writes only its requested Z interval.
- `rows` — Three inverse affine rows of four coefficients mapping output XYZ to input XYZ.
- `background` — Constant sample value outside the input domain.
- `dst` — Writable result, disjoint from the inputs and workspace.

### `Native.AffineWindowInto`

Resample the volume using an inverse affine transform in XYZ coordinates and a constant background. Supply full-XY slabs and descriptor workspace as needed.

```csharp
public static void AffineWindowInto(
    Shape3 shape,
    ReadOnlySpan<Plane> slabs,
    ulong z,
    Shape3 output,
    ReadOnlySpan<double> rows,
    float background,
    Span<float> dst,
    Span<byte> workspace = default)
```

- `shape` — Logical depth, height and width in pixels, including planes outside this call.
- `slabs` — Consecutive full-XY slabs with global starting Z, including required neighbors.
- `z` — Zero-based global Z of the first output plane.
- `output` — Global output dimensions. A window writes only its requested Z interval.
- `rows` — Three inverse affine rows of four coefficients mapping output XYZ to input XYZ.
- `background` — Constant sample value outside the input domain.
- `dst` — Writable result, disjoint from the inputs and workspace.
- `workspace` — Eight-byte-aligned bytes from WindowWorkspaceBytes(slabs.Length). Omit only if the result is zero.

### `Native.ArithmeticInto`

Evaluate the chosen operation in operand order at every sample.

```csharp
public static void ArithmeticInto(
    Arithmetic op,
    ReadOnlySpan<float> a,
    ReadOnlySpan<float> b,
    Span<float> dst)
public static void ArithmeticInto(Arithmetic op, ReadOnlySpan<float> a, float b, Span<float> dst)
public static void ArithmeticInto(Arithmetic op, float a, ReadOnlySpan<float> b, Span<float> dst)
```

- `op` — Operation to apply in operand order.
- `a` — Left operand.
- `b` — Right operand.
- `dst` — Writable result, disjoint from the inputs and workspace.

### `Native.AxisInputRange`

Get the first global Z and plane count needed for an odd kernel on the chosen axis.

```csharp
public static (ulong First, int Count) AxisInputRange(ulong depth, ulong z, Axis axis, int tapCount)
```

- `depth` — Number of XY planes in the complete stack.
- `z` — Zero-based global Z of the first output plane.
- `axis` — Spatial axis along which to sample.
- `tapCount` — Positive odd number of kernel coefficients.

### `Native.BinaryPlan`

Plan directional binary passes in execution order. Erosion reflects the dilation offsets and reverses their order. Use each pass’s InputRange.

```csharp
public static BinaryPass[] BinaryPlan(BinaryFilter filter, uint radius)
```

- `filter` — Binary operation to perform in the specified pass order.
- `radius` — Support in samples on either side of the center.

### `Native.BinaryPlanXY`

Prepare binary morphology passes that act independently on each XY plane. Each byte or packed pass reads only the selected plane and uses zero exterior in X and Y.

```csharp
public static BinaryPass[] BinaryPlanXY(BinaryFilter filter, uint radius)
```

- `filter` — Binary operation to perform in the specified pass order.
- `radius` — Support in samples on either side of the center.

### `Native.BoundingBoxesInto`

Find a half-open YX bounding rectangle for each positive label, indexed by label minus one.

```csharp
public static void BoundingBoxesInto(
    Shape2 shape,
    ReadOnlySpan<uint> labels,
    Span<nint> starts,
    Span<nint> stops,
    Span<byte> present)
```

- `shape` — Image dimensions in YX order.
- `labels` — Input labels in row order, with zero for background.
- `starts` — Inclusive YX pairs for present labels.
- `stops` — Exclusive YX pairs for present labels.
- `present` — One byte per label, one when present and zero otherwise.

### `Native.BoxInto`

Average a rectangular neighborhood using one uniform pass per axis.

```csharp
public static void BoxInto<T>(
    Shape2 shape,
    ReadOnlySpan<T> src,
    uint radiusY,
    uint radiusX,
    Span<T> scratch,
    Span<T> dst,
    Boundary boundary = Boundary.Zero,
    double cval = 0) where T : unmanaged
```

- `shape` — Image dimensions in YX order.
- `src` — Active input samples in row-major order, without pool padding.
- `radiusY` — Half-width along Y in pixels.
- `radiusX` — Half-width along X in pixels.
- `scratch` — One plane for YX. For ZYX use one plus min(depth, 2 × radiusZ + 1) planes.
- `dst` — Disjoint writable result for the active samples.
- `boundary` — Extension at physical image edges.
- `cval` — Exterior value for constant extension.

Average a cuboid neighborhood with three uniform passes.

```csharp
public static void BoxInto<T>(
    Shape3 shape,
    ReadOnlySpan<T> src,
    uint radiusZ,
    uint radiusY,
    uint radiusX,
    Span<T> scratch,
    Span<T> dst,
    Boundary boundary = Boundary.Zero,
    double cval = 0) where T : unmanaged
```

- `shape` — Volume dimensions in ZYX order.
- `src` — Active input samples in row-major order, without pool padding.
- `radiusZ` — Half-width along Z in pixels.
- `radiusY` — Half-width along Y in pixels.
- `radiusX` — Half-width along X in pixels.
- `scratch` — One plane for YX. For ZYX use one plus min(depth, 2 × radiusZ + 1) planes.
- `dst` — Disjoint writable result for the active samples.
- `boundary` — Extension at physical image edges.
- `cval` — Exterior value for constant extension.

### `Native.CastInto`

Convert a span with saturated integer destinations and nearest-even rounding of fractional samples.

```csharp
public static void CastInto(ReadOnlySpan<byte> src, Span<sbyte> dst)
```

| Source | Available destinations |
|---|---|
| `byte` | `sbyte`, `ushort`, `short`, `uint`, `int`, `float`, `double` |
| `sbyte` | `byte`, `ushort`, `short`, `uint`, `int`, `float`, `double` |
| `ushort` | `byte`, `sbyte`, `short`, `uint`, `int`, `float`, `double` |
| `short` | `byte`, `sbyte`, `ushort`, `uint`, `int`, `float`, `double` |
| `uint` | `byte`, `sbyte`, `ushort`, `short`, `int`, `float`, `double` |
| `int` | `byte`, `sbyte`, `ushort`, `short`, `uint`, `float`, `double` |
| `float` | `byte`, `sbyte`, `ushort`, `short`, `uint`, `int`, `double` |
| `double` | `byte`, `sbyte`, `ushort`, `short`, `uint`, `int`, `float` |

- `src` — Active input samples in logical order, excluding pool capacity.
- `dst` — Writable result, disjoint from the inputs and workspace.

### `Native.ClampExtendedInto`

Clamp intensities by applying lo first and hi last. Accept all bounds and propagate NaN in any operand.

```csharp
public static void ClampExtendedInto(ReadOnlySpan<float> src, float lo, float hi, Span<float> dst)
```

- `src` — Active input samples in logical order, excluding pool capacity.
- `lo` — Lower intensity bound.
- `hi` — Upper intensity bound.
- `dst` — Writable result, disjoint from the inputs and workspace.

### `Native.ClampInto`

Limit values to the ordered interval from lo through hi.

```csharp
public static void ClampInto(ReadOnlySpan<float> src, float lo, float hi, Span<float> dst)
```

- `src` — Active input samples in logical order, excluding pool capacity.
- `lo` — Lower intensity bound.
- `hi` — Upper intensity bound.
- `dst` — Writable result, disjoint from the inputs and workspace.

### `Native.CompactLabels`

Assign consecutive identifiers to connected components by compacting the active parent table in place, including zero. Return the object count and leave a compact first-occurrence lookup table.

```csharp
public static int CompactLabels(Span<uint> parents)
public static int CompactLabels(Span<ulong> parents)
```

- `parents` — Mutable union-find table, including entry zero for background.

### `Native.CompareInto`

Compare corresponding samples and write byte 1 for true and 0 for false.

```csharp
public static void CompareInto(Relation op, ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<byte> dst)
public static void CompareInto(Relation op, ReadOnlySpan<byte> a, ReadOnlySpan<byte> b, Span<byte> dst)
public static void CompareInto(
    Relation op,
    ReadOnlySpan<ushort> a,
    ReadOnlySpan<ushort> b,
    Span<byte> dst)
```

- `op` — Comparison applied to each pair in operand order.
- `a` — Left operand.
- `b` — Right operand.
- `dst` — Writable result, disjoint from the inputs and workspace.

Compare corresponding integer samples and write canonical 0/1 bytes.

```csharp
public static void CompareInto(Relation op, ReadOnlySpan<ulong> a, ReadOnlySpan<ulong> b, Span<byte> dst)
public static void CompareInto(Relation op, ReadOnlySpan<long> a, ReadOnlySpan<long> b, Span<byte> dst)
```

- `op` — Comparison applied to each pair in operand order.
- `a` — First operand, one sample per comparison.
- `b` — Second operand with the same length as a.
- `dst` — One byte per pair, zero or one.

### `Native.ComparePackedInto`

Compare two UInt16 images into whole packed rows. Width counts pixels.

```csharp
public static void ComparePackedInto(
    Relation op,
    ReadOnlySpan<ushort> a,
    ReadOnlySpan<ushort> b,
    ulong width,
    Span<ulong> words)
```

- `op` — Comparison applied to each pair in operand order.
- `a` — Left operand.
- `b` — Right operand.
- `width` — Logical pixels per row, excluding padding.
- `words` — Native UInt64 rows with X increasing from the least significant bit. Each row uses ceil(width/64) words.

### `Native.ConnectedComponentsInto`

Label six-connected nonzero voxels and return the component count. Supply LabelParentLength(shape) parent entries and one UInt32 per voxel.

```csharp
public static int ConnectedComponentsInto(
    Shape3 shape,
    ReadOnlySpan<byte> src,
    Span<uint> parents,
    Span<uint> dst)
```

- `shape` — Logical depth, height and width in pixels, including planes outside this call.
- `src` — Active input samples in logical order, excluding pool capacity.
- `parents` — Mutable union-find table, including entry zero for background.
- `dst` — Writable result, disjoint from the inputs and workspace.

**Returns** Number of foreground components. Label zero is reserved for background.

```csharp
var shape = new Shape3(1, 2, 2);
byte[] mask = { 1, 0, 0, 1 };
var parents = new uint[Native.LabelParentLength(shape)];
var labels = new uint[mask.Length];
int count = Native.ConnectedComponentsInto(shape, mask, parents, labels); // 2
```

Label four-connected foreground components in row order.

```csharp
public static int ConnectedComponentsInto(
    Shape2 shape,
    ReadOnlySpan<byte> src,
    Span<uint> parents,
    Span<uint> dst)
```

- `shape` — Image dimensions in YX order.
- `src` — Active input samples in row-major order, without pool padding.
- `parents` — Disjoint union table sized by LabelParentLength.
- `dst` — Disjoint writable result for the active samples.

### `Native.ConnectedComponentsWindowInto`

Label a plane split into complete rows using four neighbors.

```csharp
public static int ConnectedComponentsWindowInto(
    Shape2 shape,
    ReadOnlySpan<Plane> slabs,
    Span<uint> parents,
    Span<uint> dst,
    Span<byte> workspace = default)
```

- `shape` — Image dimensions in YX order.
- `slabs` — Consecutive full-width strips including support rows. Each index is a global first row.
- `parents` — Disjoint union table sized by LabelParentLength.
- `dst` — Disjoint writable result for the active samples.
- `workspace` — Descriptor storage sized by WindowWorkspaceBytes for the number of row strips.

Label six-connected nonzero voxels in a complete list of byte slabs. Return the component count.

```csharp
public static int ConnectedComponentsWindowInto(
    Shape3 shape,
    ReadOnlySpan<Plane> slabs,
    Span<uint> parents,
    Span<uint> dst,
    Span<byte> workspace = default)
```

- `shape` — Logical depth, height and width in pixels, including planes outside this call.
- `slabs` — Consecutive full-XY slabs with global starting Z, including required neighbors.
- `parents` — Mutable union-find table, including entry zero for background.
- `dst` — Writable result, disjoint from the inputs and workspace.
- `workspace` — Eight-byte-aligned bytes from WindowWorkspaceBytes(slabs.Length). Omit only if the result is zero.

### `Native.ConvolveAxisInto`

Convolve along one axis of an XY image.

```csharp
public static void ConvolveAxisInto<T, K>(
    Shape2 shape,
    ReadOnlySpan<T> src,
    Axis axis,
    ReadOnlySpan<K> weights,
    Span<T> dst,
    Boundary boundary = Boundary.Zero,
    double cval = 0) where T : unmanaged where K : unmanaged
```

- `shape` — Image dimensions in YX order.
- `src` — Active input samples in row-major order, without pool padding.
- `axis` — X or Y.
- `weights` — Kernel coefficients in array order.
- `dst` — Disjoint writable result for the active samples.
- `boundary` — Extension at physical image edges.
- `cval` — Exterior value for constant extension.

Filter the image by convolving along one axis using the same precision as ConvolvePlaneInto.

```csharp
public static void ConvolveAxisInto<T, K>(
    Shape3 shape,
    ReadOnlySpan<T> src,
    Axis axis,
    ReadOnlySpan<K> weights,
    Span<T> dst,
    Boundary boundary = Boundary.Zero,
    double cval = 0) where T : unmanaged where K : unmanaged
```

- `shape` — Logical depth, height and width in pixels, including planes outside this call.
- `src` — Active input samples in logical order, excluding pool capacity.
- `axis` — Spatial axis along which to sample.
- `weights` — Odd-length kernel reversed about its middle tap for convolution.
- `dst` — Writable result, disjoint from the inputs and workspace.
- `boundary` — Physical exterior rule, zero by default.
- `cval` — Finite sample for constant extension.

### `Native.ConvolveAxisPlaneInto`

Convolve along one axis with an odd number of Float32 taps. Integer stores round to nearest even and saturate.

```csharp
public static void ConvolveAxisPlaneInto(
    ulong depth,
    ulong height,
    ulong width,
    ulong z,
    ReadOnlySpan<Plane> planes,
    Axis axis,
    ReadOnlySpan<float> taps,
    Span<byte> output)
```

<details><summary>Show 4 other overloads</summary>

```csharp
public static void ConvolveAxisPlaneInto(
    ulong depth,
    ulong height,
    ulong width,
    ulong z,
    ReadOnlySpan<Plane> planes,
    Axis axis,
    ReadOnlySpan<float> taps,
    Span<sbyte> output)
public static void ConvolveAxisPlaneInto(
    ulong depth,
    ulong height,
    ulong width,
    ulong z,
    ReadOnlySpan<Plane> planes,
    Axis axis,
    ReadOnlySpan<float> taps,
    Span<ushort> output)
public static void ConvolveAxisPlaneInto(
    ulong depth,
    ulong height,
    ulong width,
    ulong z,
    ReadOnlySpan<Plane> planes,
    Axis axis,
    ReadOnlySpan<float> taps,
    Span<short> output)
public static void ConvolveAxisPlaneInto(
    ulong depth,
    ulong height,
    ulong width,
    ulong z,
    ReadOnlySpan<Plane> planes,
    Axis axis,
    ReadOnlySpan<float> taps,
    Span<float> output)
```

</details>

- `depth` — Number of XY planes in the complete stack.
- `height` — Number of rows per plane.
- `width` — Logical pixels per row, excluding padding.
- `z` — Zero-based global Z of the first output plane.
- `planes` — Ordered borrowed XY planes covering the clipped input range. Each Z is global.
- `axis` — Spatial axis along which to sample.
- `taps` — Odd-length kernel reversed about its middle tap for convolution.
- `output` — Writable result for the active samples.

Convolve along one axis with an odd number of Float32 taps. Integer stores round to nearest even and saturate.

```csharp
public static void ConvolveAxisPlaneInto(
    ulong depth,
    ulong height,
    ulong width,
    ulong z,
    ReadOnlySpan<Plane> planes,
    Axis axis,
    ReadOnlySpan<float> taps,
    Span<byte> output,
    Span<byte> planeWorkspace)
```

<details><summary>Show 4 other overloads</summary>

```csharp
public static void ConvolveAxisPlaneInto(
    ulong depth,
    ulong height,
    ulong width,
    ulong z,
    ReadOnlySpan<Plane> planes,
    Axis axis,
    ReadOnlySpan<float> taps,
    Span<sbyte> output,
    Span<byte> planeWorkspace)
public static void ConvolveAxisPlaneInto(
    ulong depth,
    ulong height,
    ulong width,
    ulong z,
    ReadOnlySpan<Plane> planes,
    Axis axis,
    ReadOnlySpan<float> taps,
    Span<ushort> output,
    Span<byte> planeWorkspace)
public static void ConvolveAxisPlaneInto(
    ulong depth,
    ulong height,
    ulong width,
    ulong z,
    ReadOnlySpan<Plane> planes,
    Axis axis,
    ReadOnlySpan<float> taps,
    Span<short> output,
    Span<byte> planeWorkspace)
public static void ConvolveAxisPlaneInto(
    ulong depth,
    ulong height,
    ulong width,
    ulong z,
    ReadOnlySpan<Plane> planes,
    Axis axis,
    ReadOnlySpan<float> taps,
    Span<float> output,
    Span<byte> planeWorkspace)
```

</details>

- `depth` — Number of XY planes in the complete stack.
- `height` — Number of rows per plane.
- `width` — Logical pixels per row, excluding padding.
- `z` — Zero-based global Z of the first output plane.
- `planes` — Ordered borrowed XY planes covering the clipped input range. Each Z is global.
- `axis` — Spatial axis along which to sample.
- `taps` — Odd-length kernel reversed about its middle tap for convolution.
- `output` — Writable result for the active samples.
- `planeWorkspace` — Aligned bytes from PlaneWorkspaceBytes for the descriptor count. Omit only when the query returns zero.

Convolve along one axis with an odd number of Float32 taps. Accumulate in Float64. Integer stores round to nearest even and saturate.

```csharp
public static void ConvolveAxisPlaneInto(
    ulong depth,
    ulong height,
    ulong width,
    ulong z,
    ReadOnlySpan<Plane> planes,
    Axis axis,
    ReadOnlySpan<float> taps,
    Span<int> output)
```

- `depth` — Number of XY planes in the complete stack.
- `height` — Number of rows per plane.
- `width` — Logical pixels per row, excluding padding.
- `z` — Zero-based global Z of the first output plane.
- `planes` — Ordered borrowed XY planes covering the clipped input range. Each Z is global.
- `axis` — Spatial axis along which to sample.
- `taps` — Odd-length kernel reversed about its middle tap for convolution.
- `output` — Writable result for the active samples.

Convolve along one axis with an odd number of Float32 taps. Accumulate in Float64. Integer stores round to nearest even and saturate.

```csharp
public static void ConvolveAxisPlaneInto(
    ulong depth,
    ulong height,
    ulong width,
    ulong z,
    ReadOnlySpan<Plane> planes,
    Axis axis,
    ReadOnlySpan<float> taps,
    Span<int> output,
    Span<byte> planeWorkspace)
```

- `depth` — Number of XY planes in the complete stack.
- `height` — Number of rows per plane.
- `width` — Logical pixels per row, excluding padding.
- `z` — Zero-based global Z of the first output plane.
- `planes` — Ordered borrowed XY planes covering the clipped input range. Each Z is global.
- `axis` — Spatial axis along which to sample.
- `taps` — Odd-length kernel reversed about its middle tap for convolution.
- `output` — Writable result for the active samples.
- `planeWorkspace` — Aligned bytes from PlaneWorkspaceBytes for the descriptor count. Omit only when the query returns zero.

Convolve along one axis with an odd number of Float32 taps. Integer stores round to nearest even and saturate.

```csharp
public static void ConvolveAxisPlaneInto(
    Shape2 shape,
    ReadOnlySpan<float> src,
    Axis axis,
    ReadOnlySpan<float> taps,
    PlaneBoundary boundary,
    Span<float> dst,
    float cval = 0)
```

Full XY plane only. For Z use the independent plane table overload.

- `shape` — Plane height and width in pixels.
- `src` — Active input samples in logical order, excluding pool capacity.
- `axis` — Spatial axis along which to sample.
- `taps` — Odd-length kernel reversed about its middle tap for convolution.
- `boundary` — How to extend the image at a physical XY edge.
- `dst` — Writable result, disjoint from the inputs and workspace.
- `cval` — Finite sample for constant extension.

### `Native.ConvolveAxisWindowInto`

Filter the image by convolving along one axis using the same precision as ConvolvePlaneInto. Supply full-XY slabs and descriptor workspace as needed.

```csharp
public static void ConvolveAxisWindowInto<T, K>(
    Shape3 shape,
    ReadOnlySpan<Plane> slabs,
    ulong z,
    Axis axis,
    ReadOnlySpan<K> weights,
    Span<T> dst,
    Span<byte> workspace = default,
    Boundary boundary = Boundary.Zero,
    double cval = 0) where T : unmanaged where K : unmanaged
```

- `shape` — Logical depth, height and width in pixels, including planes outside this call.
- `slabs` — Consecutive full-XY slabs with global starting Z, including required neighbors.
- `z` — Zero-based global Z of the first output plane.
- `axis` — Spatial axis along which to sample.
- `weights` — Odd-length kernel reversed about its middle tap for convolution.
- `dst` — Writable result, disjoint from the inputs and workspace.
- `workspace` — Eight-byte-aligned bytes from WindowWorkspaceBytes(slabs.Length). Omit only if the result is zero.
- `boundary` — Physical exterior rule, zero by default.
- `cval` — Finite sample for constant extension.

### `Native.ConvolveInto`

Convolve a plane with a centered kernel, reversing both axes.

```csharp
public static void ConvolveInto<T, K>(
    Shape2 shape,
    ReadOnlySpan<T> src,
    Shape2 kernel,
    ReadOnlySpan<K> weights,
    Span<T> dst,
    Boundary boundary = Boundary.Zero,
    double cval = 0) where T : unmanaged where K : unmanaged
```

- `shape` — Image dimensions in YX order.
- `src` — Active input samples in row-major order, without pool padding.
- `kernel` — Odd kernel height and width.
- `weights` — Kernel coefficients in array order.
- `dst` — Disjoint writable result for the active samples.
- `boundary` — Extension at physical image edges.
- `cval` — Exterior value for constant extension.

Convolve a volume with a centered 3D kernel using the same precision as ConvolvePlaneInto.

```csharp
public static void ConvolveInto<T, K>(
    Shape3 shape,
    ReadOnlySpan<T> src,
    Shape3 kernel,
    ReadOnlySpan<K> weights,
    Span<T> dst,
    Boundary boundary = Boundary.Zero,
    double cval = 0) where T : unmanaged where K : unmanaged
```

- `shape` — Logical depth, height and width in pixels, including planes outside this call.
- `src` — Active input samples in logical order, excluding pool capacity.
- `kernel` — Odd depth, height and width of the coefficient array.
- `weights` — ZYX kernel coefficients. A tap at offset d multiplies the sample at p − d.
- `dst` — Writable result, disjoint from the inputs and workspace.
- `boundary` — Physical exterior rule, zero by default.
- `cval` — Finite sample for constant extension.

### `Native.ConvolvePlaneInto`

Convolve one XY plane with an odd ZYX kernel, zero exterior and Float32 fused accumulation.

```csharp
public static void ConvolvePlaneInto(
    ulong depth,
    ulong height,
    ulong width,
    ulong z,
    ReadOnlySpan<Plane> planes,
    ulong kz,
    ulong ky,
    ulong kx,
    ReadOnlySpan<float> weights,
    Span<byte> output)
```

<details><summary>Show 4 other overloads</summary>

```csharp
public static void ConvolvePlaneInto(
    ulong depth,
    ulong height,
    ulong width,
    ulong z,
    ReadOnlySpan<Plane> planes,
    ulong kz,
    ulong ky,
    ulong kx,
    ReadOnlySpan<float> weights,
    Span<sbyte> output)
public static void ConvolvePlaneInto(
    ulong depth,
    ulong height,
    ulong width,
    ulong z,
    ReadOnlySpan<Plane> planes,
    ulong kz,
    ulong ky,
    ulong kx,
    ReadOnlySpan<float> weights,
    Span<ushort> output)
public static void ConvolvePlaneInto(
    ulong depth,
    ulong height,
    ulong width,
    ulong z,
    ReadOnlySpan<Plane> planes,
    ulong kz,
    ulong ky,
    ulong kx,
    ReadOnlySpan<float> weights,
    Span<short> output)
public static void ConvolvePlaneInto(
    ulong depth,
    ulong height,
    ulong width,
    ulong z,
    ReadOnlySpan<Plane> planes,
    ulong kz,
    ulong ky,
    ulong kx,
    ReadOnlySpan<float> weights,
    Span<float> output)
```

</details>

- `depth` — Number of XY planes in the complete stack.
- `height` — Number of rows per plane.
- `width` — Logical pixels per row, excluding padding.
- `z` — Zero-based global Z of the first output plane.
- `planes` — Ordered borrowed XY planes covering the clipped input range. Each Z is global.
- `kz` — Positive odd kernel depth.
- `ky` — Positive odd kernel height.
- `kx` — Positive odd kernel width.
- `weights` — ZYX kernel coefficients. A tap at offset d multiplies the sample at p − d.
- `output` — Writable result for the active samples.

Convolve one XY plane with an odd ZYX kernel, zero exterior and Float32 fused accumulation.

```csharp
public static void ConvolvePlaneInto(
    ulong depth,
    ulong height,
    ulong width,
    ulong z,
    ReadOnlySpan<Plane> planes,
    ulong kz,
    ulong ky,
    ulong kx,
    ReadOnlySpan<float> weights,
    Span<byte> output,
    Span<byte> planeWorkspace)
```

<details><summary>Show 4 other overloads</summary>

```csharp
public static void ConvolvePlaneInto(
    ulong depth,
    ulong height,
    ulong width,
    ulong z,
    ReadOnlySpan<Plane> planes,
    ulong kz,
    ulong ky,
    ulong kx,
    ReadOnlySpan<float> weights,
    Span<sbyte> output,
    Span<byte> planeWorkspace)
public static void ConvolvePlaneInto(
    ulong depth,
    ulong height,
    ulong width,
    ulong z,
    ReadOnlySpan<Plane> planes,
    ulong kz,
    ulong ky,
    ulong kx,
    ReadOnlySpan<float> weights,
    Span<ushort> output,
    Span<byte> planeWorkspace)
public static void ConvolvePlaneInto(
    ulong depth,
    ulong height,
    ulong width,
    ulong z,
    ReadOnlySpan<Plane> planes,
    ulong kz,
    ulong ky,
    ulong kx,
    ReadOnlySpan<float> weights,
    Span<short> output,
    Span<byte> planeWorkspace)
public static void ConvolvePlaneInto(
    ulong depth,
    ulong height,
    ulong width,
    ulong z,
    ReadOnlySpan<Plane> planes,
    ulong kz,
    ulong ky,
    ulong kx,
    ReadOnlySpan<float> weights,
    Span<float> output,
    Span<byte> planeWorkspace)
```

</details>

- `depth` — Number of XY planes in the complete stack.
- `height` — Number of rows per plane.
- `width` — Logical pixels per row, excluding padding.
- `z` — Zero-based global Z of the first output plane.
- `planes` — Ordered borrowed XY planes covering the clipped input range. Each Z is global.
- `kz` — Positive odd kernel depth.
- `ky` — Positive odd kernel height.
- `kx` — Positive odd kernel width.
- `weights` — ZYX kernel coefficients. A tap at offset d multiplies the sample at p − d.
- `output` — Writable result for the active samples.
- `planeWorkspace` — Aligned bytes from PlaneWorkspaceBytes for the descriptor count. Omit only when the query returns zero.

Convolve one XY plane with an odd ZYX kernel, zero exterior and Float32 weights with Float64 fused accumulation.

```csharp
public static void ConvolvePlaneInto(
    ulong depth,
    ulong height,
    ulong width,
    ulong z,
    ReadOnlySpan<Plane> planes,
    ulong kz,
    ulong ky,
    ulong kx,
    ReadOnlySpan<float> weights,
    Span<int> output)
```

- `depth` — Number of XY planes in the complete stack.
- `height` — Number of rows per plane.
- `width` — Logical pixels per row, excluding padding.
- `z` — Zero-based global Z of the first output plane.
- `planes` — Ordered borrowed XY planes covering the clipped input range. Each Z is global.
- `kz` — Positive odd kernel depth.
- `ky` — Positive odd kernel height.
- `kx` — Positive odd kernel width.
- `weights` — ZYX kernel coefficients. A tap at offset d multiplies the sample at p − d.
- `output` — Writable result for the active samples.

Convolve one XY plane with an odd ZYX kernel, zero exterior and Float32 weights with Float64 fused accumulation.

```csharp
public static void ConvolvePlaneInto(
    ulong depth,
    ulong height,
    ulong width,
    ulong z,
    ReadOnlySpan<Plane> planes,
    ulong kz,
    ulong ky,
    ulong kx,
    ReadOnlySpan<float> weights,
    Span<int> output,
    Span<byte> planeWorkspace)
```

- `depth` — Number of XY planes in the complete stack.
- `height` — Number of rows per plane.
- `width` — Logical pixels per row, excluding padding.
- `z` — Zero-based global Z of the first output plane.
- `planes` — Ordered borrowed XY planes covering the clipped input range. Each Z is global.
- `kz` — Positive odd kernel depth.
- `ky` — Positive odd kernel height.
- `kx` — Positive odd kernel width.
- `weights` — ZYX kernel coefficients. A tap at offset d multiplies the sample at p − d.
- `output` — Writable result for the active samples.
- `planeWorkspace` — Aligned bytes from PlaneWorkspaceBytes for the descriptor count. Omit only when the query returns zero.

### `Native.ConvolveWindowInto`

Convolve a volume with a centered 3D kernel using the same precision as ConvolvePlaneInto. Supply full-XY slabs and descriptor workspace as needed.

```csharp
public static void ConvolveWindowInto<T, K>(
    Shape3 shape,
    ReadOnlySpan<Plane> slabs,
    ulong z,
    Shape3 kernel,
    ReadOnlySpan<K> weights,
    Span<T> dst,
    Span<byte> workspace = default,
    Boundary boundary = Boundary.Zero,
    double cval = 0) where T : unmanaged where K : unmanaged
```

- `shape` — Logical depth, height and width in pixels, including planes outside this call.
- `slabs` — Consecutive full-XY slabs with global starting Z, including required neighbors.
- `z` — Zero-based global Z of the first output plane.
- `kernel` — Odd depth, height and width of the coefficient array.
- `weights` — ZYX kernel coefficients. A tap at offset d multiplies the sample at p − d.
- `dst` — Writable result, disjoint from the inputs and workspace.
- `workspace` — Eight-byte-aligned bytes from WindowWorkspaceBytes(slabs.Length). Omit only if the result is zero.
- `boundary` — Physical exterior rule, zero by default.
- `cval` — Finite sample for constant extension.

### `Native.CorrelateInto`

Correlate a plane with a centered kernel in sampling order.

```csharp
public static void CorrelateInto<T, K>(
    Shape2 shape,
    ReadOnlySpan<T> src,
    Shape2 kernel,
    ReadOnlySpan<K> weights,
    Span<T> dst,
    Boundary boundary = Boundary.Zero,
    double cval = 0) where T : unmanaged where K : unmanaged
```

- `shape` — Image dimensions in YX order.
- `src` — Active input samples in row-major order, without pool padding.
- `kernel` — Odd kernel height and width.
- `weights` — Kernel coefficients in array order.
- `dst` — Disjoint writable result for the active samples.
- `boundary` — Extension at physical image edges.
- `cval` — Exterior value for constant extension.

Cross-correlate a volume with an odd ZYX kernel in stored order with selectable exterior. Use disjoint source and destination spans.

```csharp
public static void CorrelateInto(
    Shape3 shape,
    ReadOnlySpan<byte> src,
    Shape3 kernel,
    ReadOnlySpan<float> weights,
    Span<byte> dst,
    Boundary boundary = Boundary.Zero,
    double cval = 0)
```

<details><summary>Show 7 other overloads</summary>

```csharp
public static void CorrelateInto(
    Shape3 shape,
    ReadOnlySpan<sbyte> src,
    Shape3 kernel,
    ReadOnlySpan<float> weights,
    Span<sbyte> dst,
    Boundary boundary = Boundary.Zero,
    double cval = 0)
public static void CorrelateInto(
    Shape3 shape,
    ReadOnlySpan<ushort> src,
    Shape3 kernel,
    ReadOnlySpan<float> weights,
    Span<ushort> dst,
    Boundary boundary = Boundary.Zero,
    double cval = 0)
public static void CorrelateInto(
    Shape3 shape,
    ReadOnlySpan<short> src,
    Shape3 kernel,
    ReadOnlySpan<float> weights,
    Span<short> dst,
    Boundary boundary = Boundary.Zero,
    double cval = 0)
public static void CorrelateInto(
    Shape3 shape,
    ReadOnlySpan<uint> src,
    Shape3 kernel,
    ReadOnlySpan<float> weights,
    Span<uint> dst,
    Boundary boundary = Boundary.Zero,
    double cval = 0)
public static void CorrelateInto(
    Shape3 shape,
    ReadOnlySpan<int> src,
    Shape3 kernel,
    ReadOnlySpan<float> weights,
    Span<int> dst,
    Boundary boundary = Boundary.Zero,
    double cval = 0)
public static void CorrelateInto(
    Shape3 shape,
    ReadOnlySpan<float> src,
    Shape3 kernel,
    ReadOnlySpan<float> weights,
    Span<float> dst,
    Boundary boundary = Boundary.Zero,
    double cval = 0)
public static void CorrelateInto(
    Shape3 shape,
    ReadOnlySpan<double> src,
    Shape3 kernel,
    ReadOnlySpan<double> weights,
    Span<double> dst,
    Boundary boundary = Boundary.Zero,
    double cval = 0)
```

</details>

- `shape` — Logical depth, height and width. X varies fastest.
- `src` — Active input samples in logical order, excluding pool capacity.
- `kernel` — Odd depth, height and width of the coefficient array.
- `weights` — Coefficients in ZYX sampling order, centered on the output sample.
- `dst` — Writable result, disjoint from the inputs and workspace.
- `boundary` — Physical edge rule. Defaults to zero. Periodic wraps to the opposite edge.
- `cval` — Exterior sample for Boundary.Constant. Other rules ignore it.

### `Native.CorrelateWindowInto`

Cross-correlate the requested planes with an odd ZYX kernel in sampling order using the same precision as CorrelateInto. Supply full-XY slabs and descriptor workspace as needed.

```csharp
public static void CorrelateWindowInto<T, K>(
    Shape3 shape,
    ReadOnlySpan<Plane> slabs,
    ulong z,
    Shape3 kernel,
    ReadOnlySpan<K> weights,
    Span<T> dst,
    Span<byte> workspace = default,
    Boundary boundary = Boundary.Zero,
    double cval = 0) where T : unmanaged where K : unmanaged
```

- `shape` — Logical depth, height and width in pixels, including planes outside this call.
- `slabs` — Consecutive full-XY slabs with global starting Z, including required neighbors.
- `z` — Zero-based global Z of the first output plane.
- `kernel` — Odd depth, height and width of the coefficient array.
- `weights` — Coefficients in ZYX sampling order, centered on the output sample.
- `dst` — Writable result, disjoint from the inputs and workspace.
- `workspace` — Eight-byte-aligned bytes from WindowWorkspaceBytes(slabs.Length). Omit only if the result is zero.
- `boundary` — Physical exterior rule, zero by default.
- `cval` — Finite sample for constant extension.

### `Native.CountPacked`

Count foreground pixels in complete packed rows with zero high padding. Width counts pixels.

```csharp
public static ulong CountPacked(ReadOnlySpan<ulong> src, ulong width)
```

- `src` — Packed rows of native UInt64 words with unused high bits cleared.
- `width` — Logical pixels per row, excluding padding.

### `Native.Covariance3Into`

Write population covariances in row-major XYZ order. Supply at least one observation.

```csharp
public static void Covariance3Into(in Moments3 state, Span<double> rows)
```

- `state` — XYZ moment accumulator. Start with a zero-initialized value.
- `rows` — Writable nine-element covariance matrix in row-major order.

### `Native.CropInto`

Copy a rectangular subimage into a contiguous destination.

```csharp
public static void CropInto<T>(
    Shape2 shape,
    ReadOnlySpan<T> src,
    Shape2 output,
    ulong offsetY,
    ulong offsetX,
    Span<T> dst) where T : unmanaged
```

- `shape` — Image dimensions in YX order.
- `src` — Active input samples in row-major order, without pool padding.
- `output` — Destination dimensions in YX order.
- `offsetY` — First source row.
- `offsetX` — First source column.
- `dst` — Disjoint writable result for the active samples.

Copy a box starting at the supplied ZYX offset.

```csharp
public static void CropInto<T>(
    Shape3 shape,
    ReadOnlySpan<T> src,
    Shape3 output,
    ulong offsetZ,
    ulong offsetY,
    ulong offsetX,
    Span<T> dst) where T : unmanaged
```

- `shape` — Logical depth, height and width in pixels, including planes outside this call.
- `src` — Active input samples in logical order, excluding pool capacity.
- `output` — Global output dimensions. A window writes only its requested Z interval.
- `offsetZ` — First input coordinate along Z for the full crop.
- `offsetY` — First input coordinate along Y for the full crop.
- `offsetX` — First input coordinate along X for the full crop.
- `dst` — Writable result, disjoint from the inputs and workspace.

### `Native.CropWindowInto`

Copy a box starting at the supplied ZYX offset. Supply full-XY slabs and descriptor workspace as needed.

```csharp
public static void CropWindowInto<T>(
    Shape3 shape,
    ReadOnlySpan<Plane> slabs,
    ulong z,
    Shape3 output,
    ulong offsetZ,
    ulong offsetY,
    ulong offsetX,
    Span<T> dst,
    Span<byte> workspace = default) where T : unmanaged
```

- `shape` — Logical depth, height and width in pixels, including planes outside this call.
- `slabs` — Consecutive full-XY slabs with global starting Z, including required neighbors.
- `z` — Zero-based global Z of the first output plane.
- `output` — Global output dimensions. A window writes only its requested Z interval.
- `offsetZ` — First input coordinate along Z for the full crop.
- `offsetY` — First input coordinate along Y for the full crop.
- `offsetX` — First input coordinate along X for the full crop.
- `dst` — Writable result, disjoint from the inputs and workspace.
- `workspace` — Eight-byte-aligned bytes from WindowWorkspaceBytes(slabs.Length). Omit only if the result is zero.

### `Native.Cross3Into`

Compute the right-handed cross product of two vector fields from equal-length XYZ spans. Round both products before subtraction. Destinations must be disjoint from all other spans. Empty fields are valid.

```csharp
public static void Cross3Into(
    ReadOnlySpan<float> ax,
    ReadOnlySpan<float> ay,
    ReadOnlySpan<float> az,
    ReadOnlySpan<float> bx,
    ReadOnlySpan<float> by,
    ReadOnlySpan<float> bz,
    Span<float> cx,
    Span<float> cy,
    Span<float> cz)
public static void Cross3Into(
    ReadOnlySpan<double> ax,
    ReadOnlySpan<double> ay,
    ReadOnlySpan<double> az,
    ReadOnlySpan<double> bx,
    ReadOnlySpan<double> by,
    ReadOnlySpan<double> bz,
    Span<double> cx,
    Span<double> cy,
    Span<double> cz)
```

- `ax` — X component of the left field, one value per vector.
- `ay` — Y component of the left field, one value per vector.
- `az` — Z component of the left field, one value per vector.
- `bx` — X component of the right field, one value per vector.
- `by` — Y component of the right field, one value per vector.
- `bz` — Z component of the right field, one value per vector.
- `cx` — X component of the result, one value per vector.
- `cy` — Y component of the result, one value per vector.
- `cz` — Z component of the result, one value per vector.

### `Native.DerivativeInto`

Compute a centered partial derivative along X or Y.

```csharp
public static void DerivativeInto(
    Shape2 shape,
    ReadOnlySpan<float> src,
    Axis axis,
    uint order,
    Span<float> dst)
```

- `shape` — Image dimensions in YX order.
- `src` — Active input samples in row-major order, without pool padding.
- `axis` — X or Y.
- `order` — Derivative order from one through six.
- `dst` — Disjoint writable result for the active samples.

Estimate a first through sixth partial derivative along the selected axis, treating samples outside the volume as zero. A unit ramp has first derivative +1 in the interior.

```csharp
public static void DerivativeInto(
    Shape3 shape,
    ReadOnlySpan<float> src,
    Axis axis,
    uint order,
    Span<float> dst)
```

- `shape` — Logical depth, height and width in pixels, including planes outside this call.
- `src` — Active input samples in logical order, excluding pool capacity.
- `axis` — Spatial axis along which to sample.
- `order` — Finite difference order from 1 through 6.
- `dst` — Writable result, disjoint from the inputs and workspace.

### `Native.DerivativeWindowInto`

Estimate a first through sixth partial derivative along the selected axis, treating samples outside the volume as zero. A unit ramp has first derivative +1 in the interior. Supply full-XY slabs and descriptor workspace as needed.

```csharp
public static void DerivativeWindowInto(
    Shape3 shape,
    ReadOnlySpan<Plane> slabs,
    ulong z,
    Axis axis,
    uint order,
    Span<float> dst,
    Span<byte> workspace = default)
```

- `shape` — Logical depth, height and width in pixels, including planes outside this call.
- `slabs` — Consecutive full-XY slabs with global starting Z, including required neighbors.
- `z` — Zero-based global Z of the first output plane.
- `axis` — Spatial axis along which to sample.
- `order` — Finite difference order from 1 through 6.
- `dst` — Writable result, disjoint from the inputs and workspace.
- `workspace` — Eight-byte-aligned bytes from WindowWorkspaceBytes(slabs.Length). Omit only if the result is zero.

### `Native.Determinant`

Compute the determinant of one real 3×3 matrix.

```csharp
public static double Determinant(ReadOnlySpan<double> matrix)
```

- `matrix` — Nine row-major entries or six symmetric upper triangle entries.

**Returns** The signed volume scale.

### `Native.DiskInto`

Filter a scalar image with a Euclidean disk or a directional approximation and zero exterior.

```csharp
public static void DiskInto<T>(
    Shape2 shape,
    ReadOnlySpan<T> src,
    NeighborhoodOp operation,
    uint radius,
    Span<T> scratch,
    Span<T> dst,
    bool approximate = false) where T : unmanaged
```

- `shape` — Image dimensions in YX order.
- `src` — Active input samples in row-major order, without pool padding.
- `operation` — Minimum, maximum, dilation, opening, closing or a top hat.
- `radius` — Radius in pixels from zero through 32.
- `scratch` — Disjoint samples counted by DiskWorkspaceLength.
- `dst` — Disjoint writable result for the active samples.
- `approximate` — Use directional passes with discrete anchors instead of the exact disk.

### `Native.DiskWorkspaceLength`

Count scratch samples needed to filter one image with a disk.

```csharp
public static int DiskWorkspaceLength<T>(
    Shape2 shape,
    NeighborhoodOp operation,
    uint radius,
    bool approximate = false) where T : unmanaged
```

- `shape` — Image dimensions in YX order.
- `operation` — Minimum, maximum, dilation, opening, closing or a top hat.
- `radius` — Radius in pixels from zero through 32.
- `approximate` — Use directional passes with discrete anchors instead of the exact disk.

### `Native.DistanceScratchFor`

Return the Float64 field length and line bytes required to compute a strip of rows.

```csharp
public static DistanceScratch DistanceScratchFor(Shape2 shape, uint maxOutputRows, uint radius)
```

- `shape` — Image dimensions in YX order.
- `maxOutputRows` — Maximum rows emitted per call.
- `radius` — Support radius in pixels.

Get workspace requirements for a signed distance slab including plane descriptors where needed.

```csharp
public static DistanceScratch DistanceScratchFor(Shape3 shape, uint maxOutputDepth, uint radius)
```

- `shape` — Logical depth, height and width in pixels, including planes outside this call.
- `maxOutputDepth` — Largest number of consecutive result planes per call.
- `radius` — Positive band radius. Distances at or beyond this cutoff become NaN.

### `Native.Dot2Into`

Take the dot product of each XY vector with a fixed reference.

```csharp
public static void Dot2Into(
    ReadOnlySpan<float> x,
    ReadOnlySpan<float> y,
    float vx,
    float vy,
    Span<float> dst)
```

- `x` — X components in pixel order.
- `y` — Y components in pixel order.
- `vx` — X coefficient.
- `vy` — Y coefficient.
- `dst` — Disjoint writable result for the active samples.

### `Native.DrawInto`

Paint all cells touched by points in an image at the origin. Include shared edges and corners.

```csharp
public static void DrawInto<T>(
    ReadOnlySpan<Point2> items,
    Shape2 shape,
    T value,
    Span<T> dst) where T : unmanaged
```

- `items` — Finite XY points in any order. No sorting or allocation.
- `shape` — Destination dimensions in YX order.
- `value` — Replacement sample of the destination type.
- `dst` — Initialized, disjoint active pixels. Untouched samples retain their values.

Paint all cells touched by points in a positioned tile. Include shared edges and corners.

```csharp
public static void DrawInto<T>(
    ReadOnlySpan<Point2> items,
    Shape2 shape,
    Point2 origin,
    T value,
    Span<T> dst) where T : unmanaged
```

- `items` — Finite XY points in any order. No sorting or allocation.
- `shape` — Destination dimensions in YX order.
- `origin` — Global XY index of the first sample, integral and nonnegative.
- `value` — Replacement sample of the destination type.
- `dst` — Initialized, disjoint active pixels. Untouched samples retain their values.

Paint all cells touched by segments in an image at the origin. Include shared edges and corners.

```csharp
public static void DrawInto<T>(
    ReadOnlySpan<Line2> items,
    Shape2 shape,
    T value,
    Span<T> dst) where T : unmanaged
```

- `items` — Finite XY segments in any order. No sorting or allocation.
- `shape` — Destination dimensions in YX order.
- `value` — Replacement sample of the destination type.
- `dst` — Initialized, disjoint active pixels. Untouched samples retain their values.

Paint all cells touched by segments in a positioned tile. Include shared edges and corners.

```csharp
public static void DrawInto<T>(
    ReadOnlySpan<Line2> items,
    Shape2 shape,
    Point2 origin,
    T value,
    Span<T> dst) where T : unmanaged
```

- `items` — Finite XY segments in any order. No sorting or allocation.
- `shape` — Destination dimensions in YX order.
- `origin` — Global XY index of the first sample, integral and nonnegative.
- `value` — Replacement sample of the destination type.
- `dst` — Initialized, disjoint active pixels. Untouched samples retain their values.

Paint all cells touched by points in an image at the origin. Include shared edges and corners.

```csharp
public static void DrawInto<T>(
    ReadOnlySpan<Point3> items,
    Shape3 shape,
    T value,
    Span<T> dst) where T : unmanaged
```

- `items` — Finite XYZ points in any order. No sorting or allocation.
- `shape` — Destination dimensions in ZYX order.
- `value` — Replacement sample of the destination type.
- `dst` — Initialized, disjoint active pixels. Untouched samples retain their values.

Paint all cells touched by points in a positioned tile. Include shared edges and corners.

```csharp
public static void DrawInto<T>(
    ReadOnlySpan<Point3> items,
    Shape3 shape,
    Point3 origin,
    T value,
    Span<T> dst) where T : unmanaged
```

- `items` — Finite XYZ points in any order. No sorting or allocation.
- `shape` — Destination dimensions in ZYX order.
- `origin` — Global XYZ index of the first sample, integral and nonnegative.
- `value` — Replacement sample of the destination type.
- `dst` — Initialized, disjoint active pixels. Untouched samples retain their values.

Paint all cells touched by segments in an image at the origin. Include shared edges and corners.

```csharp
public static void DrawInto<T>(
    ReadOnlySpan<Line3> items,
    Shape3 shape,
    T value,
    Span<T> dst) where T : unmanaged
```

- `items` — Finite XYZ segments in any order. No sorting or allocation.
- `shape` — Destination dimensions in ZYX order.
- `value` — Replacement sample of the destination type.
- `dst` — Initialized, disjoint active pixels. Untouched samples retain their values.

Paint all cells touched by segments in a positioned tile. Include shared edges and corners.

```csharp
public static void DrawInto<T>(
    ReadOnlySpan<Line3> items,
    Shape3 shape,
    Point3 origin,
    T value,
    Span<T> dst) where T : unmanaged
```

- `items` — Finite XYZ segments in any order. No sorting or allocation.
- `shape` — Destination dimensions in ZYX order.
- `origin` — Global XYZ index of the first sample, integral and nonnegative.
- `value` — Replacement sample of the destination type.
- `dst` — Initialized, disjoint active pixels. Untouched samples retain their values.

Paint all cells touched by triangles in an image at the origin. Include shared edges and corners.

```csharp
public static void DrawInto<T>(
    ReadOnlySpan<Triangle> items,
    Shape3 shape,
    T value,
    Span<T> dst) where T : unmanaged
```

- `items` — Finite XYZ triangles in any order. No sorting or allocation.
- `shape` — Destination dimensions in ZYX order.
- `value` — Replacement sample of the destination type.
- `dst` — Initialized, disjoint active pixels. Untouched samples retain their values.

Paint all cells touched by triangles in a positioned tile. Include shared edges and corners.

```csharp
public static void DrawInto<T>(
    ReadOnlySpan<Triangle> items,
    Shape3 shape,
    Point3 origin,
    T value,
    Span<T> dst) where T : unmanaged
```

- `items` — Finite XYZ triangles in any order. No sorting or allocation.
- `shape` — Destination dimensions in ZYX order.
- `origin` — Global XYZ index of the first sample, integral and nonnegative.
- `value` — Replacement sample of the destination type.
- `dst` — Initialized, disjoint active pixels. Untouched samples retain their values.

Paint all cells touched by stationary points in an image at the origin. Include shared edges and corners.

```csharp
public static void DrawInto<T>(
    ReadOnlySpan<CriticalPoint> items,
    Shape3 shape,
    T value,
    Span<T> dst) where T : unmanaged
```

- `items` — Finite XYZ stationary points in any order. No sorting or allocation.
- `shape` — Destination dimensions in ZYX order.
- `value` — Replacement sample of the destination type.
- `dst` — Initialized, disjoint active pixels. Untouched samples retain their values.

Paint all cells touched by stationary points in a positioned tile. Include shared edges and corners.

```csharp
public static void DrawInto<T>(
    ReadOnlySpan<CriticalPoint> items,
    Shape3 shape,
    Point3 origin,
    T value,
    Span<T> dst) where T : unmanaged
```

- `items` — Finite XYZ stationary points in any order. No sorting or allocation.
- `shape` — Destination dimensions in ZYX order.
- `origin` — Global XYZ index of the first sample, integral and nonnegative.
- `value` — Replacement sample of the destination type.
- `dst` — Initialized, disjoint active pixels. Untouched samples retain their values.

### `Native.EditInto`

Clear small foreground objects or fill four-connected holes. The XY border closes each region.

```csharp
public static void EditInto(
    Shape2 shape,
    ReadOnlySpan<byte> src,
    uint limit,
    Span<uint> labels,
    Span<uint> parents,
    Span<ulong> sizes,
    Span<byte> dst,
    byte fill = 0)
```

- `shape` — Image dimensions in YX order.
- `src` — Active input samples in row-major order, without pool padding.
- `limit` — Inclusive upper bound on component size in pixels.
- `labels` — Disjoint scratch labels, one per pixel.
- `parents` — Disjoint union table sized by LabelParentLength.
- `sizes` — One counter per parent entry including background.
- `dst` — Disjoint writable result for the active samples.
- `fill` — Zero removes foreground objects. A positive value fills eligible background, including along the border.

Remove small objects or fill enclosed holes with a nonzero fill byte. Requires full coverage.

```csharp
public static void EditInto(
    Shape3 shape,
    ReadOnlySpan<byte> src,
    uint limit,
    Span<uint> labels,
    Span<uint> parents,
    Span<ulong> sizes,
    Span<byte> dst,
    byte fill = 0)
```

- `shape` — Logical depth, height and width in pixels, including planes outside this call.
- `src` — Active input samples in logical order, excluding pool capacity.
- `limit` — Component size cutoff in voxels.
- `labels` — Writable label workspace for the complete volume.
- `parents` — Mutable union-find table, including entry zero for background.
- `sizes` — Mutable component counts indexed by label.
- `dst` — Writable result, disjoint from the inputs and workspace.
- `fill` — Zero selects removal. A nonzero byte fills enclosed holes with that value.

### `Native.EditWindowInto`

Edit complete four-connected regions across row owners. Only the image border closes holes.

```csharp
public static void EditWindowInto(
    Shape2 shape,
    ReadOnlySpan<Plane> slabs,
    uint limit,
    Span<uint> labels,
    Span<uint> parents,
    Span<ulong> sizes,
    Span<byte> dst,
    byte fill = 0,
    Span<byte> workspace = default)
```

- `shape` — Image dimensions in YX order.
- `slabs` — Consecutive full-width strips including support rows. Each index is a global first row.
- `limit` — Inclusive upper bound on component size in pixels.
- `labels` — Disjoint scratch labels, one per pixel.
- `parents` — Disjoint union table sized by LabelParentLength.
- `sizes` — One counter per parent entry including background.
- `dst` — Disjoint writable result for the active samples.
- `fill` — Zero removes foreground objects. A positive value fills eligible background, including along the border.
- `workspace` — Descriptor storage sized by WindowWorkspaceBytes for the number of row strips.

Remove small objects or fill enclosed holes with a nonzero fill byte. Requires full coverage. Supply full-XY slabs and descriptor workspace as needed.

```csharp
public static void EditWindowInto(
    Shape3 shape,
    ReadOnlySpan<Plane> slabs,
    uint limit,
    Span<uint> labels,
    Span<uint> parents,
    Span<ulong> sizes,
    Span<byte> dst,
    byte fill = 0,
    Span<byte> workspace = default)
```

- `shape` — Logical depth, height and width in pixels, including planes outside this call.
- `slabs` — Consecutive full-XY slabs with global starting Z, including required neighbors.
- `limit` — Component size cutoff in voxels.
- `labels` — Writable label workspace for the complete volume.
- `parents` — Mutable union-find table, including entry zero for background.
- `sizes` — Mutable component counts indexed by label.
- `dst` — Writable result, disjoint from the inputs and workspace.
- `fill` — Zero selects removal. A nonzero byte fills enclosed holes with that value.
- `workspace` — Eight-byte-aligned bytes from WindowWorkspaceBytes(slabs.Length). Omit only if the result is zero.

### `Native.EdtInto`

Measure Euclidean distance to zero in a plane. All foreground uses the virtual YX site (-1,0).

```csharp
public static void EdtInto(Shape2 shape, ReadOnlySpan<byte> src, Span<double> line, Span<double> dst)
```

- `shape` — Image dimensions in YX order.
- `src` — Active input samples in row-major order, without pool padding.
- `line` — Disjoint triples of doubles, one triple per sample on the longest axis.
- `dst` — Disjoint writable result for the active samples.

Measure Euclidean distance to zero in a volume. All foreground uses the virtual ZYX site (-1,0,0).

```csharp
public static void EdtInto(Shape3 shape, ReadOnlySpan<byte> src, Span<double> line, Span<double> dst)
```

- `shape` — Volume dimensions in ZYX order.
- `src` — Active input samples in row-major order, without pool padding.
- `line` — Disjoint triples of doubles, one triple per sample on the longest axis.
- `dst` — Disjoint writable result for the active samples.

### `Native.EqualizeBinsInto`

Equalize intensities using histogram bins defined by their left edges, with caller-owned cumulative counts and running ranks.

```csharp
public static void EqualizeBinsInto(
    ReadOnlySpan<byte> src,
    ReadOnlySpan<double> leftEdges,
    ReadOnlySpan<ulong> counts,
    ReadOnlySpan<ulong> prefix,
    Span<ulong> rank,
    Span<byte> dst)
```

<details><summary>Show 7 other overloads</summary>

```csharp
public static void EqualizeBinsInto(
    ReadOnlySpan<sbyte> src,
    ReadOnlySpan<double> leftEdges,
    ReadOnlySpan<ulong> counts,
    ReadOnlySpan<ulong> prefix,
    Span<ulong> rank,
    Span<sbyte> dst)
public static void EqualizeBinsInto(
    ReadOnlySpan<ushort> src,
    ReadOnlySpan<double> leftEdges,
    ReadOnlySpan<ulong> counts,
    ReadOnlySpan<ulong> prefix,
    Span<ulong> rank,
    Span<ushort> dst)
public static void EqualizeBinsInto(
    ReadOnlySpan<short> src,
    ReadOnlySpan<double> leftEdges,
    ReadOnlySpan<ulong> counts,
    ReadOnlySpan<ulong> prefix,
    Span<ulong> rank,
    Span<short> dst)
public static void EqualizeBinsInto(
    ReadOnlySpan<uint> src,
    ReadOnlySpan<double> leftEdges,
    ReadOnlySpan<ulong> counts,
    ReadOnlySpan<ulong> prefix,
    Span<ulong> rank,
    Span<uint> dst)
public static void EqualizeBinsInto(
    ReadOnlySpan<int> src,
    ReadOnlySpan<double> leftEdges,
    ReadOnlySpan<ulong> counts,
    ReadOnlySpan<ulong> prefix,
    Span<ulong> rank,
    Span<int> dst)
public static void EqualizeBinsInto(
    ReadOnlySpan<float> src,
    ReadOnlySpan<double> leftEdges,
    ReadOnlySpan<ulong> counts,
    ReadOnlySpan<ulong> prefix,
    Span<ulong> rank,
    Span<float> dst)
public static void EqualizeBinsInto(
    ReadOnlySpan<double> src,
    ReadOnlySpan<double> leftEdges,
    ReadOnlySpan<ulong> counts,
    ReadOnlySpan<ulong> prefix,
    Span<ulong> rank,
    Span<double> dst)
```

</details>

- `src` — Active input samples in logical order, excluding pool capacity.
- `leftEdges` — Increasing left edges in input intensity units, one per bin.
- `counts` — Population of each histogram bin in coordinate order.
- `prefix` — Cumulative counts starting at zero, with one more entry than bins.
- `rank` — Mutable occurrence index per bin. Reuse across consecutive spans in one sweep.
- `dst` — Writable result, disjoint from the inputs and workspace.

### `Native.EqualizeDenseInto`

Equalize intensities in sample order using one histogram bin per possible input value. Reuse prefix and advancing rank across spans.

```csharp
public static void EqualizeDenseInto(
    ReadOnlySpan<byte> src,
    ReadOnlySpan<ulong> counts,
    ReadOnlySpan<ulong> prefix,
    Span<ulong> rank,
    Span<byte> dst)
```

<details><summary>Show 3 other overloads</summary>

```csharp
public static void EqualizeDenseInto(
    ReadOnlySpan<sbyte> src,
    ReadOnlySpan<ulong> counts,
    ReadOnlySpan<ulong> prefix,
    Span<ulong> rank,
    Span<sbyte> dst)
public static void EqualizeDenseInto(
    ReadOnlySpan<ushort> src,
    ReadOnlySpan<ulong> counts,
    ReadOnlySpan<ulong> prefix,
    Span<ulong> rank,
    Span<ushort> dst)
public static void EqualizeDenseInto(
    ReadOnlySpan<short> src,
    ReadOnlySpan<ulong> counts,
    ReadOnlySpan<ulong> prefix,
    Span<ulong> rank,
    Span<short> dst)
```

</details>

- `src` — Active input samples in logical order, excluding pool capacity.
- `counts` — Population of each histogram bin in coordinate order.
- `prefix` — Cumulative counts starting at zero, with one more entry than bins.
- `rank` — Mutable occurrence index per bin. Reuse across consecutive spans in one sweep.
- `dst` — Writable result, disjoint from the inputs and workspace.

### `Native.EqualizeKeysInto`

Equalize using sorted sparse keys with interpolation. Preserve rank across ordered spans.

```csharp
public static void EqualizeKeysInto(
    ReadOnlySpan<byte> src,
    ReadOnlySpan<byte> keys,
    ReadOnlySpan<ulong> counts,
    ReadOnlySpan<ulong> prefix,
    Span<ulong> rank,
    Span<byte> dst)
```

<details><summary>Show 9 other overloads</summary>

```csharp
public static void EqualizeKeysInto(
    ReadOnlySpan<sbyte> src,
    ReadOnlySpan<sbyte> keys,
    ReadOnlySpan<ulong> counts,
    ReadOnlySpan<ulong> prefix,
    Span<ulong> rank,
    Span<sbyte> dst)
public static void EqualizeKeysInto(
    ReadOnlySpan<ushort> src,
    ReadOnlySpan<ushort> keys,
    ReadOnlySpan<ulong> counts,
    ReadOnlySpan<ulong> prefix,
    Span<ulong> rank,
    Span<ushort> dst)
public static void EqualizeKeysInto(
    ReadOnlySpan<short> src,
    ReadOnlySpan<short> keys,
    ReadOnlySpan<ulong> counts,
    ReadOnlySpan<ulong> prefix,
    Span<ulong> rank,
    Span<short> dst)
public static void EqualizeKeysInto(
    ReadOnlySpan<uint> src,
    ReadOnlySpan<uint> keys,
    ReadOnlySpan<ulong> counts,
    ReadOnlySpan<ulong> prefix,
    Span<ulong> rank,
    Span<uint> dst)
public static void EqualizeKeysInto(
    ReadOnlySpan<int> src,
    ReadOnlySpan<int> keys,
    ReadOnlySpan<ulong> counts,
    ReadOnlySpan<ulong> prefix,
    Span<ulong> rank,
    Span<int> dst)
public static void EqualizeKeysInto(
    ReadOnlySpan<float> src,
    ReadOnlySpan<float> keys,
    ReadOnlySpan<ulong> counts,
    ReadOnlySpan<ulong> prefix,
    Span<ulong> rank,
    Span<float> dst)
public static void EqualizeKeysInto(
    ReadOnlySpan<double> src,
    ReadOnlySpan<double> keys,
    ReadOnlySpan<ulong> counts,
    ReadOnlySpan<ulong> prefix,
    Span<ulong> rank,
    Span<double> dst)
public static void EqualizeKeysInto(
    ReadOnlySpan<ulong> src,
    ReadOnlySpan<ulong> keys,
    ReadOnlySpan<ulong> counts,
    ReadOnlySpan<ulong> prefix,
    Span<ulong> rank,
    Span<ulong> dst)
public static void EqualizeKeysInto(
    ReadOnlySpan<long> src,
    ReadOnlySpan<long> keys,
    ReadOnlySpan<ulong> counts,
    ReadOnlySpan<ulong> prefix,
    Span<ulong> rank,
    Span<long> dst)
```

</details>

- `src` — Active input samples in logical order, excluding pool capacity.
- `keys` — Increasing sparse sample coordinates corresponding to counts.
- `counts` — Population of each histogram bin in coordinate order.
- `prefix` — Cumulative counts starting at zero, with one more entry than bins.
- `rank` — Mutable occurrence index per bin. Reuse across consecutive spans in one sweep.
- `dst` — Writable result, disjoint from the inputs and workspace.

### `Native.EqualizePreparedDenseInto`

Equalize the next span using the cumulative counts from PrepareEqualization. Keep it immutable. Only visited bins are checked. Discard output and ranks after failure.

```csharp
public static void EqualizePreparedDenseInto(
    ReadOnlySpan<byte> src,
    ReadOnlySpan<ulong> prefix,
    Span<ulong> rank,
    Span<byte> dst)
```

<details><summary>Show 3 other overloads</summary>

```csharp
public static void EqualizePreparedDenseInto(
    ReadOnlySpan<sbyte> src,
    ReadOnlySpan<ulong> prefix,
    Span<ulong> rank,
    Span<sbyte> dst)
public static void EqualizePreparedDenseInto(
    ReadOnlySpan<ushort> src,
    ReadOnlySpan<ulong> prefix,
    Span<ulong> rank,
    Span<ushort> dst)
public static void EqualizePreparedDenseInto(
    ReadOnlySpan<short> src,
    ReadOnlySpan<ulong> prefix,
    Span<ulong> rank,
    Span<short> dst)
```

</details>

- `src` — Active input samples in logical order, excluding pool capacity.
- `prefix` — Cumulative counts starting at zero, with one more entry than bins.
- `rank` — Mutable occurrence index per bin. Reuse across consecutive spans in one sweep.
- `dst` — Writable result, disjoint from the inputs and workspace.

### `Native.Euler2DInto`

Rotate about (cx, cy) in radians and translate by (dx, dy), optionally inverting the transform.

```csharp
public static void Euler2DInto(
    Shape2 shape,
    double cx,
    double cy,
    double radians,
    double dx,
    double dy,
    bool inverse,
    Interpolation mode,
    ReadOnlySpan<byte> src,
    Span<byte> dst)
```

<details><summary>Show 7 other overloads</summary>

```csharp
public static void Euler2DInto(
    Shape2 shape,
    double cx,
    double cy,
    double radians,
    double dx,
    double dy,
    bool inverse,
    Interpolation mode,
    ReadOnlySpan<sbyte> src,
    Span<sbyte> dst)
public static void Euler2DInto(
    Shape2 shape,
    double cx,
    double cy,
    double radians,
    double dx,
    double dy,
    bool inverse,
    Interpolation mode,
    ReadOnlySpan<ushort> src,
    Span<ushort> dst)
public static void Euler2DInto(
    Shape2 shape,
    double cx,
    double cy,
    double radians,
    double dx,
    double dy,
    bool inverse,
    Interpolation mode,
    ReadOnlySpan<short> src,
    Span<short> dst)
public static void Euler2DInto(
    Shape2 shape,
    double cx,
    double cy,
    double radians,
    double dx,
    double dy,
    bool inverse,
    Interpolation mode,
    ReadOnlySpan<uint> src,
    Span<uint> dst)
public static void Euler2DInto(
    Shape2 shape,
    double cx,
    double cy,
    double radians,
    double dx,
    double dy,
    bool inverse,
    Interpolation mode,
    ReadOnlySpan<int> src,
    Span<int> dst)
public static void Euler2DInto(
    Shape2 shape,
    double cx,
    double cy,
    double radians,
    double dx,
    double dy,
    bool inverse,
    Interpolation mode,
    ReadOnlySpan<float> src,
    Span<float> dst)
public static void Euler2DInto(
    Shape2 shape,
    double cx,
    double cy,
    double radians,
    double dx,
    double dy,
    bool inverse,
    Interpolation mode,
    ReadOnlySpan<double> src,
    Span<double> dst)
```

</details>

- `shape` — Logical depth, height and width. X varies fastest.
- `cx` — Horizontal rotation center in pixels.
- `cy` — Vertical rotation center in pixels.
- `radians` — Rotation angle in radians.
- `dx` — Horizontal translation in pixels.
- `dy` — Vertical translation in pixels.
- `inverse` — Apply the inverse of the specified transform when true.
- `mode` — Nearest sample or linear interpolation.
- `src` — Active input samples in logical order, excluding pool capacity.
- `dst` — Writable result, disjoint from the inputs and workspace.

### `Native.ExtremaInto`

Find subpixel stationary points in the complete plane.

```csharp
public static ExtremaBatch ExtremaInto<T>(
    Shape2 shape,
    ReadOnlySpan<T> src,
    ulong firstCell,
    Span<CriticalPoint2> dst) where T : unmanaged
```

- `shape` — Image dimensions in YX order.
- `src` — Active input samples in row-major order, without pool padding.
- `firstCell` — Zero to start, then the continuation index returned by the previous call.
- `dst` — Space for complete XY or XYZ points. Only the returned prefix is initialized.

Find simultaneous zeros of the three centered partials and classify their Hessians. Cells require one real neighboring sample on each side. Discard failed batches.

```csharp
public static ExtremaBatch ExtremaInto<T>(
    Shape3 shape,
    ReadOnlySpan<T> src,
    ulong firstCell,
    Span<CriticalPoint> dst) where T : unmanaged
```

- `T` — 8–32 bit integers, Single or Double.

- `shape` — Global ZYX dimensions.
- `src` — Contiguous finite samples.
- `firstCell` — Zero initially, then NextCell for this volume.
- `dst` — Caller-owned storage for at least six hits.

**Returns** Written prefix and next cell or null on completion.

### `Native.ExtremaPlaneInto`

Find subpixel stationary points in the cells between planes z and z+1.

```csharp
public static ExtremaBatch ExtremaPlaneInto<T>(
    Shape3 shape,
    ReadOnlySpan<Plane> planes,
    ulong z,
    ulong firstCell,
    Span<CriticalPoint> dst) where T : unmanaged
```

- `T` — 8–32 bit integers, Single or Double.

- `shape` — Global ZYX dimensions.
- `planes` — Four borrowed full XY planes from z−1 through z+2.
- `z` — Lower cell plane from 1 through depth−3.
- `firstCell` — Zero initially, then NextCell for this layer.
- `dst` — At least six records. Discard a failed batch.

**Returns** Written prefix and next cell or null on completion.

### `Native.FastExtremaInto`

Find strict pixel extrema away from the border.

```csharp
public static ExtremaBatch FastExtremaInto(
    Shape2 shape,
    ReadOnlySpan<float> src,
    CriticalKind kind,
    double threshold,
    ulong firstCell,
    Span<nuint> dst)
```

- `shape` — Image dimensions in YX order.
- `src` — Active input samples in row-major order, without pool padding.
- `kind` — Maximum, minimum or unknown to accept either polarity.
- `threshold` — Response cutoff.
- `firstCell` — Zero to start, then the continuation index returned by the previous call.
- `dst` — Space for complete XY or XYZ points. Only the returned prefix is initialized.

Find strict voxel extrema away from the border.

```csharp
public static ExtremaBatch FastExtremaInto(
    Shape3 shape,
    ReadOnlySpan<float> src,
    CriticalKind kind,
    double threshold,
    ulong firstCell,
    Span<nuint> dst)
```

- `shape` — Volume dimensions in ZYX order.
- `src` — Active input samples in row-major order, without pool padding.
- `kind` — Maximum, minimum or unknown to accept either polarity.
- `threshold` — Response cutoff.
- `firstCell` — Zero to start, then the continuation index returned by the previous call.
- `dst` — Space for complete XY or XYZ points. Only the returned prefix is initialized.

### `Native.ForstnerResponse2Into`

Compute determinant over trace, returning zero below the trace cutoff.

```csharp
public static void ForstnerResponse2Into(
    ReadOnlySpan<float> xx,
    ReadOnlySpan<float> xy,
    ReadOnlySpan<float> yy,
    Span<float> dst)
```

- `xx` — Input XX components.
- `xy` — Input XY components.
- `yy` — Input YY components.
- `dst` — Disjoint writable result for the active samples.

### `Native.GaussianPartialInto`

Compute a separable Gaussian partial of a Float32 or Float64 image.

```csharp
public static void GaussianPartialInto<T>(
    Shape2 shape,
    ReadOnlySpan<T> src,
    ReadOnlySpan<double> sigma,
    ReadOnlySpan<byte> orders,
    Span<T> scratch,
    Span<T> dst,
    Boundary boundary = Boundary.Zero,
    double cval = 0) where T : unmanaged
```

- `shape` — Image dimensions in YX order.
- `src` — Active input samples in row-major order, without pool padding.
- `sigma` — Nonnegative scales in YX order. Zero skips the axis.
- `orders` — Derivative orders in YX order, each from zero through six. At least one must be positive.
- `scratch` — One image of sample storage suffices.
- `dst` — Disjoint writable result for the active samples.
- `boundary` — Extension at physical image edges.
- `cval` — Exterior value for constant extension.

### `Native.GaussianYxInto`

Smooth along Y then X with the same per-pass conversion rules as GaussianZyxInto.

```csharp
public static void GaussianYxInto<T>(
    Shape2 shape,
    ReadOnlySpan<T> src,
    ReadOnlySpan<double> sigma,
    Span<T> dst,
    Span<T> scratch,
    ReadOnlySpan<ulong> radius = default,
    Boundary boundary = Boundary.Zero,
    double cval = 0) where T : unmanaged
```

- `shape` — Image dimensions in YX order.
- `src` — Active input samples in row-major order, without pool padding.
- `sigma` — Nonnegative scales in YX order. Zero skips the axis.
- `dst` — Disjoint writable result for the active samples.
- `scratch` — One image of sample storage suffices.
- `radius` — Optional YX radii. Omit for four-sigma support.
- `boundary` — Extension at physical image edges.
- `cval` — Exterior value for constant extension.

### `Native.GaussianZyxInto`

Smooth the volume with a Gaussian filter in ZYX order using Float64 sums and zero exterior by default. Supply three scales in samples. Zero skips an axis. Radius defaults to floor(4*sigma + 0.5). Integer results truncate toward zero after each pass. Provide one XY scratch plane per active axis after the first.

```csharp
public static void GaussianZyxInto(
    Shape3 shape,
    ReadOnlySpan<byte> src,
    ReadOnlySpan<double> sigma,
    Span<byte> dst,
    Span<byte> scratch,
    ReadOnlySpan<ulong> radius = default,
    Boundary boundary = Boundary.Zero,
    double cval = 0)
```

<details><summary>Show 7 other overloads</summary>

```csharp
public static void GaussianZyxInto(
    Shape3 shape,
    ReadOnlySpan<sbyte> src,
    ReadOnlySpan<double> sigma,
    Span<sbyte> dst,
    Span<sbyte> scratch,
    ReadOnlySpan<ulong> radius = default,
    Boundary boundary = Boundary.Zero,
    double cval = 0)
public static void GaussianZyxInto(
    Shape3 shape,
    ReadOnlySpan<ushort> src,
    ReadOnlySpan<double> sigma,
    Span<ushort> dst,
    Span<ushort> scratch,
    ReadOnlySpan<ulong> radius = default,
    Boundary boundary = Boundary.Zero,
    double cval = 0)
public static void GaussianZyxInto(
    Shape3 shape,
    ReadOnlySpan<short> src,
    ReadOnlySpan<double> sigma,
    Span<short> dst,
    Span<short> scratch,
    ReadOnlySpan<ulong> radius = default,
    Boundary boundary = Boundary.Zero,
    double cval = 0)
public static void GaussianZyxInto(
    Shape3 shape,
    ReadOnlySpan<uint> src,
    ReadOnlySpan<double> sigma,
    Span<uint> dst,
    Span<uint> scratch,
    ReadOnlySpan<ulong> radius = default,
    Boundary boundary = Boundary.Zero,
    double cval = 0)
public static void GaussianZyxInto(
    Shape3 shape,
    ReadOnlySpan<int> src,
    ReadOnlySpan<double> sigma,
    Span<int> dst,
    Span<int> scratch,
    ReadOnlySpan<ulong> radius = default,
    Boundary boundary = Boundary.Zero,
    double cval = 0)
public static void GaussianZyxInto(
    Shape3 shape,
    ReadOnlySpan<float> src,
    ReadOnlySpan<double> sigma,
    Span<float> dst,
    Span<float> scratch,
    ReadOnlySpan<ulong> radius = default,
    Boundary boundary = Boundary.Zero,
    double cval = 0)
public static void GaussianZyxInto(
    Shape3 shape,
    ReadOnlySpan<double> src,
    ReadOnlySpan<double> sigma,
    Span<double> dst,
    Span<double> scratch,
    ReadOnlySpan<ulong> radius = default,
    Boundary boundary = Boundary.Zero,
    double cval = 0)
```

</details>

- `shape` — Logical depth, height and width. X varies fastest.
- `src` — Active input samples in logical order, excluding pool capacity.
- `sigma` — Three nonnegative standard deviations in ZYX sample units. Zero skips an axis.
- `dst` — Writable result, disjoint from the inputs and workspace.
- `scratch` — One XY plane per active axis after the first, in the sample type.
- `radius` — Three ZYX half widths, or an empty span for automatic support.
- `boundary` — Physical edge rule. Defaults to zero. Periodic wraps to the opposite edge.
- `cval` — Exterior sample for Boundary.Constant. Other rules ignore it.

### `Native.GaussianZyxWindowInto`

Smooth the requested planes with a Gaussian filter along Z, Y and X, using zero outside the image by default. Supply the same triples and scratch as GaussianZyxInto.

```csharp
public static void GaussianZyxWindowInto<T>(
    Shape3 shape,
    ReadOnlySpan<Plane> slabs,
    ulong z,
    ReadOnlySpan<double> sigma,
    Span<T> dst,
    Span<T> scratch,
    ReadOnlySpan<ulong> radius = default,
    Span<byte> workspace = default,
    Boundary boundary = Boundary.Zero,
    double cval = 0) where T : unmanaged
```

- `shape` — Logical depth, height and width in pixels, including planes outside this call.
- `slabs` — Consecutive full-XY slabs with global starting Z, including required neighbors.
- `z` — Zero-based global Z of the first output plane.
- `sigma` — Three nonnegative standard deviations in ZYX sample units. Zero skips an axis.
- `dst` — Writable result, disjoint from the inputs and workspace.
- `scratch` — One typed XY plane for each active axis after the first.
- `radius` — ZYX half widths or an empty span for automatic support.
- `workspace` — Eight-byte-aligned bytes from WindowWorkspaceBytes(slabs.Length). Omit only if the result is zero.
- `boundary` — Physical edge rule. Supply all Z planes when periodic support crosses an end.
- `cval` — Finite sample for constant extension.

### `Native.GradientInto`

Compute centered X and Y derivatives.

```csharp
public static void GradientInto(
    Shape2 shape,
    ReadOnlySpan<float> src,
    Span<float> dx,
    Span<float> dy,
    PlaneBoundary boundary = PlaneBoundary.Zero,
    float cval = 0)
```

- `shape` — Image dimensions in YX order.
- `src` — Active input samples in row-major order, without pool padding.
- `dx` — Writable X component.
- `dy` — Writable Y component.
- `boundary` — Extension at physical image edges.
- `cval` — Exterior value for constant extension.

Estimate how quickly intensity changes along X, Y and Z at each voxel. Each component uses (next − previous) / 2. The Z exterior is zero.

```csharp
public static void GradientInto(
    Shape3 shape,
    ReadOnlySpan<float> src,
    Span<float> dx,
    Span<float> dy,
    Span<float> dz,
    PlaneBoundary boundary = PlaneBoundary.Zero,
    float cval = 0)
```

- `shape` — Logical depth, height and width in pixels, including planes outside this call.
- `src` — Active input samples in logical order, excluding pool capacity.
- `dx` — Writable X derivative, one value per output sample.
- `dy` — Writable Y derivative, one value per output sample.
- `dz` — Writable Z derivative, one value per output sample.
- `boundary` — How to extend the image at a physical XY edge.
- `cval` — Finite sample for constant XY extension.

### `Native.GradientPlaneInto`

Estimate the X, Y and Z components of the intensity gradient on one plane of a smoothed volume. A unit rise along X gives an interior X component of +1. The default XY exterior is zero.

```csharp
public static void GradientPlaneInto(
    Shape3 shape,
    ulong z,
    ReadOnlySpan<Plane> smoothed,
    Span<float> dx,
    Span<float> dy,
    Span<float> dz)
```

- `shape` — Logical depth, height and width in pixels, including planes outside this call.
- `z` — Zero-based global Z of the first output plane.
- `smoothed` — Ordered smoothed XY planes including the required neighbors.
- `dx` — Writable X derivative, one value per output sample.
- `dy` — Writable Y derivative, one value per output sample.
- `dz` — Writable Z derivative, one value per output sample.

Estimate the X, Y and Z components of the intensity gradient on one plane of a smoothed volume. A unit rise along X gives an interior X component of +1. The default XY exterior is zero.

```csharp
public static void GradientPlaneInto(
    Shape3 shape,
    ulong z,
    ReadOnlySpan<Plane> smoothed,
    PlaneBoundary boundary,
    Span<float> dx,
    Span<float> dy,
    Span<float> dz,
    float cval = 0)
```

- `shape` — Logical depth, height and width in pixels, including planes outside this call.
- `z` — Zero-based global Z of the first output plane.
- `smoothed` — Ordered smoothed XY planes including the required neighbors.
- `boundary` — How to extend the image at a physical XY edge.
- `dx` — Writable X derivative, one value per output sample.
- `dy` — Writable Y derivative, one value per output sample.
- `dz` — Writable Z derivative, one value per output sample.
- `cval` — Finite sample for constant XY extension.

### `Native.GradientWindowInto`

Compute centered X and Y derivatives. Read borrowed row strips.

```csharp
public static void GradientWindowInto(
    Shape2 shape,
    ReadOnlySpan<Plane> slabs,
    ulong y,
    Span<float> dx,
    Span<float> dy,
    PlaneBoundary boundary = PlaneBoundary.Zero,
    float cval = 0,
    Span<byte> workspace = default)
```

- `shape` — Image dimensions in YX order.
- `slabs` — Consecutive full-width strips including support rows. Each index is a global first row.
- `y` — Global first output row.
- `dx` — Writable X component.
- `dy` — Writable Y component.
- `boundary` — Extension at physical image edges.
- `cval` — Exterior value for constant extension.
- `workspace` — Descriptor storage sized by WindowWorkspaceBytes for the number of row strips.

Estimate how quickly intensity changes along X, Y and Z at each voxel. Each component uses (next − previous) / 2. The Z exterior is zero. Supply full-XY slabs and descriptor workspace as needed.

```csharp
public static void GradientWindowInto(
    Shape3 shape,
    ReadOnlySpan<Plane> slabs,
    ulong z,
    Span<float> dx,
    Span<float> dy,
    Span<float> dz,
    PlaneBoundary boundary = PlaneBoundary.Zero,
    Span<byte> workspace = default,
    float cval = 0)
```

- `shape` — Logical depth, height and width in pixels, including planes outside this call.
- `slabs` — Consecutive full-XY slabs with global starting Z, including required neighbors.
- `z` — Zero-based global Z of the first output plane.
- `dx` — Writable X derivative, one value per output sample.
- `dy` — Writable Y derivative, one value per output sample.
- `dz` — Writable Z derivative, one value per output sample.
- `boundary` — How to extend the image at a physical XY edge.
- `workspace` — Eight-byte-aligned bytes from WindowWorkspaceBytes(slabs.Length). Omit only if the result is zero.
- `cval` — Finite sample for constant XY extension.

### `Native.HarrisResponse2Into`

Compute determinant minus k times the squared trace at each point.

```csharp
public static void HarrisResponse2Into(
    ReadOnlySpan<float> xx,
    ReadOnlySpan<float> xy,
    ReadOnlySpan<float> yy,
    float k,
    Span<float> dst)
```

- `xx` — Input XX components.
- `xy` — Input XY components.
- `yy` — Input YY components.
- `k` — Harris trace penalty.
- `dst` — Disjoint writable result for the active samples.

### `Native.HessianAtInto`

Interpolate the Hessian at a subpixel point inside the derivative grid.

```csharp
public static void HessianAtInto<T>(
    Shape2 shape,
    ReadOnlySpan<T> src,
    Point2 point,
    Span<double> dst) where T : unmanaged
```

- `shape` — Image dimensions in YX order.
- `src` — Active input samples in row-major order, without pool padding.
- `point` — Subpixel XY position.
- `dst` — Three entries in XX, XY, YY order.

Interpolate the six centered Hessian entries at a fractional location.

```csharp
public static void HessianAtInto<T>(
    Shape3 shape,
    ReadOnlySpan<T> src,
    Point3 point,
    Span<double> dst) where T : unmanaged
```

- `T` — 8–32 bit integers, Single or Double.

- `shape` — Global ZYX dimensions with at least four samples per axis.
- `src` — Contiguous finite scalar samples.
- `point` — Global XYZ coordinates within the one-sample interior.
- `dst` — Six doubles in XX, XY, XZ, YY, YZ, ZZ order.

### `Native.HessianInto`

Compute the three independent entries of the planar Hessian.

```csharp
public static void HessianInto(
    Shape2 shape,
    ReadOnlySpan<float> src,
    Span<float> xx,
    Span<float> xy,
    Span<float> yy,
    PlaneBoundary boundary = PlaneBoundary.Zero,
    float cval = 0)
```

- `shape` — Image dimensions in YX order.
- `src` — Active input samples in row-major order, without pool padding.
- `xx` — Writable XX component.
- `xy` — Writable XY component.
- `yy` — Writable YY component.
- `boundary` — Extension at physical image edges.
- `cval` — Exterior value for constant extension.

Compute the Hessian at each voxel. Its six independent second derivatives describe axial curvature and changes in slope across axes. The Z exterior is zero.

```csharp
public static void HessianInto(
    Shape3 shape,
    ReadOnlySpan<float> src,
    Span<float> xx,
    Span<float> xy,
    Span<float> xz,
    Span<float> yy,
    Span<float> yz,
    Span<float> zz,
    PlaneBoundary boundary = PlaneBoundary.Zero,
    float cval = 0)
```

- `shape` — Logical depth, height and width in pixels, including planes outside this call.
- `src` — Active input samples in logical order, excluding pool capacity.
- `xx` — Writable XX component, one entry per symmetric matrix.
- `xy` — Writable XY component, one entry per symmetric matrix.
- `xz` — Writable XZ component, one entry per symmetric matrix.
- `yy` — Writable YY component, one entry per symmetric matrix.
- `yz` — Writable YZ component, one entry per symmetric matrix.
- `zz` — Writable ZZ component, one entry per symmetric matrix.
- `boundary` — How to extend the image at a physical XY edge.
- `cval` — Finite sample for constant XY extension.

### `Native.HessianPlaneAtInto`

Interpolate the Hessian directly from four adjacent planes.

```csharp
public static void HessianPlaneAtInto<T>(
    Shape3 shape,
    ReadOnlySpan<Plane> planes,
    Point3 point,
    Span<double> dst) where T : unmanaged
```

- `T` — 8–32 bit integers, Single or Double.

- `shape` — Global ZYX dimensions.
- `planes` — Four full XY planes starting one below the owning cell layer.
- `point` — Global XYZ position. The last interior sample belongs to the previous cell.
- `dst` — Six doubles in XX, XY, XZ, YY, YZ, ZZ order.

### `Native.HessianPlaneInto`

Compute the Hessian on one plane of a smoothed volume to measure local curvature. Write its components in XX, XY, XZ, YY, YZ and ZZ order. The default XY exterior is zero.

```csharp
public static void HessianPlaneInto(
    Shape3 shape,
    ulong z,
    ReadOnlySpan<Plane> smoothed,
    Span<float> xx,
    Span<float> xy,
    Span<float> xz,
    Span<float> yy,
    Span<float> yz,
    Span<float> zz)
```

- `shape` — Logical depth, height and width in pixels, including planes outside this call.
- `z` — Zero-based global Z of the first output plane.
- `smoothed` — Ordered smoothed XY planes including the required neighbors.
- `xx` — Writable XX component, one entry per symmetric matrix.
- `xy` — Writable XY component, one entry per symmetric matrix.
- `xz` — Writable XZ component, one entry per symmetric matrix.
- `yy` — Writable YY component, one entry per symmetric matrix.
- `yz` — Writable YZ component, one entry per symmetric matrix.
- `zz` — Writable ZZ component, one entry per symmetric matrix.

Compute the Hessian on one plane of a smoothed volume to measure local curvature. Write its components in XX, XY, XZ, YY, YZ and ZZ order. The default XY exterior is zero.

```csharp
public static void HessianPlaneInto(
    Shape3 shape,
    ulong z,
    ReadOnlySpan<Plane> smoothed,
    PlaneBoundary boundary,
    Span<float> xx,
    Span<float> xy,
    Span<float> xz,
    Span<float> yy,
    Span<float> yz,
    Span<float> zz,
    float cval = 0)
```

- `shape` — Logical depth, height and width in pixels, including planes outside this call.
- `z` — Zero-based global Z of the first output plane.
- `smoothed` — Ordered smoothed XY planes including the required neighbors.
- `boundary` — How to extend the image at a physical XY edge.
- `xx` — Writable XX component, one entry per symmetric matrix.
- `xy` — Writable XY component, one entry per symmetric matrix.
- `xz` — Writable XZ component, one entry per symmetric matrix.
- `yy` — Writable YY component, one entry per symmetric matrix.
- `yz` — Writable YZ component, one entry per symmetric matrix.
- `zz` — Writable ZZ component, one entry per symmetric matrix.
- `cval` — Finite sample for constant XY extension.

### `Native.HessianResponse3Into`

Write a blob, tube or sheet score multiplied by sigma to the sixth power.

```csharp
public static void HessianResponse3Into(
    ReadOnlySpan<float> xx,
    ReadOnlySpan<float> xy,
    ReadOnlySpan<float> xz,
    ReadOnlySpan<float> yy,
    ReadOnlySpan<float> yz,
    ReadOnlySpan<float> zz,
    HessianResponse kind,
    double sigma,
    Span<float> dst)
```

- `xx` — Borrowed XX component, one entry per symmetric matrix.
- `xy` — Borrowed XY component, one entry per symmetric matrix.
- `xz` — Borrowed XZ component, one entry per symmetric matrix.
- `yy` — Borrowed YY component, one entry per symmetric matrix.
- `yz` — Borrowed YZ component, one entry per symmetric matrix.
- `zz` — Borrowed ZZ component, one entry per symmetric matrix.
- `kind` — Response formula to evaluate for each symmetric matrix.
- `sigma` — Detector scale used for sixth-power response normalization.
- `dst` — Writable result, disjoint from the inputs and workspace.

### `Native.HessianWindowInto`

Compute the three independent entries of the planar Hessian. Read borrowed row strips.

```csharp
public static void HessianWindowInto(
    Shape2 shape,
    ReadOnlySpan<Plane> slabs,
    ulong y,
    Span<float> xx,
    Span<float> xy,
    Span<float> yy,
    PlaneBoundary boundary = PlaneBoundary.Zero,
    float cval = 0,
    Span<byte> workspace = default)
```

- `shape` — Image dimensions in YX order.
- `slabs` — Consecutive full-width strips including support rows. Each index is a global first row.
- `y` — Global first output row.
- `xx` — Writable XX component.
- `xy` — Writable XY component.
- `yy` — Writable YY component.
- `boundary` — Extension at physical image edges.
- `cval` — Exterior value for constant extension.
- `workspace` — Descriptor storage sized by WindowWorkspaceBytes for the number of row strips.

Compute the Hessian at each voxel. Its six independent second derivatives describe axial curvature and changes in slope across axes. The Z exterior is zero. Supply full-XY slabs and descriptor workspace as needed.

```csharp
public static void HessianWindowInto(
    Shape3 shape,
    ReadOnlySpan<Plane> slabs,
    ulong z,
    Span<float> xx,
    Span<float> xy,
    Span<float> xz,
    Span<float> yy,
    Span<float> yz,
    Span<float> zz,
    PlaneBoundary boundary = PlaneBoundary.Zero,
    Span<byte> workspace = default,
    float cval = 0)
```

- `shape` — Logical depth, height and width in pixels, including planes outside this call.
- `slabs` — Consecutive full-XY slabs with global starting Z, including required neighbors.
- `z` — Zero-based global Z of the first output plane.
- `xx` — Writable XX component, one entry per symmetric matrix.
- `xy` — Writable XY component, one entry per symmetric matrix.
- `xz` — Writable XZ component, one entry per symmetric matrix.
- `yy` — Writable YY component, one entry per symmetric matrix.
- `yz` — Writable YZ component, one entry per symmetric matrix.
- `zz` — Writable ZZ component, one entry per symmetric matrix.
- `boundary` — How to extend the image at a physical XY edge.
- `workspace` — Eight-byte-aligned bytes from WindowWorkspaceBytes(slabs.Length). Omit only if the result is zero.
- `cval` — Finite sample for constant XY extension.

### `Native.HistogramInto`

Count the samples at each integer intensity, replacing all previous bin counts. Bin zero represents the minimum of the input type.

```csharp
public static void HistogramInto(ReadOnlySpan<byte> src, Span<ulong> bins)
```

<details><summary>Show 3 other overloads</summary>

```csharp
public static void HistogramInto(ReadOnlySpan<sbyte> src, Span<ulong> bins)
public static void HistogramInto(ReadOnlySpan<ushort> src, Span<ulong> bins)
public static void HistogramInto(ReadOnlySpan<short> src, Span<ulong> bins)
```

</details>

- `src` — Active input samples in logical order, excluding pool capacity.
- `bins` — One counter per representable input value, in increasing order.

### `Native.IntersectLineSurfaceInto`

Find transverse XYZ crossings of segments and triangular faces. Shared edges can yield repeated hits.

```csharp
public static IntersectionBatch IntersectLineSurfaceInto(
    ReadOnlySpan<Line3> a,
    ReadOnlySpan<Triangle> b,
    ulong firstPair,
    Span<Point3> dst)
```

- `a` — Left list of Line3 primitives.
- `b` — Right list of Triangle primitives in the same coordinates.
- `firstPair` — Zero initially, then NextPair for these inputs.
- `dst` — Nonempty disjoint result storage.

**Returns** Written prefix and next pair or null on completion.

### `Native.IntersectLinesInto`

Find XY crossings between two segment lists, skipping collinear pairs. Shared edges can yield repeated hits.

```csharp
public static IntersectionBatch IntersectLinesInto(
    ReadOnlySpan<Line2> a,
    ReadOnlySpan<Line2> b,
    ulong firstPair,
    Span<Point2> dst)
```

- `a` — Left list of Line2 primitives.
- `b` — Right list of Line2 primitives in the same coordinates.
- `firstPair` — Zero initially, then NextPair for these inputs.
- `dst` — Nonempty disjoint result storage.

**Returns** Written prefix and next pair or null on completion.

### `Native.IntersectSurfacesInto`

Find positive-length intersection segments of nonparallel triangular faces. Shared edges can yield repeated hits.

```csharp
public static IntersectionBatch IntersectSurfacesInto(
    ReadOnlySpan<Triangle> a,
    ReadOnlySpan<Triangle> b,
    ulong firstPair,
    Span<Line3> dst)
```

- `a` — Left list of Triangle primitives.
- `b` — Right list of Triangle primitives in the same coordinates.
- `firstPair` — Zero initially, then NextPair for these inputs.
- `dst` — Nonempty disjoint result storage.

**Returns** Written prefix and next pair or null on completion.

### `Native.JoinRgbInto`

Interleave three equal-length channel spans in RGB order.

```csharp
public static void JoinRgbInto(
    ReadOnlySpan<byte> r,
    ReadOnlySpan<byte> g,
    ReadOnlySpan<byte> b,
    Span<byte> packed)
```

- `r` — Red channel, one byte per pixel.
- `g` — Green channel, one byte per pixel.
- `b` — Blue channel, one byte per pixel.
- `packed` — Interleaved red, green and blue bytes, three per pixel.

### `Native.LabelInto`

Label foreground with four or eight neighbors and return the component count.

```csharp
public static int LabelInto(
    Shape2 shape,
    ReadOnlySpan<byte> src,
    int connectivity,
    Span<uint> parents,
    Span<uint> dst)
```

- `shape` — Image dimensions in YX order.
- `src` — Active input samples in row-major order, without pool padding.
- `connectivity` — Use 1 for four neighbors or 2 for eight.
- `parents` — Disjoint union table sized by LabelParentLength.
- `dst` — Disjoint writable result for the active samples.

### `Native.LabelParentLength`

Return the maximum number of parent entries needed to label a six-connected slab, including background.

```csharp
public static int LabelParentLength(Shape3 shape)
```

- `shape` — Dimensions of the piece being labeled, excluding neighboring pieces.

**Returns** Parent entries including background. Multiply by the label size for bytes.

Count parent entries including the background slot.

```csharp
public static int LabelParentLength(Shape2 shape)
```

- `shape` — Image dimensions in YX order.

### `Native.LaplacianInto`

Compute the sum of the two centered second derivatives.

```csharp
public static void LaplacianInto(
    Shape2 shape,
    ReadOnlySpan<float> src,
    Span<float> dst,
    PlaneBoundary boundary = PlaneBoundary.Zero,
    float cval = 0)
```

- `shape` — Image dimensions in YX order.
- `src` — Active input samples in row-major order, without pool padding.
- `dst` — Disjoint writable result for the active samples.
- `boundary` — Extension at physical image edges.
- `cval` — Exterior value for constant extension.

Compute the Laplacian by summing the three axial second derivatives. Apply the chosen boundary rule in XY and zero outside Z.

```csharp
public static void LaplacianInto(
    Shape3 shape,
    ReadOnlySpan<float> src,
    Span<float> dst,
    PlaneBoundary boundary = PlaneBoundary.Zero,
    float cval = 0)
```

- `shape` — Logical depth, height and width in pixels, including planes outside this call.
- `src` — Active input samples in logical order, excluding pool capacity.
- `dst` — Writable result, disjoint from the inputs and workspace.
- `boundary` — How to extend the image at a physical XY edge.
- `cval` — Finite sample for constant XY extension.

### `Native.LaplacianPlaneInto`

Compute the Laplacian on one XY plane by summing the three axial second differences. The default XY exterior is zero.

```csharp
public static void LaplacianPlaneInto(
    Shape3 shape,
    ulong z,
    ReadOnlySpan<Plane> smoothed,
    Span<float> dst)
```

- `shape` — Logical depth, height and width in pixels, including planes outside this call.
- `z` — Zero-based global Z of the first output plane.
- `smoothed` — Ordered smoothed XY planes including the required neighbors.
- `dst` — Writable result, disjoint from the inputs and workspace.

Compute the Laplacian on one XY plane by summing the three axial second differences. The default XY exterior is zero.

```csharp
public static void LaplacianPlaneInto(
    Shape3 shape,
    ulong z,
    ReadOnlySpan<Plane> smoothed,
    PlaneBoundary boundary,
    Span<float> dst,
    float cval = 0)
```

- `shape` — Logical depth, height and width in pixels, including planes outside this call.
- `z` — Zero-based global Z of the first output plane.
- `smoothed` — Ordered smoothed XY planes including the required neighbors.
- `boundary` — How to extend the image at a physical XY edge.
- `dst` — Writable result, disjoint from the inputs and workspace.
- `cval` — Finite sample for constant XY extension.

### `Native.LaplacianWindowInto`

Compute the sum of the two centered second derivatives. Read borrowed row strips.

```csharp
public static void LaplacianWindowInto(
    Shape2 shape,
    ReadOnlySpan<Plane> slabs,
    ulong y,
    Span<float> dst,
    PlaneBoundary boundary = PlaneBoundary.Zero,
    float cval = 0,
    Span<byte> workspace = default)
```

- `shape` — Image dimensions in YX order.
- `slabs` — Consecutive full-width strips including support rows. Each index is a global first row.
- `y` — Global first output row.
- `dst` — Disjoint writable result for the active samples.
- `boundary` — Extension at physical image edges.
- `cval` — Exterior value for constant extension.
- `workspace` — Descriptor storage sized by WindowWorkspaceBytes for the number of row strips.

Compute the Laplacian by summing the three axial second derivatives. Apply the chosen boundary rule in XY and zero outside Z. Supply full-XY slabs and descriptor workspace as needed.

```csharp
public static void LaplacianWindowInto(
    Shape3 shape,
    ReadOnlySpan<Plane> slabs,
    ulong z,
    Span<float> dst,
    PlaneBoundary boundary = PlaneBoundary.Zero,
    Span<byte> workspace = default,
    float cval = 0)
```

- `shape` — Logical depth, height and width in pixels, including planes outside this call.
- `slabs` — Consecutive full-XY slabs with global starting Z, including required neighbors.
- `z` — Zero-based global Z of the first output plane.
- `dst` — Writable result, disjoint from the inputs and workspace.
- `boundary` — How to extend the image at a physical XY edge.
- `workspace` — Eight-byte-aligned bytes from WindowWorkspaceBytes(slabs.Length). Omit only if the result is zero.
- `cval` — Finite sample for constant XY extension.

### `Native.Length`

Measure the physical distance between the endpoints of an XY segment.

```csharp
public static double Length(this Line2 line, Point2 spacing)
```

- `line` — Finite endpoints in pixel coordinates.
- `spacing` — Positive finite sample sizes in XY order.

Measure the physical distance between the endpoints of an XYZ segment.

```csharp
public static double Length(this Line3 line, Point3 spacing)
```

- `line` — Finite endpoints in voxel coordinates.
- `spacing` — Positive finite sample sizes in XYZ order.

Sum physical segment lengths without connecting separate parts of an XY curve.

```csharp
public static double Length(ReadOnlySpan<Line2> lines, Point2 spacing)
```

- `lines` — Active segment prefix. An empty span gives zero.
- `spacing` — Positive finite sample sizes in XY order.

Sum physical segment lengths without connecting separate parts of an XYZ curve.

```csharp
public static double Length(ReadOnlySpan<Line3> lines, Point3 spacing)
```

- `lines` — Active segment prefix. An empty span gives zero.
- `spacing` — Positive finite sample sizes in XYZ order.

### `Native.LogicInto`

Apply a bitwise operation or directional mask difference into a separate byte span.

```csharp
public static void LogicInto(Logic op, ReadOnlySpan<byte> a, ReadOnlySpan<byte> b, Span<byte> dst)
```

- `op` — Operation to apply in operand order.
- `a` — Left operand.
- `b` — Right operand.
- `dst` — Writable result, disjoint from the inputs and workspace.

### `Native.LogicPackedInto`

Combine packed masks of equal size. Difference selects a AND NOT b. Width counts pixels.

```csharp
public static void LogicPackedInto(
    Logic op,
    ReadOnlySpan<ulong> a,
    ReadOnlySpan<ulong> b,
    ulong width,
    Span<ulong> words)
```

- `op` — Operation to apply in operand order.
- `a` — Left packed operand.
- `b` — Right packed operand.
- `width` — Logical pixels per row, excluding padding.
- `words` — Native UInt64 rows with X increasing from the least significant bit. Each row uses ceil(width/64) words.

### `Native.MagnitudeInto`

Compute Euclidean lengths of XY vectors.

```csharp
public static void MagnitudeInto(ReadOnlySpan<float> x, ReadOnlySpan<float> y, Span<float> dst)
```

- `x` — X components in pixel order.
- `y` — Y components in pixel order.
- `dst` — Disjoint writable result for the active samples.

Compute Euclidean lengths of XYZ vectors from three independent spans.

```csharp
public static void MagnitudeInto(
    ReadOnlySpan<float> x,
    ReadOnlySpan<float> y,
    ReadOnlySpan<float> z,
    Span<float> output)
```

- `x` — X components, one per vector.
- `y` — Y components, one per vector.
- `z` — Z components, one per vector.
- `output` — Writable result for the active samples.

### `Native.MapRgbInto`

Transform packed RGB triples with three consecutive 256-entry channel tables.

```csharp
public static void MapRgbInto(ReadOnlySpan<byte> packed, ReadOnlySpan<byte> table, Span<byte> output)
```

- `packed` — Interleaved red, green and blue bytes, three per pixel.
- `table` — Three consecutive 256-entry lookup tables, red first.
- `output` — Writable result for the active samples.

### `Native.MarchingTetrahedraPaddedPlaneInto`

Reproduce zero-padded extraction with the original winding and midpoint rule. Each cell is split into six tetrahedra. Supply at most one empty plane, at a physical Z face. Discard this batch if a nonfinite sample is encountered.

```csharp
public static MeshBatch MarchingTetrahedraPaddedPlaneInto<T>(
    Shape2 shape,
    ReadOnlySpan<T> lower,
    ReadOnlySpan<T> upper,
    Point3 lowerOrigin,
    Point3 upperOrigin,
    double iso,
    ulong firstCell,
    Span<Triangle> dst) where T : unmanaged
```

- `T` — Signed or unsigned 8, 16 or 32-bit integer, Single or Double.

- `shape` — Height and width of each plane, with X contiguous.
- `lower` — Lower plane, or empty for the exterior before the first plane.
- `upper` — Upper plane, or empty for the exterior after the last plane.
- `lowerOrigin` — Integral global XYZ coordinates of the lower plane's first sample, even for an exterior plane.
- `upperOrigin` — Integral global XYZ coordinates of the upper plane's first sample, including exterior planes.
- `iso` — Finite level. Samples at or above this value are inside.
- `firstCell` — Zero initially. Supply the returned NextCell to resume on the same pair.
- `dst` — Caller-owned buffer of at least 12 triangles. Keep it separate from both inputs.

**Returns** Written prefix length and a continuation if any cells remain.

### `Native.MarchingTetrahedraPlaneInto`

Extract an open isosurface from two adjacent planes without exterior samples. Discard this batch if a nonfinite sample is encountered.

```csharp
public static MeshBatch MarchingTetrahedraPlaneInto<T>(
    Shape2 shape,
    ReadOnlySpan<T> lower,
    ReadOnlySpan<T> upper,
    Point3 origin,
    double iso,
    ulong firstCell,
    Span<Triangle> dst) where T : unmanaged
```

- `T` — 8–32 bit integers, Single or Double.

- `shape` — Height and width of each contiguous plane.
- `lower` — Active samples of the lower plane.
- `upper` — Active samples of the next plane at Z + 1.
- `origin` — Global integral XYZ location of the first lower sample.
- `iso` — Finite level. Values at or above it are inside.
- `firstCell` — Zero initially, then NextCell for this pair.
- `dst` — Caller-owned storage for at least 12 triangles, disjoint from both planes.

**Returns** Written prefix length and a continuation if any cells remain.

### `Native.MaximumInto`

Compute the maximum over a reflected 3×3 neighborhood.

```csharp
public static void MaximumInto<T>(Shape2 shape, ReadOnlySpan<T> src, Span<T> dst) where T : unmanaged
```

- `shape` — Image dimensions in YX order.
- `src` — Active input samples in row-major order, without pool padding.
- `dst` — Disjoint writable result for the active samples.

Write the reflected 3×3×3 maximum of a dense ZYX volume.

```csharp
public static void MaximumInto(Shape3 shape, ReadOnlySpan<byte> src, Span<byte> dst)
```

<details><summary>Show 9 other overloads</summary>

```csharp
public static void MaximumInto(Shape3 shape, ReadOnlySpan<sbyte> src, Span<sbyte> dst)
public static void MaximumInto(Shape3 shape, ReadOnlySpan<ushort> src, Span<ushort> dst)
public static void MaximumInto(Shape3 shape, ReadOnlySpan<short> src, Span<short> dst)
public static void MaximumInto(Shape3 shape, ReadOnlySpan<uint> src, Span<uint> dst)
public static void MaximumInto(Shape3 shape, ReadOnlySpan<int> src, Span<int> dst)
public static void MaximumInto(Shape3 shape, ReadOnlySpan<float> src, Span<float> dst)
public static void MaximumInto(Shape3 shape, ReadOnlySpan<double> src, Span<double> dst)
public static void MaximumInto(Shape3 shape, ReadOnlySpan<ulong> src, Span<ulong> dst)
public static void MaximumInto(Shape3 shape, ReadOnlySpan<long> src, Span<long> dst)
```

</details>

- `shape` — Logical depth, height and width. X varies fastest.
- `src` — Active input samples in logical order, excluding pool capacity.
- `dst` — Writable result, disjoint from the inputs and workspace.

### `Native.MaximumPlaneInto`

Write a radius-one UInt16 maximum from borrowed planes at the requested global Z.

```csharp
public static void MaximumPlaneInto(
    ulong depth,
    ulong height,
    ulong width,
    ulong z,
    ReadOnlySpan<Plane> planes,
    Span<ushort> output)
```

- `depth` — Depth of the logical stack.
- `height` — Rows per plane.
- `width` — Samples per row.
- `z` — Zero-based output plane within the full stack.
- `planes` — Consecutive planes from z − 1 through z + 1, clipped at physical boundaries.
- `output` — Exclusive destination of height times width samples.

- `T:System.ArgumentException` — The window, buffer sizes or separation are invalid.

Write a reflected 3×3×3 maximum from the clipped planes around global Z.

```csharp
public static void MaximumPlaneInto(
    ulong depth,
    ulong height,
    ulong width,
    ulong z,
    ReadOnlySpan<Plane> planes,
    Span<long> output)
public static void MaximumPlaneInto(
    ulong depth,
    ulong height,
    ulong width,
    ulong z,
    ReadOnlySpan<Plane> planes,
    Span<ulong> output)
```

- `depth` — Number of XY planes in the complete stack.
- `height` — Number of rows per plane.
- `width` — Logical pixels per row, excluding padding.
- `z` — Zero-based global Z of the first output plane.
- `planes` — Ordered borrowed XY planes covering the clipped input range. Each Z is global.
- `output` — Writable result for the active samples.

### `Native.MaximumWindowInto`

Find the largest value in each 3×3×3 neighborhood of the requested planes, reflecting at the physical image edges.

```csharp
public static void MaximumWindowInto<T>(
    Shape3 shape,
    ReadOnlySpan<Plane> slabs,
    ulong z,
    Span<T> dst,
    Span<byte> workspace = default) where T : unmanaged
```

- `shape` — Logical depth, height and width in pixels, including planes outside this call.
- `slabs` — Consecutive full-XY slabs with global starting Z, including required neighbors.
- `z` — Zero-based global Z of the first output plane.
- `dst` — Writable result, disjoint from the inputs and workspace.
- `workspace` — Eight-byte-aligned bytes from WindowWorkspaceBytes(slabs.Length). Omit only if the result is zero.

### `Native.MedianInto`

Select the exact neighborhood median, ignoring singleton axes.

```csharp
public static void MedianInto<T>(
    Shape2 shape,
    ReadOnlySpan<T> src,
    uint radius,
    Span<T> dst,
    Span<T> scratch,
    Boundary boundary = Boundary.Zero,
    T cval = default) where T : unmanaged
```

- `shape` — Image dimensions in YX order.
- `src` — Active input samples in row-major order, without pool padding.
- `radius` — Support radius in pixels.
- `dst` — Disjoint writable result for the active samples.
- `scratch` — Use MedianPreferredScratchLength for this shape and radius.
- `boundary` — Extension at physical image edges.
- `cval` — Exterior value for constant extension.

Replace each voxel with its neighborhood median using the selected boundary rule. Supply at least (2r+1)^k scratch elements for k nonsingleton axes. See MedianPreferredScratchLength for optional integer workspace.

```csharp
public static void MedianInto(
    Shape3 shape,
    ReadOnlySpan<byte> src,
    uint radius,
    Span<byte> dst,
    Span<byte> scratch,
    Boundary boundary = Boundary.Zero,
    byte cval = 0)
```

<details><summary>Show 9 other overloads</summary>

```csharp
public static void MedianInto(
    Shape3 shape,
    ReadOnlySpan<sbyte> src,
    uint radius,
    Span<sbyte> dst,
    Span<sbyte> scratch,
    Boundary boundary = Boundary.Zero,
    sbyte cval = 0)
public static void MedianInto(
    Shape3 shape,
    ReadOnlySpan<ushort> src,
    uint radius,
    Span<ushort> dst,
    Span<ushort> scratch,
    Boundary boundary = Boundary.Zero,
    ushort cval = 0)
public static void MedianInto(
    Shape3 shape,
    ReadOnlySpan<short> src,
    uint radius,
    Span<short> dst,
    Span<short> scratch,
    Boundary boundary = Boundary.Zero,
    short cval = 0)
public static void MedianInto(
    Shape3 shape,
    ReadOnlySpan<uint> src,
    uint radius,
    Span<uint> dst,
    Span<uint> scratch,
    Boundary boundary = Boundary.Zero,
    uint cval = 0)
public static void MedianInto(
    Shape3 shape,
    ReadOnlySpan<int> src,
    uint radius,
    Span<int> dst,
    Span<int> scratch,
    Boundary boundary = Boundary.Zero,
    int cval = 0)
public static void MedianInto(
    Shape3 shape,
    ReadOnlySpan<float> src,
    uint radius,
    Span<float> dst,
    Span<float> scratch,
    Boundary boundary = Boundary.Zero,
    float cval = 0)
public static void MedianInto(
    Shape3 shape,
    ReadOnlySpan<double> src,
    uint radius,
    Span<double> dst,
    Span<double> scratch,
    Boundary boundary = Boundary.Zero,
    double cval = 0)
public static void MedianInto(
    Shape3 shape,
    ReadOnlySpan<ulong> src,
    uint radius,
    Span<ulong> dst,
    Span<ulong> scratch,
    Boundary boundary = Boundary.Zero,
    ulong cval = 0)
public static void MedianInto(
    Shape3 shape,
    ReadOnlySpan<long> src,
    uint radius,
    Span<long> dst,
    Span<long> scratch,
    Boundary boundary = Boundary.Zero,
    long cval = 0)
```

</details>

- `shape` — Logical depth, height and width. X varies fastest.
- `src` — Active input samples in logical order, excluding pool capacity.
- `radius` — Nonnegative support on either side of the center on each active axis.
- `dst` — Writable result, disjoint from the inputs and workspace.
- `scratch` — At least (2 × radius + 1)^k elements, where k excludes singleton dimensions.
- `boundary` — Physical edge rule. Defaults to zero. Periodic wraps to the opposite edge.
- `cval` — Exterior sample for Boundary.Constant. Other rules ignore it.

### `Native.MedianPlaneInto`

Compute the neighborhood median for one XY plane using zero beyond the volume. Use MedianRequirementsFor for the minimum or MedianPreferredScratchLength for faster integer paths.

```csharp
public static void MedianPlaneInto(
    Shape3 shape,
    ulong z,
    ReadOnlySpan<Plane> src,
    uint radius,
    Span<byte> dst,
    Span<byte> scratch)
public static void MedianPlaneInto(
    Shape3 shape,
    ulong z,
    ReadOnlySpan<Plane> src,
    uint radius,
    Span<ushort> dst,
    Span<ushort> scratch)
```

- `shape` — Logical depth, height and width in pixels, including planes outside this call.
- `z` — Zero-based global Z of the first output plane.
- `src` — Ordered borrowed XY planes covering the clipped input range. Each Z is global.
- `radius` — Support in samples on either side of the center.
- `dst` — Writable result, disjoint from the inputs and workspace.
- `scratch` — Typed selection buffer. Use MedianRequirementsFor for the minimum or MedianPreferredScratchLength for the fast path.

Compute the neighborhood median for one XY plane using zero beyond the volume. Use MedianRequirementsFor for the minimum or MedianPreferredScratchLength for faster integer paths.

```csharp
public static void MedianPlaneInto(
    Shape3 shape,
    ulong z,
    ReadOnlySpan<Plane> src,
    uint radius,
    Span<byte> dst,
    Span<byte> scratch,
    Span<byte> planeWorkspace)
public static void MedianPlaneInto(
    Shape3 shape,
    ulong z,
    ReadOnlySpan<Plane> src,
    uint radius,
    Span<ushort> dst,
    Span<ushort> scratch,
    Span<byte> planeWorkspace)
```

- `shape` — Logical depth, height and width in pixels, including planes outside this call.
- `z` — Zero-based global Z of the first output plane.
- `src` — Ordered borrowed XY planes covering the clipped input range. Each Z is global.
- `radius` — Support in samples on either side of the center.
- `dst` — Writable result, disjoint from the inputs and workspace.
- `scratch` — Typed selection buffer. Use MedianRequirementsFor for the minimum or MedianPreferredScratchLength for the fast path.
- `planeWorkspace` — Aligned bytes from PlaneWorkspaceBytes for the descriptor count. Omit only when the query returns zero.

Compute the neighborhood median for one XY plane using zero beyond the volume. Size inputs and typed scratch with MedianRequirementsFor.

```csharp
public static void MedianPlaneInto(
    Shape3 shape,
    ulong z,
    ReadOnlySpan<Plane> src,
    uint radius,
    Span<int> dst,
    Span<int> scratch)
```

<details><summary>Show 3 other overloads</summary>

```csharp
public static void MedianPlaneInto(
    Shape3 shape,
    ulong z,
    ReadOnlySpan<Plane> src,
    uint radius,
    Span<float> dst,
    Span<float> scratch)
public static void MedianPlaneInto(
    Shape3 shape,
    ulong z,
    ReadOnlySpan<Plane> src,
    uint radius,
    Span<long> dst,
    Span<long> scratch)
public static void MedianPlaneInto(
    Shape3 shape,
    ulong z,
    ReadOnlySpan<Plane> src,
    uint radius,
    Span<ulong> dst,
    Span<ulong> scratch)
```

</details>

- `shape` — Logical depth, height and width in pixels, including planes outside this call.
- `z` — Zero-based global Z of the first output plane.
- `src` — Ordered borrowed XY planes covering the clipped input range. Each Z is global.
- `radius` — Support in samples on either side of the center.
- `dst` — Writable result, disjoint from the inputs and workspace.
- `scratch` — Typed selection buffer. Use MedianRequirementsFor for the minimum or MedianPreferredScratchLength for the fast path.

Compute the neighborhood median for one XY plane using zero beyond the volume. Size inputs and typed scratch with MedianRequirementsFor.

```csharp
public static void MedianPlaneInto(
    Shape3 shape,
    ulong z,
    ReadOnlySpan<Plane> src,
    uint radius,
    Span<int> dst,
    Span<int> scratch,
    Span<byte> planeWorkspace)
```

<details><summary>Show 3 other overloads</summary>

```csharp
public static void MedianPlaneInto(
    Shape3 shape,
    ulong z,
    ReadOnlySpan<Plane> src,
    uint radius,
    Span<float> dst,
    Span<float> scratch,
    Span<byte> planeWorkspace)
public static void MedianPlaneInto(
    Shape3 shape,
    ulong z,
    ReadOnlySpan<Plane> src,
    uint radius,
    Span<long> dst,
    Span<long> scratch,
    Span<byte> planeWorkspace)
public static void MedianPlaneInto(
    Shape3 shape,
    ulong z,
    ReadOnlySpan<Plane> src,
    uint radius,
    Span<ulong> dst,
    Span<ulong> scratch,
    Span<byte> planeWorkspace)
```

</details>

- `shape` — Logical depth, height and width in pixels, including planes outside this call.
- `z` — Zero-based global Z of the first output plane.
- `src` — Ordered borrowed XY planes covering the clipped input range. Each Z is global.
- `radius` — Support in samples on either side of the center.
- `dst` — Writable result, disjoint from the inputs and workspace.
- `scratch` — Typed selection buffer. Use MedianRequirementsFor for the minimum or MedianPreferredScratchLength for the fast path.
- `planeWorkspace` — Aligned bytes from PlaneWorkspaceBytes for the descriptor count. Omit only when the query returns zero.

### `Native.MedianPreferredScratchLength`

Get the preferred scratch length for MedianPlaneInto or MedianInto.

```csharp
public static int MedianPreferredScratchLength<T>(Shape3 shape, uint radius) where T : unmanaged
```

For byte or ushort with three active axes, radius one uses the minimum 27 elements. Radii two and three use rolling histograms when this preferred length is supplied. The entire preferred prefix may change. Pass only the minimum from MedianRequirementsFor to preserve the rest of a rental. Results are identical. Scratch needs no clearing.

- `T` — Input sample type.

- `shape` — Global depth, height and width, even for one output plane.
- `radius` — Half-width on each axis longer than one.

**Returns** Elements of T per concurrent call.

Count samples for the preferred planar median workspace.

```csharp
public static int MedianPreferredScratchLength<T>(Shape2 shape, uint radius) where T : unmanaged
```

- `shape` — Image dimensions in YX order.
- `radius` — Support radius in pixels.

### `Native.MedianRequirements`

Get a conservative median window and cube scratch count when XY dimensions are unknown.

```csharp
public static (ulong First, int Count, int ScratchLength) MedianRequirements(
    ulong depth,
    ulong z,
    uint radius)
```

- `depth` — Number of XY planes in the complete stack.
- `z` — Zero-based global Z of the first output plane.
- `radius` — Support in samples on either side of the center.

### `Native.MedianRequirementsFor`

Get the first global plane, plane count and minimum scratch elements for a median, skipping singleton axes.

```csharp
public static (ulong First, int Count, int ScratchLength) MedianRequirementsFor(
    Shape3 shape,
    ulong z,
    uint radius)
```

- `shape` — Logical depth, height and width in pixels, including planes outside this call.
- `z` — Zero-based global Z of the first output plane.
- `radius` — Support in samples on either side of the center.

### `Native.MedianWindowInto`

Filter the requested planes by the neighborhood median, skipping axes of length one in the full volume. Supply typed scratch and optional descriptor bytes.

```csharp
public static void MedianWindowInto<T>(
    Shape3 shape,
    ReadOnlySpan<Plane> slabs,
    ulong z,
    uint radius,
    Span<T> dst,
    Span<T> scratch,
    Boundary boundary = Boundary.Zero,
    Span<byte> workspace = default,
    T cval = default) where T : unmanaged
```

- `shape` — Logical depth, height and width in pixels, including planes outside this call.
- `slabs` — Consecutive full-XY slabs with global starting Z, including required neighbors.
- `z` — Zero-based global Z of the first output plane.
- `radius` — Support in samples on either side of the center.
- `dst` — Writable result, disjoint from the inputs and workspace.
- `scratch` — Typed selection buffer. Use MedianRequirementsFor for the minimum or MedianPreferredScratchLength for the fast path.
- `boundary` — Physical edge rule. Supply all Z planes when periodic support crosses an end.
- `workspace` — Eight-byte-aligned bytes from WindowWorkspaceBytes(slabs.Length). Omit only if the result is zero.
- `cval` — Exterior sample for constant extension.

### `Native.Merge`

Combine two partial statistics in logical order.

```csharp
public static Statistics Merge(Statistics earlier, Statistics later)
```

- `earlier` — Statistics for the earlier region.
- `later` — Statistics for the following region.

### `Native.MergeCounts`

Add partial bin counts into counts. Discard the accumulator after overflow.

```csharp
public static void MergeCounts(Span<ulong> counts, ReadOnlySpan<ulong> partial)
```

- `counts` — Running histogram, updated in place. Discard after overflow.
- `partial` — Counts of the next region in matching bins.

### `Native.MergeLabelFaces`

Join corresponding foreground pixels on adjacent compact faces. Offsets count preceding objects. Pass the active parent prefix through the right piece, including background. Zero only newly appended slots.

```csharp
public static void MergeLabelFaces(
    ReadOnlySpan<uint> left,
    int leftOffset,
    ReadOnlySpan<uint> right,
    int rightOffset,
    Span<uint> parents)
public static void MergeLabelFaces(
    ReadOnlySpan<ulong> left,
    int leftOffset,
    ReadOnlySpan<ulong> right,
    int rightOffset,
    Span<ulong> parents)
```

- `left` — Compact labels on the earlier piece’s boundary.
- `leftOffset` — Base added to nonzero left labels.
- `right` — Corresponding labels on the adjacent piece’s boundary.
- `rightOffset` — Base added to nonzero right labels.
- `parents` — Mutable union-find table, including entry zero for background.

### `Native.MinimumInto`

Compute the minimum over a reflected 3×3 neighborhood.

```csharp
public static void MinimumInto<T>(Shape2 shape, ReadOnlySpan<T> src, Span<T> dst) where T : unmanaged
```

- `shape` — Image dimensions in YX order.
- `src` — Active input samples in row-major order, without pool padding.
- `dst` — Disjoint writable result for the active samples.

Write the reflected 3×3×3 minimum of a dense ZYX volume.

```csharp
public static void MinimumInto(Shape3 shape, ReadOnlySpan<byte> src, Span<byte> dst)
```

<details><summary>Show 9 other overloads</summary>

```csharp
public static void MinimumInto(Shape3 shape, ReadOnlySpan<sbyte> src, Span<sbyte> dst)
public static void MinimumInto(Shape3 shape, ReadOnlySpan<ushort> src, Span<ushort> dst)
public static void MinimumInto(Shape3 shape, ReadOnlySpan<short> src, Span<short> dst)
public static void MinimumInto(Shape3 shape, ReadOnlySpan<uint> src, Span<uint> dst)
public static void MinimumInto(Shape3 shape, ReadOnlySpan<int> src, Span<int> dst)
public static void MinimumInto(Shape3 shape, ReadOnlySpan<float> src, Span<float> dst)
public static void MinimumInto(Shape3 shape, ReadOnlySpan<double> src, Span<double> dst)
public static void MinimumInto(Shape3 shape, ReadOnlySpan<ulong> src, Span<ulong> dst)
public static void MinimumInto(Shape3 shape, ReadOnlySpan<long> src, Span<long> dst)
```

</details>

- `shape` — Logical depth, height and width. X varies fastest.
- `src` — Active input samples in logical order, excluding pool capacity.
- `dst` — Writable result, disjoint from the inputs and workspace.

### `Native.MinimumPlaneInto`

Write a reflected 3×3×3 minimum from the clipped planes around global Z.

```csharp
public static void MinimumPlaneInto(
    ulong depth,
    ulong height,
    ulong width,
    ulong z,
    ReadOnlySpan<Plane> planes,
    Span<long> output)
public static void MinimumPlaneInto(
    ulong depth,
    ulong height,
    ulong width,
    ulong z,
    ReadOnlySpan<Plane> planes,
    Span<ulong> output)
```

- `depth` — Number of XY planes in the complete stack.
- `height` — Number of rows per plane.
- `width` — Logical pixels per row, excluding padding.
- `z` — Zero-based global Z of the first output plane.
- `planes` — Ordered borrowed XY planes covering the clipped input range. Each Z is global.
- `output` — Writable result for the active samples.

### `Native.MinimumWindowInto`

Find the smallest value in each 3×3×3 neighborhood of the requested planes, reflecting at the physical image edges.

```csharp
public static void MinimumWindowInto<T>(
    Shape3 shape,
    ReadOnlySpan<Plane> slabs,
    ulong z,
    Span<T> dst,
    Span<byte> workspace = default) where T : unmanaged
```

- `shape` — Logical depth, height and width in pixels, including planes outside this call.
- `slabs` — Consecutive full-XY slabs with global starting Z, including required neighbors.
- `z` — Zero-based global Z of the first output plane.
- `dst` — Writable result, disjoint from the inputs and workspace.
- `workspace` — Eight-byte-aligned bytes from WindowWorkspaceBytes(slabs.Length). Omit only if the result is zero.

### `Native.MomentsThreshold`

Find an intensity threshold that preserves the first three raw moments of the histogram.

```csharp
public static double MomentsThreshold(HistogramView histogram)
```

- `histogram` — Bin coordinates and nonnegative populations. Include empty bins in coordinate order.

**Returns** Threshold in bin coordinate units. A single occupied bin returns its coordinate.

### `Native.NeighborhoodInto`

Apply a rank or morphological filter using the listed offsets around each pixel.

```csharp
public static void NeighborhoodInto<T>(
    Shape2 shape,
    ReadOnlySpan<T> src,
    NeighborhoodOp operation,
    ReadOnlySpan<int> offsets,
    Span<T> scratch,
    Span<T> dst,
    Boundary boundary = Boundary.Zero,
    double cval = 0) where T : unmanaged
```

- `shape` — Image dimensions in YX order.
- `src` — Active input samples in row-major order, without pool padding.
- `operation` — Neighborhood statistic or morphological operation.
- `offsets` — Flattened list of signed row and column offsets, one pair per sample.
- `scratch` — Disjoint samples counted by NeighborhoodWorkspaceLength.
- `dst` — Disjoint writable result for the active samples.
- `boundary` — Extension at physical image edges.
- `cval` — Exterior value for constant extension.

### `Native.NeighborhoodWorkspaceLength`

Count scratch samples for an explicit list of pixel offsets.

```csharp
public static int NeighborhoodWorkspaceLength<T>(
    Shape2 shape,
    NeighborhoodOp operation,
    ReadOnlySpan<int> offsets,
    Boundary boundary = Boundary.Zero,
    double cval = 0) where T : unmanaged
```

- `shape` — Image dimensions in YX order.
- `operation` — Neighborhood statistic or morphological operation.
- `offsets` — Flattened list of signed row and column offsets, one pair per sample.
- `boundary` — Extension at physical image edges.
- `cval` — Exterior value for constant extension.

### `Native.NotInto`

Write 1 where the input byte is zero and 0 elsewhere.

```csharp
public static void NotInto(ReadOnlySpan<byte> src, Span<byte> dst)
```

- `src` — Active input samples in logical order, excluding pool capacity.
- `dst` — Writable result, disjoint from the inputs and workspace.

### `Native.NotPackedInto`

Complement each logical pixel, leaving high padding bits zero. Width counts pixels.

```csharp
public static void NotPackedInto(ReadOnlySpan<ulong> src, ulong width, Span<ulong> words)
```

- `src` — Packed rows of native UInt64 words with unused high bits cleared.
- `width` — Logical pixels per row, excluding padding.
- `words` — Native UInt64 rows with X increasing from the least significant bit. Each row uses ceil(width/64) words.

### `Native.OtsuThreshold`

Find Otsu’s intensity threshold at the midpoint of the first split that maximizes between-class variance.

```csharp
public static double OtsuThreshold(HistogramView histogram)
```

- `histogram` — Bin coordinates and nonnegative populations. Include empty bins in coordinate order.

**Returns** Midpoint between adjacent occupied coordinates, or the only occupied coordinate.

```csharp
ulong[] counts = { 3, 0, 3 };
var histogram = HistogramView.Integer(-1, counts);
double level = Native.OtsuThreshold(histogram); // 0
double median = Native.Quantile(histogram, 0.5); // -1
```

### `Native.OuterProduct3Into`

Write the six symmetric products of existing XYZ gradient components.

```csharp
public static void OuterProduct3Into(
    ReadOnlySpan<float> gx,
    ReadOnlySpan<float> gy,
    ReadOnlySpan<float> gz,
    Span<float> xx,
    Span<float> xy,
    Span<float> xz,
    Span<float> yy,
    Span<float> yz,
    Span<float> zz)
```

- `gx` — Gradient along X, one value per pixel.
- `gy` — Gradient along Y, one value per pixel.
- `gz` — Gradient along Z, one value per pixel.
- `xx` — Writable XX component, one entry per symmetric matrix.
- `xy` — Writable XY component, one entry per symmetric matrix.
- `xz` — Writable XZ component, one entry per symmetric matrix.
- `yy` — Writable YY component, one entry per symmetric matrix.
- `yz` — Writable YZ component, one entry per symmetric matrix.
- `zz` — Writable ZZ component, one entry per symmetric matrix.

### `Native.PackMaskInto`

Pack whole rows of 0/1 bytes. Width counts pixels. Each row starts at bit zero and uses ceil(width/64) words. Reject other byte values.

```csharp
public static void PackMaskInto(ReadOnlySpan<byte> mask, ulong width, Span<ulong> words)
```

- `mask` — Active mask bytes, one per pixel.
- `width` — Logical pixels per row, excluding padding.
- `words` — Native UInt64 rows with X increasing from the least significant bit. Each row uses ceil(width/64) words.

### `Native.PackedZonohedralInto`

Apply a directional binary filter to a complete packed ZYX volume. Shape counts pixels. Pass one disjoint packed scratch volume for positive radii and empty scratch for radius zero. For streams use BinaryPass.ApplyPackedInto.

```csharp
public static void PackedZonohedralInto(
    Shape3 shape,
    BinaryFilter filter,
    uint radius,
    ReadOnlySpan<ulong> src,
    Span<ulong> output,
    Span<ulong> scratch)
```

- `shape` — Logical depth, height and width in pixels, including planes outside this call.
- `filter` — Binary operation to perform in the specified pass order.
- `radius` — Support in samples on either side of the center.
- `src` — Packed rows of native UInt64 words with unused high bits cleared.
- `output` — Writable result for the active samples.
- `scratch` — Reusable typed storage, disjoint from both image spans.

Apply the directional disk approximation directly to packed YX rows.

```csharp
public static void PackedZonohedralInto(
    Shape2 shape,
    BinaryFilter filter,
    uint radius,
    ReadOnlySpan<ulong> src,
    Span<ulong> output,
    Span<ulong> scratch)
```

- `shape` — Image dimensions in YX order.
- `filter` — Dilation, erosion, opening or closing.
- `radius` — Support radius in pixels.
- `src` — UInt64 rows with low bits first and high padding cleared.
- `output` — Packed result with the same layout.
- `scratch` — Empty for radius zero. Otherwise the same length as the input.

### `Native.PlanGaussianAxis`

Prepare an odd Gaussian kernel for one axis. Zero sigma gives an identity pass.

```csharp
public static GaussianPass PlanGaussianAxis(double sigma, uint? windowSize = null)
```

- `sigma` — Gaussian standard deviation in sample units.
- `windowSize` — Optional odd kernel width in samples, including the center.

### `Native.PlanKeypointGaussian`

Prepare the Gaussian smoothing pass for keypoint detection at a positive scale with radius ceil(3 sigma). Include additional support for selection.

```csharp
public static GaussianPass PlanKeypointGaussian(double sigma)
```

- `sigma` — Gaussian standard deviation in sample units.

### `Native.PlanTensorKeypoints`

Prepare the initial and integration smoothing passes for structure tensor keypoints before retaining source planes.

```csharp
public static TensorKeypointPlan PlanTensorKeypoints(double sigma, double rho)
```

- `sigma` — Gaussian standard deviation in sample units.
- `rho` — Gaussian integration scale for gradient products in sample units.

### `Native.PlaneWorkspaceBytes`

Get caller workspace bytes for a plane descriptor table beyond the small-window stack limit.

```csharp
public static int PlaneWorkspaceBytes(int planeCount)
```

- `planeCount` — Number of independent plane descriptors.

### `Native.PrepareEqualization`

Prepare a histogram for repeated equalization by writing counts.Length + 1 cumulative counts and resetting one occurrence rank per bin.

```csharp
public static void PrepareEqualization(ReadOnlySpan<ulong> counts, Span<ulong> prefix, Span<ulong> rank)
```

- `counts` — Population of each histogram bin in coordinate order.
- `prefix` — Output of length counts.Length + 1, starting at zero.
- `rank` — One output per bin, reset to zero.

### `Native.Project2Into`

Project each XY vector onto two fixed rows.

```csharp
public static void Project2Into(
    ReadOnlySpan<float> x,
    ReadOnlySpan<float> y,
    ReadOnlySpan<float> basis,
    Span<float> dx,
    Span<float> dy)
```

- `x` — X components in pixel order.
- `y` — Y components in pixel order.
- `basis` — Four row-major projection coefficients.
- `dx` — Writable X component.
- `dy` — Writable Y component.

### `Native.Project3Into`

Multiply each XYZ vector by the supplied row-major basis into three component spans.

```csharp
public static void Project3Into(
    ReadOnlySpan<float> x,
    ReadOnlySpan<float> y,
    ReadOnlySpan<float> z,
    ReadOnlySpan<float> rows,
    Span<float> a,
    Span<float> b,
    Span<float> c)
```

- `x` — X components, one per vector.
- `y` — Y components, one per vector.
- `z` — Z components, one per vector.
- `rows` — Nine basis coefficients in row-major XYZ order.
- `a` — Projection on basis row 1, one output per vector.
- `b` — Projection on basis row 2, one output per vector.
- `c` — Projection on basis row 3, one output per vector.

### `Native.Quantile`

Find the histogram quantile by returning the first occupied coordinate whose cumulative count reaches max(1, ceil(q × total)). For q = 0.5 this selects the lower median.

```csharp
public static double Quantile(HistogramView histogram, double q)
```

- `histogram` — Bin coordinates and nonnegative populations. Include empty bins in coordinate order.
- `q` — Fraction from zero to one. One half selects the lower median.

**Returns** An occupied coordinate. Zero and one select the lowest and highest occupied bins.

### `Native.RangeInto`

Write a byte mask for the inclusive interval from lo to hi.

```csharp
public static void RangeInto(ReadOnlySpan<float> src, float lo, float hi, Span<byte> dst)
```

- `src` — Active input samples in logical order, excluding pool capacity.
- `lo` — Lower intensity bound.
- `hi` — Upper intensity bound.
- `dst` — Writable result, disjoint from the inputs and workspace.

### `Native.RectangleInto`

Apply an anchored rectangular minimum, maximum, dilation or compound morphological filter.

```csharp
public static void RectangleInto<T>(
    Shape2 shape,
    ReadOnlySpan<T> src,
    NeighborhoodOp operation,
    Shape2 size,
    uint anchorY,
    uint anchorX,
    Span<T> scratch,
    Span<T> dst,
    Boundary boundary = Boundary.Zero,
    double cval = 0) where T : unmanaged
```

- `shape` — Image dimensions in YX order.
- `src` — Active input samples in row-major order, without pool padding.
- `operation` — Neighborhood statistic or morphological operation.
- `size` — Rectangle height and width.
- `anchorY` — Zero-based row of the anchor inside the rectangle.
- `anchorX` — Zero-based column of the anchor inside the rectangle.
- `scratch` — Six times the longer side in samples.
- `dst` — Disjoint writable result for the active samples.
- `boundary` — Extension at physical image edges.
- `cval` — Exterior value for constant extension.

### `Native.RemapLabels`

Remap nonzero labels in place through map[offset + label]. Use zero offset for local compaction. Discard output after an invalid index.

```csharp
public static void RemapLabels(Span<uint> labels, ReadOnlySpan<uint> map, int offset)
public static void RemapLabels(Span<ulong> labels, ReadOnlySpan<ulong> map, int offset)
```

- `labels` — Compact labels to update in place. Zero remains background.
- `map` — Final label lookup including the background entry.
- `offset` — Base added to each nonzero label before lookup.

### `Native.Resample2DInto`

Resample one XY plane at the requested spacing with nearest or linear interpolation.

```csharp
public static void Resample2DInto(
    Shape2 input,
    Shape2 output,
    double sx,
    double sy,
    Interpolation mode,
    ReadOnlySpan<byte> src,
    Span<byte> dst)
```

<details><summary>Show 7 other overloads</summary>

```csharp
public static void Resample2DInto(
    Shape2 input,
    Shape2 output,
    double sx,
    double sy,
    Interpolation mode,
    ReadOnlySpan<sbyte> src,
    Span<sbyte> dst)
public static void Resample2DInto(
    Shape2 input,
    Shape2 output,
    double sx,
    double sy,
    Interpolation mode,
    ReadOnlySpan<ushort> src,
    Span<ushort> dst)
public static void Resample2DInto(
    Shape2 input,
    Shape2 output,
    double sx,
    double sy,
    Interpolation mode,
    ReadOnlySpan<short> src,
    Span<short> dst)
public static void Resample2DInto(
    Shape2 input,
    Shape2 output,
    double sx,
    double sy,
    Interpolation mode,
    ReadOnlySpan<uint> src,
    Span<uint> dst)
public static void Resample2DInto(
    Shape2 input,
    Shape2 output,
    double sx,
    double sy,
    Interpolation mode,
    ReadOnlySpan<int> src,
    Span<int> dst)
public static void Resample2DInto(
    Shape2 input,
    Shape2 output,
    double sx,
    double sy,
    Interpolation mode,
    ReadOnlySpan<float> src,
    Span<float> dst)
public static void Resample2DInto(
    Shape2 input,
    Shape2 output,
    double sx,
    double sy,
    Interpolation mode,
    ReadOnlySpan<double> src,
    Span<double> dst)
```

</details>

- `input` — Source plane dimensions in rows and columns.
- `output` — Destination dimensions. Supply exactly this many samples in dst.
- `sx` — Horizontal sampling step in source pixels.
- `sy` — Vertical sampling step in source pixels.
- `mode` — Nearest sample or linear interpolation.
- `src` — Active input samples in logical order, excluding pool capacity.
- `dst` — Writable result, disjoint from the inputs and workspace.

### `Native.ResizeInto`

Resize a plane using endpoint alignment.

```csharp
public static void ResizeInto<T>(
    Shape2 shape,
    ReadOnlySpan<T> src,
    Shape2 output,
    Span<T> dst,
    bool linear = true) where T : unmanaged
```

- `shape` — Image dimensions in YX order.
- `src` — Active input samples in row-major order, without pool padding.
- `output` — Destination dimensions in YX order.
- `dst` — Disjoint writable result for the active samples.
- `linear` — Use linear interpolation when true and nearest neighbor otherwise.

Resize a dense ZYX volume with aligned endpoints, using linear or nearest interpolation.

```csharp
public static void ResizeInto(
    Shape3 shape,
    ReadOnlySpan<byte> src,
    Shape3 output,
    Span<byte> dst,
    bool linear = true)
```

<details><summary>Show 7 other overloads</summary>

```csharp
public static void ResizeInto(
    Shape3 shape,
    ReadOnlySpan<sbyte> src,
    Shape3 output,
    Span<sbyte> dst,
    bool linear = true)
public static void ResizeInto(
    Shape3 shape,
    ReadOnlySpan<ushort> src,
    Shape3 output,
    Span<ushort> dst,
    bool linear = true)
public static void ResizeInto(
    Shape3 shape,
    ReadOnlySpan<short> src,
    Shape3 output,
    Span<short> dst,
    bool linear = true)
public static void ResizeInto(
    Shape3 shape,
    ReadOnlySpan<uint> src,
    Shape3 output,
    Span<uint> dst,
    bool linear = true)
public static void ResizeInto(
    Shape3 shape,
    ReadOnlySpan<int> src,
    Shape3 output,
    Span<int> dst,
    bool linear = true)
public static void ResizeInto(
    Shape3 shape,
    ReadOnlySpan<float> src,
    Shape3 output,
    Span<float> dst,
    bool linear = true)
public static void ResizeInto(
    Shape3 shape,
    ReadOnlySpan<double> src,
    Shape3 output,
    Span<double> dst,
    bool linear = true)
```

</details>

- `shape` — Logical depth, height and width. X varies fastest.
- `src` — Active input samples in logical order, excluding pool capacity.
- `output` — Destination dimensions. Supply exactly this many samples in dst.
- `dst` — Writable result, disjoint from the inputs and workspace.
- `linear` — True interpolates adjacent samples. False selects the nearest sample.

### `Native.ResizePairInto`

Resample two XY planes and interpolate at zFraction between them.

```csharp
public static void ResizePairInto(
    Shape2 input,
    Shape2 output,
    double sx,
    double sy,
    double zFraction,
    Interpolation mode,
    ReadOnlySpan<byte> lower,
    ReadOnlySpan<byte> upper,
    Span<byte> dst)
```

<details><summary>Show 7 other overloads</summary>

```csharp
public static void ResizePairInto(
    Shape2 input,
    Shape2 output,
    double sx,
    double sy,
    double zFraction,
    Interpolation mode,
    ReadOnlySpan<sbyte> lower,
    ReadOnlySpan<sbyte> upper,
    Span<sbyte> dst)
public static void ResizePairInto(
    Shape2 input,
    Shape2 output,
    double sx,
    double sy,
    double zFraction,
    Interpolation mode,
    ReadOnlySpan<ushort> lower,
    ReadOnlySpan<ushort> upper,
    Span<ushort> dst)
public static void ResizePairInto(
    Shape2 input,
    Shape2 output,
    double sx,
    double sy,
    double zFraction,
    Interpolation mode,
    ReadOnlySpan<short> lower,
    ReadOnlySpan<short> upper,
    Span<short> dst)
public static void ResizePairInto(
    Shape2 input,
    Shape2 output,
    double sx,
    double sy,
    double zFraction,
    Interpolation mode,
    ReadOnlySpan<uint> lower,
    ReadOnlySpan<uint> upper,
    Span<uint> dst)
public static void ResizePairInto(
    Shape2 input,
    Shape2 output,
    double sx,
    double sy,
    double zFraction,
    Interpolation mode,
    ReadOnlySpan<int> lower,
    ReadOnlySpan<int> upper,
    Span<int> dst)
public static void ResizePairInto(
    Shape2 input,
    Shape2 output,
    double sx,
    double sy,
    double zFraction,
    Interpolation mode,
    ReadOnlySpan<float> lower,
    ReadOnlySpan<float> upper,
    Span<float> dst)
public static void ResizePairInto(
    Shape2 input,
    Shape2 output,
    double sx,
    double sy,
    double zFraction,
    Interpolation mode,
    ReadOnlySpan<double> lower,
    ReadOnlySpan<double> upper,
    Span<double> dst)
```

</details>

- `input` — Source plane dimensions in rows and columns.
- `output` — Destination dimensions. Supply exactly this many samples in dst.
- `sx` — Horizontal sampling step in source pixels.
- `sy` — Vertical sampling step in source pixels.
- `zFraction` — Interpolation weight of the upper plane, from zero to one.
- `mode` — Nearest sample or linear interpolation.
- `lower` — First source plane, with the dimensions given by input.
- `upper` — Second source plane, with the same dimensions as lower.
- `dst` — Writable result, disjoint from the inputs and workspace.

### `Native.ResizeWindowInto`

Resize a Z window. Output is the global shape and z is the first requested output plane.

```csharp
public static void ResizeWindowInto<T>(
    Shape3 shape,
    ReadOnlySpan<Plane> slabs,
    Shape3 output,
    ulong z,
    Span<T> dst,
    bool linear = true,
    Span<byte> workspace = default) where T : unmanaged
```

- `shape` — Logical depth, height and width in pixels, including planes outside this call.
- `slabs` — Consecutive full-XY slabs with global starting Z, including required neighbors.
- `output` — Global output dimensions. A window writes only its requested Z interval.
- `z` — Zero-based global Z of the first output plane.
- `dst` — Writable result, disjoint from the inputs and workspace.
- `linear` — True interpolates adjacent samples. False selects the nearest sample.
- `workspace` — Eight-byte-aligned bytes from WindowWorkspaceBytes(slabs.Length). Omit only if the result is zero.

### `Native.SaltAndPepperInto`

Replace selected samples with pepper or salt. The indexed overload uses the global sample position.

```csharp
public static void SaltAndPepperInto(
    ReadOnlySpan<byte> src,
    double probability,
    double pepper,
    double salt,
    ulong seed,
    ulong firstSample,
    Span<byte> dst)
```

<details><summary>Show 7 other overloads</summary>

```csharp
public static void SaltAndPepperInto(
    ReadOnlySpan<sbyte> src,
    double probability,
    double pepper,
    double salt,
    ulong seed,
    ulong firstSample,
    Span<sbyte> dst)
public static void SaltAndPepperInto(
    ReadOnlySpan<ushort> src,
    double probability,
    double pepper,
    double salt,
    ulong seed,
    ulong firstSample,
    Span<ushort> dst)
public static void SaltAndPepperInto(
    ReadOnlySpan<short> src,
    double probability,
    double pepper,
    double salt,
    ulong seed,
    ulong firstSample,
    Span<short> dst)
public static void SaltAndPepperInto(
    ReadOnlySpan<uint> src,
    double probability,
    double pepper,
    double salt,
    ulong seed,
    ulong firstSample,
    Span<uint> dst)
public static void SaltAndPepperInto(
    ReadOnlySpan<int> src,
    double probability,
    double pepper,
    double salt,
    ulong seed,
    ulong firstSample,
    Span<int> dst)
public static void SaltAndPepperInto(
    ReadOnlySpan<float> src,
    double probability,
    double pepper,
    double salt,
    ulong seed,
    ulong firstSample,
    Span<float> dst)
public static void SaltAndPepperInto(
    ReadOnlySpan<double> src,
    double probability,
    double pepper,
    double salt,
    ulong seed,
    ulong firstSample,
    Span<double> dst)
```

</details>

- `src` — Active input samples in logical order, excluding pool capacity.
- `probability` — Replacement probability. Nonpositive values copy the input and values at least one replace every sample.
- `pepper` — Replacement value for the dark half of the random choices.
- `salt` — Replacement value for the light half of the random choices.
- `seed` — Seed shared by all pieces of the same indexed random sequence.
- `firstSample` — Zero-based global index of the first sample in this span.
- `dst` — Writable result, disjoint from the inputs and workspace.

Replace selected samples with pepper or salt with a caller-owned generator. Active calls advance it by the span length.

```csharp
public static void SaltAndPepperInto(
    ReadOnlySpan<byte> src,
    double probability,
    double pepper,
    double salt,
    RandomGenerator rng,
    Span<byte> dst)
```

<details><summary>Show 7 other overloads</summary>

```csharp
public static void SaltAndPepperInto(
    ReadOnlySpan<sbyte> src,
    double probability,
    double pepper,
    double salt,
    RandomGenerator rng,
    Span<sbyte> dst)
public static void SaltAndPepperInto(
    ReadOnlySpan<ushort> src,
    double probability,
    double pepper,
    double salt,
    RandomGenerator rng,
    Span<ushort> dst)
public static void SaltAndPepperInto(
    ReadOnlySpan<short> src,
    double probability,
    double pepper,
    double salt,
    RandomGenerator rng,
    Span<short> dst)
public static void SaltAndPepperInto(
    ReadOnlySpan<uint> src,
    double probability,
    double pepper,
    double salt,
    RandomGenerator rng,
    Span<uint> dst)
public static void SaltAndPepperInto(
    ReadOnlySpan<int> src,
    double probability,
    double pepper,
    double salt,
    RandomGenerator rng,
    Span<int> dst)
public static void SaltAndPepperInto(
    ReadOnlySpan<float> src,
    double probability,
    double pepper,
    double salt,
    RandomGenerator rng,
    Span<float> dst)
public static void SaltAndPepperInto(
    ReadOnlySpan<double> src,
    double probability,
    double pepper,
    double salt,
    RandomGenerator rng,
    Span<double> dst)
```

</details>

- `src` — Active input samples in logical order, excluding pool capacity.
- `probability` — Replacement probability. Nonpositive values copy the input and values at least one replace every sample.
- `pepper` — Replacement value for the dark half of the random choices.
- `salt` — Replacement value for the light half of the random choices.
- `rng` — Caller-owned sequence. Reuse in logical sample order for reproducible partitioning.
- `dst` — Writable result, disjoint from the inputs and workspace.

### `Native.SampleInto`

Sample a Float32 or Float64 image at fractional coordinates with constant exterior.

```csharp
public static void SampleInto<T>(
    Shape2 shape,
    ReadOnlySpan<T> src,
    ReadOnlySpan<double> y,
    ReadOnlySpan<double> x,
    int order,
    Span<double> scratch,
    Span<T> dst,
    double background = 0) where T : unmanaged
```

- `shape` — Image dimensions in YX order.
- `src` — Active input samples in row-major order, without pool padding.
- `y` — Row positions, one per output.
- `x` — Column positions, one per output.
- `order` — Zero for nearest, one for linear or two through five for spline interpolation.
- `scratch` — Empty for orders zero and one. Otherwise provide one double per input pixel for spline coefficients.
- `dst` — Disjoint writable result for the active samples.
- `background` — Value returned outside the image.

### `Native.ScaleExtremaInto`

Compare a planar response against spatial neighbors and adjoining scales.

```csharp
public static ExtremaBatch ScaleExtremaInto(
    Shape2 shape,
    ReadOnlySpan<float> src,
    ReadOnlySpan<float> lower,
    ReadOnlySpan<float> upper,
    double threshold,
    ulong firstCell,
    Span<nuint> dst)
```

- `shape` — Image dimensions in YX order.
- `src` — Active input samples in row-major order, without pool padding.
- `lower` — Response at the next smaller scale.
- `upper` — Response at the next larger scale.
- `threshold` — Response cutoff.
- `firstCell` — Zero to start, then the continuation index returned by the previous call.
- `dst` — Space for complete XY or XYZ points. Only the returned prefix is initialized.

Compare a volume response against spatial neighbors and adjoining scales.

```csharp
public static ExtremaBatch ScaleExtremaInto(
    Shape3 shape,
    ReadOnlySpan<float> src,
    ReadOnlySpan<float> lower,
    ReadOnlySpan<float> upper,
    double threshold,
    ulong firstCell,
    Span<nuint> dst)
```

- `shape` — Volume dimensions in ZYX order.
- `src` — Active input samples in row-major order, without pool padding.
- `lower` — Response at the next smaller scale.
- `upper` — Response at the next larger scale.
- `threshold` — Response cutoff.
- `firstCell` — Zero to start, then the continuation index returned by the previous call.
- `dst` — Space for complete XY or XYZ points. Only the returned prefix is initialized.

### `Native.ShiftScaleInto`

Add shift and multiply by scale at every sample.

```csharp
public static void ShiftScaleInto(ReadOnlySpan<float> src, float shift, float scale, Span<float> dst)
```

- `src` — Active input samples in logical order, excluding pool capacity.
- `shift` — Value added before scaling.
- `scale` — Multiplier applied to the shifted intensity.
- `dst` — Writable result, disjoint from the inputs and workspace.

### `Native.SignedDistanceInto`

Compute signed distances without a virtual background frame.

```csharp
public static void SignedDistanceInto(
    Shape2 shape,
    ReadOnlySpan<byte> src,
    uint radius,
    Span<double> field,
    Span<double> line,
    Span<float> dst)
```

- `shape` — Image dimensions in YX order.
- `src` — Active input samples in row-major order, without pool padding.
- `radius` — Support radius in pixels.
- `field` — Reusable distance field from DistanceScratchFor.
- `line` — Disjoint double storage for the line bytes reported by DistanceScratchFor.
- `dst` — Disjoint writable result for the active samples.

Measure the distance to the opposite mask class within a band around the boundary. Foreground distances are negative. Use DistanceScratchFor and supply line storage in doubles.

```csharp
public static void SignedDistanceInto(
    Shape3 shape,
    ReadOnlySpan<byte> src,
    uint radius,
    Span<double> field,
    Span<double> line,
    Span<float> dst)
```

- `shape` — Logical depth, height and width in pixels, including planes outside this call.
- `src` — Active input samples in logical order, excluding pool capacity.
- `radius` — Positive band radius. Distances at or beyond this cutoff become NaN.
- `field` — Reusable Float64 field sized by DistanceScratchFor.
- `line` — Float64 envelope storage. Convert LineBytes from DistanceScratchFor to double elements.
- `dst` — Writable result, disjoint from the inputs and workspace.

### `Native.SignedDistanceSlabInto`

Write banded signed distances from mask planes into independent output planes. Use DistanceScratchFor to size storage.

```csharp
public static void SignedDistanceSlabInto(
    Shape3 shape,
    uint radius,
    ReadOnlySpan<Plane> masks,
    ReadOnlySpan<Plane> outputs,
    Span<double> field,
    Span<byte> lineScratch)
```

- `shape` — Logical depth, height and width in pixels, including planes outside this call.
- `radius` — Positive band radius. Distances at or beyond this cutoff become NaN.
- `masks` — Borrowed byte masks including the required clipped Z support.
- `outputs` — Independent writable Float32 planes in increasing global Z.
- `field` — Reusable Float64 field sized by DistanceScratchFor.
- `lineScratch` — Aligned byte workspace using LineBytes and LineAlignment from DistanceScratchFor.

### `Native.SignedDistanceWindowInto`

Compute signed distances for a full-width strip with clipped row support.

```csharp
public static void SignedDistanceWindowInto(
    Shape2 shape,
    ReadOnlySpan<Plane> slabs,
    ulong y,
    uint radius,
    Span<double> field,
    Span<double> line,
    Span<float> dst,
    Span<byte> workspace = default)
```

- `shape` — Image dimensions in YX order.
- `slabs` — Consecutive full-width strips including support rows. Each index is a global first row.
- `y` — Global first output row.
- `radius` — Support radius in pixels.
- `field` — Reusable distance field from DistanceScratchFor.
- `line` — Disjoint double storage for the line bytes reported by DistanceScratchFor.
- `dst` — Disjoint writable result for the active samples.
- `workspace` — Descriptor storage sized by WindowWorkspaceBytes for the number of row strips.

Measure the distance to the opposite mask class within a band around the boundary. Foreground distances are negative. Use DistanceScratchFor and supply line storage in doubles. Supply full-XY slabs and descriptor workspace as needed.

```csharp
public static void SignedDistanceWindowInto(
    Shape3 shape,
    ReadOnlySpan<Plane> slabs,
    ulong z,
    uint radius,
    Span<double> field,
    Span<double> line,
    Span<float> dst,
    Span<byte> workspace = default)
```

- `shape` — Logical depth, height and width in pixels, including planes outside this call.
- `slabs` — Consecutive full-XY slabs with global starting Z, including required neighbors.
- `z` — Zero-based global Z of the first output plane.
- `radius` — Positive band radius. Distances at or beyond this cutoff become NaN.
- `field` — Reusable Float64 field sized by DistanceScratchFor.
- `line` — Float64 envelope storage. Convert LineBytes from DistanceScratchFor to double elements.
- `dst` — Writable result, disjoint from the inputs and workspace.
- `workspace` — Eight-byte-aligned bytes from WindowWorkspaceBytes(slabs.Length). Omit only if the result is zero.

### `Native.SobelMagnitudeInto`

Measure normalized planar Sobel magnitude with zero exterior.

```csharp
public static void SobelMagnitudeInto(Shape2 shape, ReadOnlySpan<float> src, Span<float> dst)
```

- `shape` — Image dimensions in YX order.
- `src` — Active input samples in row-major order, without pool padding.
- `dst` — Disjoint writable result for the active samples.

Measure edge strength with the 3D Sobel gradient using normalized smoothing weights and zero outside the volume.

```csharp
public static void SobelMagnitudeInto(Shape3 shape, ReadOnlySpan<float> src, Span<float> dst)
```

- `shape` — Logical depth, height and width in pixels, including planes outside this call.
- `src` — Active input samples in logical order, excluding pool capacity.
- `dst` — Writable result, disjoint from the inputs and workspace.

### `Native.SobelMagnitudePlaneInto`

Measure edge strength on one XY plane using the normalized 3D Sobel gradient and zero outside the volume.

```csharp
public static void SobelMagnitudePlaneInto(
    Shape3 shape,
    ulong z,
    ReadOnlySpan<Plane> src,
    Span<float> dst)
```

- `shape` — Logical depth, height and width in pixels, including planes outside this call.
- `z` — Zero-based global Z of the first output plane.
- `src` — Ordered borrowed XY planes covering the clipped input range. Each Z is global.
- `dst` — Writable result, disjoint from the inputs and workspace.

### `Native.SobelMagnitudeWindowInto`

Measure normalized planar Sobel magnitude with zero exterior. Read borrowed row strips.

```csharp
public static void SobelMagnitudeWindowInto(
    Shape2 shape,
    ReadOnlySpan<Plane> slabs,
    ulong y,
    Span<float> dst,
    Span<byte> workspace = default)
```

- `shape` — Image dimensions in YX order.
- `slabs` — Consecutive full-width strips including support rows. Each index is a global first row.
- `y` — Global first output row.
- `dst` — Disjoint writable result for the active samples.
- `workspace` — Descriptor storage sized by WindowWorkspaceBytes for the number of row strips.

Measure edge strength with the 3D Sobel gradient using normalized smoothing weights and zero outside the volume. Supply full-XY slabs and descriptor workspace as needed.

```csharp
public static void SobelMagnitudeWindowInto(
    Shape3 shape,
    ReadOnlySpan<Plane> slabs,
    ulong z,
    Span<float> dst,
    Span<byte> workspace = default)
```

- `shape` — Logical depth, height and width in pixels, including planes outside this call.
- `slabs` — Consecutive full-XY slabs with global starting Z, including required neighbors.
- `z` — Zero-based global Z of the first output plane.
- `dst` — Writable result, disjoint from the inputs and workspace.
- `workspace` — Eight-byte-aligned bytes from WindowWorkspaceBytes(slabs.Length). Omit only if the result is zero.

### `Native.SortByZInPlace`

Order complete records by first touched plane in place. Ties may change order.

```csharp
public static ZSpan SortByZInPlace(Span<Point3> items)
```

- `items` — Finite XYZ points.

**Returns** Signed plane bounds and order after this call.

Order complete records by first touched plane in place. Ties may change order.

```csharp
public static ZSpan SortByZInPlace(Span<Line3> items)
```

- `items` — Finite XYZ segments.

**Returns** Signed plane bounds and order after this call.

Order complete records by first touched plane in place. Ties may change order.

```csharp
public static ZSpan SortByZInPlace(Span<Triangle> items)
```

- `items` — Finite XYZ triangles.

**Returns** Signed plane bounds and order after this call.

Order complete records by first touched plane in place. Ties may change order.

```csharp
public static ZSpan SortByZInPlace(Span<CriticalPoint> items)
```

- `items` — Finite XYZ stationary points.

**Returns** Signed plane bounds and order after this call.

### `Native.SplitRgbInto`

Separate interleaved RGB bytes into three independent channel spans.

```csharp
public static void SplitRgbInto(ReadOnlySpan<byte> packed, Span<byte> r, Span<byte> g, Span<byte> b)
```

- `packed` — Interleaved red, green and blue bytes, three per pixel.
- `r` — Red channel, one byte per pixel.
- `g` — Green channel, one byte per pixel.
- `b` — Blue channel, one byte per pixel.

### `Native.SquaredMagnitudeInto`

Sum the squares of corresponding XYZ components.

```csharp
public static void SquaredMagnitudeInto(
    ReadOnlySpan<float> x,
    ReadOnlySpan<float> y,
    ReadOnlySpan<float> z,
    Span<float> dst)
```

- `x` — X components, one per vector.
- `y` — Y components, one per vector.
- `z` — Z components, one per vector.
- `dst` — Writable result, disjoint from the inputs and workspace.

Compute squared XY lengths without a square root.

```csharp
public static void SquaredMagnitudeInto(ReadOnlySpan<float> x, ReadOnlySpan<float> y, Span<float> dst)
```

- `x` — X components in pixel order.
- `y` — Y components in pixel order.
- `dst` — Disjoint writable result for the active samples.

### `Native.StatisticsOf`

Compute double-precision summary statistics for one span. Merge partial results in logical order.

```csharp
public static Statistics StatisticsOf(ReadOnlySpan<byte> src)
```

<details><summary>Show 7 other overloads</summary>

```csharp
public static Statistics StatisticsOf(ReadOnlySpan<sbyte> src)
public static Statistics StatisticsOf(ReadOnlySpan<ushort> src)
public static Statistics StatisticsOf(ReadOnlySpan<short> src)
public static Statistics StatisticsOf(ReadOnlySpan<uint> src)
public static Statistics StatisticsOf(ReadOnlySpan<int> src)
public static Statistics StatisticsOf(ReadOnlySpan<float> src)
public static Statistics StatisticsOf(ReadOnlySpan<double> src)
```

</details>

- `src` — Active input samples in logical order, excluding pool capacity.

**Returns** Count, extrema, sum, mean and centered sum of squares for merging.

### `Native.StretchInto`

Stretch intensities between two finite intervals and convert directly to the destination type. Supply a nonempty span. Require inLo less than inHi. Reversed output is valid. Use Float64 for Int32, UInt32 or Float64 on either side, otherwise Float32. Clip and convert once, rounding integers to nearest even with saturation. Source and destination must be disjoint.

```csharp
public static void StretchInto(
    ReadOnlySpan<byte> src,
    double inLo,
    double inHi,
    double outLo,
    double outHi,
    Span<byte> dst)
```

| Source | Available destinations |
|---|---|
| `byte` | `byte`, `sbyte`, `ushort`, `short`, `uint`, `int`, `float`, `double` |
| `sbyte` | `byte`, `sbyte`, `ushort`, `short`, `uint`, `int`, `float`, `double` |
| `ushort` | `byte`, `sbyte`, `ushort`, `short`, `uint`, `int`, `float`, `double` |
| `short` | `byte`, `sbyte`, `ushort`, `short`, `uint`, `int`, `float`, `double` |
| `uint` | `byte`, `sbyte`, `ushort`, `short`, `uint`, `int`, `float`, `double` |
| `int` | `byte`, `sbyte`, `ushort`, `short`, `uint`, `int`, `float`, `double` |
| `float` | `byte`, `sbyte`, `ushort`, `short`, `uint`, `int`, `float`, `double` |
| `double` | `byte`, `sbyte`, `ushort`, `short`, `uint`, `int`, `float`, `double` |

- `src` — Active input samples in logical order, excluding pool capacity.
- `inLo` — Lower clipping point of the input window.
- `inHi` — Upper clipping point, strictly greater than inLo.
- `outLo` — Value assigned at and below inLo before destination conversion.
- `outHi` — Value assigned at and above inHi. May be below outLo.
- `dst` — Writable result, disjoint from the inputs and workspace.

### `Native.StrictMaximaPlaneInto`

Return the number of strict 26-neighbor maxima meeting the threshold. Only the returned prefix of indices is written.

```csharp
public static int StrictMaximaPlaneInto(
    Shape2 shape,
    ReadOnlySpan<float> previous,
    ReadOnlySpan<float> center,
    ReadOnlySpan<float> next,
    double threshold,
    Span<int> indices)
```

- `shape` — Plane height and width in pixels.
- `previous` — Response plane immediately before the center in Z.
- `center` — Response plane to scan, excluding its outermost XY border.
- `next` — Response plane immediately after the center in Z.
- `threshold` — Minimum eligible response. Equal neighboring values disqualify a peak.
- `indices` — Writable linear XY offsets. Read only the returned prefix.

**Returns** Count of increasing row-major offsets. Reserve max(0, height − 2) times max(0, width − 2) entries.

### `Native.StrictScaleExtremaPlaneInto`

Select strict signed minima and maxima from differenced planes. Return the number of XY offsets written.

```csharp
public static int StrictScaleExtremaPlaneInto(
    Shape2 shape,
    ReadOnlySpan<Plane> lower,
    ReadOnlySpan<Plane> current,
    ReadOnlySpan<Plane> upper,
    double contrast,
    Span<int> indices)
```

Each scale supplies three matching Z planes. Omit lower only at the first scale or upper only at the last. Consume the returned prefix before reuse.

- `shape` — Plane height and width in pixels.
- `lower` — Previous scale, three consecutive Z planes. Empty at the first scale.
- `current` — Three Z planes at the scale being tested.
- `upper` — Next scale, three consecutive Z planes. Empty at the last scale.
- `contrast` — Minimum absolute response for a candidate extremum.
- `indices` — Writable linear XY offsets. Read only the returned prefix.

**Returns** Count of increasing row-major offsets. Reserve max(0, height − 2) times max(0, width − 2) entries.

### `Native.StructureTensorInto`

Smooth, differentiate and integrate the XY gradient products.

```csharp
public static void StructureTensorInto(
    Shape2 shape,
    ReadOnlySpan<float> src,
    double sigma,
    uint radius,
    double rho,
    uint integrationRadius,
    Span<float> scratch,
    Span<float> xx,
    Span<float> xy,
    Span<float> yy)
```

- `shape` — Image dimensions in YX order.
- `src` — Active input samples in row-major order, without pool padding.
- `sigma` — Smoothing scale in pixels before differentiation.
- `radius` — Support radius in pixels.
- `rho` — Integration scale in pixels for gradient products.
- `integrationRadius` — Integration support radius in pixels.
- `scratch` — Float32 samples from StructureTensorWorkspaceLength for these output rows.
- `xx` — Writable XX component.
- `xy` — Writable XY component.
- `yy` — Writable YY component.

Describe local image orientation using the six independent components of the structure tensor. Size scratch with StructureTensorWorkspaceLength.

```csharp
public static void StructureTensorInto(
    Shape3 shape,
    ReadOnlySpan<float> src,
    double sigma,
    uint radius,
    double rho,
    uint integrationRadius,
    Span<float> scratch,
    Span<float> xx,
    Span<float> xy,
    Span<float> xz,
    Span<float> yy,
    Span<float> yz,
    Span<float> zz)
```

- `shape` — Logical depth, height and width in pixels, including planes outside this call.
- `src` — Active input samples in logical order, excluding pool capacity.
- `sigma` — Gaussian standard deviation in sample units.
- `radius` — Support in samples on either side of the center.
- `rho` — Gaussian integration scale for gradient products in sample units.
- `integrationRadius` — Half width of the integration kernel in samples.
- `scratch` — Disjoint Float32 workspace from StructureTensorWorkspaceLength for this interval.
- `xx` — Writable XX component, one entry per symmetric matrix.
- `xy` — Writable XY component, one entry per symmetric matrix.
- `xz` — Writable XZ component, one entry per symmetric matrix.
- `yy` — Writable YY component, one entry per symmetric matrix.
- `yz` — Writable YZ component, one entry per symmetric matrix.
- `zz` — Writable ZZ component, one entry per symmetric matrix.

### `Native.StructureTensorWindowInto`

Smooth, differentiate and integrate the XY gradient products. Read borrowed row strips.

```csharp
public static void StructureTensorWindowInto(
    Shape2 shape,
    ReadOnlySpan<Plane> slabs,
    ulong y,
    double sigma,
    uint radius,
    double rho,
    uint integrationRadius,
    Span<float> scratch,
    Span<float> xx,
    Span<float> xy,
    Span<float> yy,
    Span<byte> workspace = default)
```

- `shape` — Image dimensions in YX order.
- `slabs` — Consecutive full-width strips including support rows. Each index is a global first row.
- `y` — Global first output row.
- `sigma` — Smoothing scale in pixels before differentiation.
- `radius` — Support radius in pixels.
- `rho` — Integration scale in pixels for gradient products.
- `integrationRadius` — Integration support radius in pixels.
- `scratch` — Float32 samples from StructureTensorWorkspaceLength for these output rows.
- `xx` — Writable XX component.
- `xy` — Writable XY component.
- `yy` — Writable YY component.
- `workspace` — Descriptor storage sized by WindowWorkspaceBytes for the number of row strips.

Describe local image orientation using the six independent components of the structure tensor. Size scratch with StructureTensorWorkspaceLength. Supply full-XY slabs and descriptor workspace as needed.

```csharp
public static void StructureTensorWindowInto(
    Shape3 shape,
    ReadOnlySpan<Plane> slabs,
    ulong z,
    double sigma,
    uint radius,
    double rho,
    uint integrationRadius,
    Span<float> scratch,
    Span<float> xx,
    Span<float> xy,
    Span<float> xz,
    Span<float> yy,
    Span<float> yz,
    Span<float> zz,
    Span<byte> workspace = default)
```

- `shape` — Logical depth, height and width in pixels, including planes outside this call.
- `slabs` — Consecutive full-XY slabs with global starting Z, including required neighbors.
- `z` — Zero-based global Z of the first output plane.
- `sigma` — Gaussian standard deviation in sample units.
- `radius` — Support in samples on either side of the center.
- `rho` — Gaussian integration scale for gradient products in sample units.
- `integrationRadius` — Half width of the integration kernel in samples.
- `scratch` — Disjoint Float32 workspace from StructureTensorWorkspaceLength for this interval.
- `xx` — Writable XX component, one entry per symmetric matrix.
- `xy` — Writable XY component, one entry per symmetric matrix.
- `xz` — Writable XZ component, one entry per symmetric matrix.
- `yy` — Writable YY component, one entry per symmetric matrix.
- `yz` — Writable YZ component, one entry per symmetric matrix.
- `zz` — Writable ZZ component, one entry per symmetric matrix.
- `workspace` — Eight-byte-aligned bytes from WindowWorkspaceBytes(slabs.Length). Omit only if the result is zero.

### `Native.StructureTensorWorkspaceLength`

Count temporary Float32 samples for a planar structure tensor strip.

```csharp
public static int StructureTensorWorkspaceLength(
    Shape2 shape,
    ulong y,
    ulong height,
    double sigma,
    uint radius,
    double rho,
    uint integrationRadius)
```

- `shape` — Image dimensions in YX order.
- `y` — Global first output row.
- `height` — Number of full output rows.
- `sigma` — Smoothing scale in pixels before differentiation.
- `radius` — Support radius in pixels.
- `rho` — Integration scale in pixels for gradient products.
- `integrationRadius` — Integration support radius in pixels.

Return the number of Float32 scratch elements needed to compute the structure tensor over the requested Z interval.

```csharp
public static int StructureTensorWorkspaceLength(
    Shape3 shape,
    ulong z,
    ulong depth,
    double sigma,
    uint radius,
    double rho,
    uint integrationRadius)
```

- `shape` — Logical depth, height and width in pixels, including planes outside this call.
- `z` — Zero-based global Z of the first output plane.
- `depth` — Number of requested output planes starting at z.
- `sigma` — Gaussian standard deviation in sample units.
- `radius` — Support in samples on either side of the center.
- `rho` — Gaussian integration scale for gradient products in sample units.
- `integrationRadius` — Half width of the integration kernel in samples.

### `Native.SurfaceArea`

Measure the physical surface area of a batch of triangles in voxel coordinates.

```csharp
public static double SurfaceArea(
    ReadOnlySpan<Triangle> triangles,
    double xUnit,
    double yUnit,
    double zUnit)
```

- `triangles` — Active triangle prefix only.
- `xUnit` — Positive finite width of a voxel.
- `yUnit` — Positive finite height of a voxel.
- `zUnit` — Positive finite distance between planes.

**Returns** Sum of triangle areas in squared physical units. Empty input gives zero.

Measure one triangle in squared physical units, independent of winding.

```csharp
public static double SurfaceArea(this Triangle triangle, Point3 spacing)
```

- `triangle` — Finite vertices in voxel coordinates.
- `spacing` — Positive finite sample sizes in XYZ order.

Sum the unsigned areas of all supplied triangles without adding boundary caps.

```csharp
public static double SurfaceArea(ReadOnlySpan<Triangle> triangles, Point3 spacing)
```

- `triangles` — Active face prefix. An empty span gives zero.
- `spacing` — Positive finite sample sizes in XYZ order.

### `Native.SurfaceCapsPlaneInto`

Generate only the extra triangles that close one boundary strip for display. Keep these separate from measured surface area. Discard failed batches.

```csharp
public static MeshBatch SurfaceCapsPlaneInto<T>(
    Shape2 shape,
    ReadOnlySpan<T> lower,
    ReadOnlySpan<T> upper,
    Point3 origin,
    double iso,
    SurfaceFace face,
    ulong firstCell,
    Span<Triangle> dst) where T : unmanaged
```

- `T` — 8–32 bit integers, Single or Double.

- `shape` — Height and width of each contiguous plane.
- `lower` — Active samples of the lower plane.
- `upper` — Active samples of the next plane at Z + 1.
- `origin` — Global integral XYZ location of the first lower sample.
- `iso` — Finite level. Values at or above it are inside.
- `face` — Global boundary to clip. Use MinZ only on the first pair and MaxZ only on the last.
- `firstCell` — Zero initially, then NextCell for this pair and face.
- `dst` — Caller-owned storage for at least four triangles, disjoint from both planes.

**Returns** Written prefix length and a continuation if any cells remain.

### `Native.SymmetricEigensystem3Into`

Write descending eigenvalues followed by their three unit XYZ vectors. Supply XX, XY, XZ, YY, YZ, ZZ as separate equal-length spans. Nonfinite input yields NaN for that sample. Writable spans must be disjoint.

```csharp
public static void SymmetricEigensystem3Into(
    ReadOnlySpan<float> xx,
    ReadOnlySpan<float> xy,
    ReadOnlySpan<float> xz,
    ReadOnlySpan<float> yy,
    ReadOnlySpan<float> yz,
    ReadOnlySpan<float> zz,
    Span<float> e0,
    Span<float> e1,
    Span<float> e2,
    Span<float> x0,
    Span<float> y0,
    Span<float> z0,
    Span<float> x1,
    Span<float> y1,
    Span<float> z1,
    Span<float> x2,
    Span<float> y2,
    Span<float> z2)
```

- `xx` — Borrowed XX component, one entry per symmetric matrix.
- `xy` — Borrowed XY component, one entry per symmetric matrix.
- `xz` — Borrowed XZ component, one entry per symmetric matrix.
- `yy` — Borrowed YY component, one entry per symmetric matrix.
- `yz` — Borrowed YZ component, one entry per symmetric matrix.
- `zz` — Borrowed ZZ component, one entry per symmetric matrix.
- `e0` — Writable largest eigenvalue of each matrix.
- `e1` — Writable middle eigenvalue of each matrix.
- `e2` — Writable smallest eigenvalue of each matrix.
- `x0` — Writable X component of the unit eigenvector for e0.
- `y0` — Writable Y component of the unit eigenvector for e0.
- `z0` — Writable Z component of the unit eigenvector for e0.
- `x1` — Writable X component of the unit eigenvector for e1.
- `y1` — Writable Y component of the unit eigenvector for e1.
- `z1` — Writable Z component of the unit eigenvector for e1.
- `x2` — Writable X component of the unit eigenvector for e2.
- `y2` — Writable Y component of the unit eigenvector for e2.
- `z2` — Writable Z component of the unit eigenvector for e2.

### `Native.SymmetricEigenvalues3Into`

Write the three descending algebraic eigenvalues. Supply XX, XY, XZ, YY, YZ, ZZ as separate equal-length spans. Nonfinite input yields NaN for that sample. Writable spans must be disjoint.

```csharp
public static void SymmetricEigenvalues3Into(
    ReadOnlySpan<float> xx,
    ReadOnlySpan<float> xy,
    ReadOnlySpan<float> xz,
    ReadOnlySpan<float> yy,
    ReadOnlySpan<float> yz,
    ReadOnlySpan<float> zz,
    Span<float> e0,
    Span<float> e1,
    Span<float> e2)
```

- `xx` — Borrowed XX component, one entry per symmetric matrix.
- `xy` — Borrowed XY component, one entry per symmetric matrix.
- `xz` — Borrowed XZ component, one entry per symmetric matrix.
- `yy` — Borrowed YY component, one entry per symmetric matrix.
- `yz` — Borrowed YZ component, one entry per symmetric matrix.
- `zz` — Borrowed ZZ component, one entry per symmetric matrix.
- `e0` — Writable largest eigenvalue of each matrix.
- `e1` — Writable middle eigenvalue of each matrix.
- `e2` — Writable smallest eigenvalue of each matrix.

### `Native.SymmetricEigenvector3Into`

Write the unit XYZ vector at eigenIndex (0 largest through 2 smallest). Supply XX, XY, XZ, YY, YZ, ZZ as separate equal-length spans. Nonfinite input yields NaN for that sample. Writable spans must be disjoint.

```csharp
public static void SymmetricEigenvector3Into(
    ReadOnlySpan<float> xx,
    ReadOnlySpan<float> xy,
    ReadOnlySpan<float> xz,
    ReadOnlySpan<float> yy,
    ReadOnlySpan<float> yz,
    ReadOnlySpan<float> zz,
    int eigenIndex,
    Span<float> x,
    Span<float> y,
    Span<float> z)
```

- `xx` — Borrowed XX component, one entry per symmetric matrix.
- `xy` — Borrowed XY component, one entry per symmetric matrix.
- `xz` — Borrowed XZ component, one entry per symmetric matrix.
- `yy` — Borrowed YY component, one entry per symmetric matrix.
- `yz` — Borrowed YZ component, one entry per symmetric matrix.
- `zz` — Borrowed ZZ component, one entry per symmetric matrix.
- `eigenIndex` — Zero-based direction in descending algebraic eigenvalue order, from 0 to 2.
- `x` — Writable X component of the requested unit eigenvector.
- `y` — Writable Y component of the requested unit eigenvector.
- `z` — Writable Z component of the requested unit eigenvector.

### `Native.TensorResponse3Into`

Write Harris or Förstner responses without eigendecomposition. Only Harris uses k.

```csharp
public static void TensorResponse3Into(
    ReadOnlySpan<float> xx,
    ReadOnlySpan<float> xy,
    ReadOnlySpan<float> xz,
    ReadOnlySpan<float> yy,
    ReadOnlySpan<float> yz,
    ReadOnlySpan<float> zz,
    TensorResponse kind,
    float k,
    Span<float> dst)
```

- `xx` — Borrowed XX component, one entry per symmetric matrix.
- `xy` — Borrowed XY component, one entry per symmetric matrix.
- `xz` — Borrowed XZ component, one entry per symmetric matrix.
- `yy` — Borrowed YY component, one entry per symmetric matrix.
- `yz` — Borrowed YZ component, one entry per symmetric matrix.
- `zz` — Borrowed ZZ component, one entry per symmetric matrix.
- `kind` — Response formula to evaluate for each symmetric matrix.
- `k` — Harris trace penalty coefficient. Ignored for Förstner.
- `dst` — Writable result, disjoint from the inputs and workspace.

### `Native.ThresholdInto`

Write byte 1 for samples greater than or equal to level and 0 otherwise.

```csharp
public static void ThresholdInto(ReadOnlySpan<byte> src, byte level, Span<byte> dst)
```

<details><summary>Show 8 other overloads</summary>

```csharp
public static void ThresholdInto(ReadOnlySpan<sbyte> src, sbyte level, Span<byte> dst)
public static void ThresholdInto(ReadOnlySpan<short> src, short level, Span<byte> dst)
public static void ThresholdInto(ReadOnlySpan<uint> src, uint level, Span<byte> dst)
public static void ThresholdInto(ReadOnlySpan<int> src, int level, Span<byte> dst)
public static void ThresholdInto(ReadOnlySpan<float> src, float level, Span<byte> dst)
public static void ThresholdInto(ReadOnlySpan<double> src, double level, Span<byte> dst)
public static void ThresholdInto(ReadOnlySpan<ulong> src, ulong level, Span<byte> dst)
public static void ThresholdInto(ReadOnlySpan<long> src, long level, Span<byte> dst)
```

</details>

- `src` — Active input samples in logical order, excluding pool capacity.
- `level` — Inclusive lower bound for foreground in the input type.
- `dst` — One byte per input sample, zero or one.

Write byte 1 for samples greater than or equal to level and 0 otherwise.

```csharp
public static void ThresholdInto(ReadOnlySpan<ushort> input, ushort level, Span<byte> output)
```

- `input` — Active input samples.
- `level` — Inclusive lower bound for foreground in the input type.
- `output` — One byte per input sample, zero or one.

### `Native.ThresholdPackedInto`

Pack src ≥ level with 1 KiB of local mask scratch. Width counts pixels.

```csharp
public static void ThresholdPackedInto(
    ReadOnlySpan<ushort> src,
    ushort level,
    ulong width,
    Span<ulong> words)
```

- `src` — Active input samples in logical order, excluding pool capacity.
- `level` — Inclusive lower bound for foreground in the input type.
- `width` — Logical pixels per row, excluding padding.
- `words` — Native UInt64 rows with X increasing from the least significant bit. Each row uses ceil(width/64) words.

### `Native.ThresholdWindowInto`

Write byte 1 for samples greater than or equal to level and 0 otherwise.

```csharp
public static void ThresholdWindowInto<T>(
    Shape3 shape,
    ReadOnlySpan<Plane> slabs,
    ulong z,
    T level,
    Span<byte> dst,
    Span<byte> workspace = default) where T : unmanaged
```

- `shape` — Logical depth, height and width in pixels, including planes outside this call.
- `slabs` — Consecutive full-XY slabs with global starting Z, including required neighbors.
- `z` — Zero-based global Z of the first output plane.
- `level` — Inclusive lower bound for foreground in the input type.
- `dst` — Writable result, disjoint from the inputs and workspace.
- `workspace` — Eight-byte-aligned bytes from WindowWorkspaceBytes(slabs.Length). Omit only if the result is zero.

### `Native.Trace`

Sum the diagonal of one real 3×3 matrix.

```csharp
public static double Trace(ReadOnlySpan<double> matrix)
```

- `matrix` — Nine row-major entries or six symmetric upper triangle entries.

**Returns** The trace, equal to the Laplacian for a Hessian.

### `Native.TransformInPlace`

Apply a Cartesian affine map to every vertex in place without reordering.

```csharp
public static void TransformInPlace(Span<Point2> vertices, ReadOnlySpan<double> rows)
```

<details><summary>Show 4 other overloads</summary>

```csharp
public static void TransformInPlace(Span<Line2> vertices, ReadOnlySpan<double> rows)
public static void TransformInPlace(Span<Point3> vertices, ReadOnlySpan<double> rows)
public static void TransformInPlace(Span<Line3> vertices, ReadOnlySpan<double> rows)
public static void TransformInPlace(Span<Triangle> vertices, ReadOnlySpan<double> rows)
```

</details>

- `vertices` — Exclusive point, segment or triangle storage.
- `rows` — Row-major 2×3 or 3×4 coefficients with translation last, disjoint from the vertices.

### `Native.TryLabelPlaneInto`

Label one mask plane in a six-connected slab and link it to the preceding plane in Z order. Start with empty previous labels and used = 0. On success pass the provisional labels and count to the next scan. On false, grow parents to count + 1 preserving the prefix, then retry with the original used value. Both spans remain unchanged on false. Discard mutable state after an exception.

```csharp
public static bool TryLabelPlaneInto(
    Shape2 shape,
    ReadOnlySpan<byte> mask,
    ReadOnlySpan<uint> previous,
    int used,
    Span<uint> parents,
    Span<uint> labels,
    out int count)
public static bool TryLabelPlaneInto(
    Shape2 shape,
    ReadOnlySpan<byte> mask,
    ReadOnlySpan<ulong> previous,
    int used,
    Span<ulong> parents,
    Span<ulong> labels,
    out int count)
```

- `shape` — Plane height and width in pixels.
- `mask` — Active mask bytes, one per pixel.
- `previous` — Previous provisional label plane or an empty span at the start of this piece.
- `used` — Highest provisional label already issued in this piece. Start at zero.
- `parents` — Mutable union-find table, including entry zero for background.
- `labels` — Writable provisional labels, one per pixel.
- `count` — On success the new provisional count. On false the required capacity excludes background.

**Returns** True on success. False requests a larger parent table and leaves both outputs intact.

### `Native.UnaryInto`

Transform each sample into an equal-length destination.

```csharp
public static void UnaryInto(Unary op, ReadOnlySpan<float> src, Span<float> dst)
```

- `op` — Operation to apply in operand order.
- `src` — Active input samples in logical order, excluding pool capacity.
- `dst` — Writable result, disjoint from the inputs and workspace.

### `Native.UnpackMaskInto`

Unpack whole rows of native words to canonical 0/1 bytes. Width counts pixels.

```csharp
public static void UnpackMaskInto(ReadOnlySpan<ulong> words, ulong width, Span<byte> mask)
```

- `words` — Native UInt64 rows with X increasing from the least significant bit. Each row uses ceil(width/64) words.
- `width` — Logical pixels per row, excluding padding.
- `mask` — One writable byte per pixel. Results are zero or one.

### `Native.UpdateCovariance3`

Accumulate aligned XYZ samples into the running moment state.

```csharp
public static void UpdateCovariance3(
    ref Moments3 state,
    ReadOnlySpan<float> x,
    ReadOnlySpan<float> y,
    ReadOnlySpan<float> z)
```

- `state` — XYZ moment accumulator. Start with a zero-initialized value.
- `x` — X components, one per vector.
- `y` — Y components, one per vector.
- `z` — Z components, one per vector.

### `Native.Volume`

Measure foreground volume in cubic physical units. Each nonzero byte counts as one voxel.

```csharp
public static double Volume(ReadOnlySpan<byte> mask, Shape3 shape, Point3 spacing)
```

- `mask` — One byte per voxel, active span only.
- `shape` — Depth, height and width in voxels.
- `spacing` — Positive finite voxel sizes in XYZ order.

Measure foreground volume in cubic physical units directly from a packed mask.

```csharp
public static double Volume(ReadOnlySpan<ulong> mask, Shape3 shape, Point3 spacing)
```

- `mask` — Packed rows, low bit first, with zero high padding.
- `shape` — Logical depth, height and width in voxels.
- `spacing` — Positive finite voxel sizes in XYZ order.

### `Native.WindowWorkspaceBytes`

Return the total workspace in bytes needed to pin a window and describe its slabs to the native library. Use an eight-byte aligned loan, separate from all samples and scratch.

```csharp
public static int WindowWorkspaceBytes(int count)
```

- `count` — Number of independent slab descriptors.

### `Native.ZOrder`

Check plane coverage and order in one pass without modifying the input.

```csharp
public static ZSpan ZOrder(ReadOnlySpan<Point3> items)
```

- `items` — Finite XYZ points.

**Returns** Signed plane bounds and order after this call.

Check plane coverage and order in one pass without modifying the input.

```csharp
public static ZSpan ZOrder(ReadOnlySpan<Line3> items)
```

- `items` — Finite XYZ segments.

**Returns** Signed plane bounds and order after this call.

Check plane coverage and order in one pass without modifying the input.

```csharp
public static ZSpan ZOrder(ReadOnlySpan<Triangle> items)
```

- `items` — Finite XYZ triangles.

**Returns** Signed plane bounds and order after this call.

Check plane coverage and order in one pass without modifying the input.

```csharp
public static ZSpan ZOrder(ReadOnlySpan<CriticalPoint> items)
```

- `items` — Finite XYZ stationary points.

**Returns** Signed plane bounds and order after this call.

## Arithmetic

Pairwise Float32 arithmetic with optional scalar broadcasting.

- `Add` — Sum of both operands.
- `Subtract` — Left minus right.
- `Multiply` — Product of both operands.
- `DivideIeee` — IEEE division of left by right.
- `Minimum` — Smaller operand.
- `Maximum` — Larger operand.

## Axis

Spatial coordinate of the one-dimensional kernel.

- `X` — Horizontal coordinate.
- `Y` — Row coordinate.
- `Z` — Plane coordinate.

## BinaryFilter

Sequence of directional morphology passes.

- `Dilate` — Expand foreground.
- `Erode` — Shrink foreground.
- `Open` — Erode then dilate.
- `Close` — Dilate then erode.

## BinaryPass

A single directional pass in a separable binary morphology plan.

- `Before` — Number of preceding planes needed away from the boundary.
- `After` — Number of following planes needed away from the boundary.

### `BinaryPass.ApplyInto`

Filter one XY mask plane from the ordered inputs given by InputRange.

```csharp
public void ApplyInto(
    ulong depth,
    ulong height,
    ulong width,
    ulong z,
    ReadOnlySpan<Plane> planes,
    Span<byte> output)
```

- `depth` — Number of XY planes in the complete stack.
- `height` — Number of rows per plane.
- `width` — Logical pixels per row, excluding padding.
- `z` — Zero-based global Z of the first output plane.
- `planes` — Ordered borrowed XY planes covering the clipped input range. Each Z is global.
- `output` — Writable result for the active samples.

### `BinaryPass.ApplyPackedInto`

Filter one packed XY plane. Width counts pixels. Each Plane has height × ceil(width/64) active native UInt64 words with zero high padding.

```csharp
public void ApplyPackedInto(
    ulong depth,
    ulong height,
    ulong width,
    ulong z,
    ReadOnlySpan<Plane> planes,
    Span<ulong> output)
```

- `depth` — Number of XY planes in the complete stack.
- `height` — Number of rows per plane.
- `width` — Logical pixels per row, excluding padding.
- `z` — Zero-based global Z of the first output plane.
- `planes` — Ordered borrowed XY planes covering the clipped input range. Each Z is global.
- `output` — Writable result for the active samples.

### `BinaryPass.InputRange`

Get the first global Z and number of input planes clipped to the physical stack.

```csharp
public (ulong First, int Count) InputRange(ulong depth, ulong z)
```

- `depth` — Number of XY planes in the complete stack.
- `z` — Zero-based global Z of the first output plane.

## Boundary

Sampling rule at physical image edges. Interior seams always use real neighbors.

- `Zero` — Use exterior zeros.
- `Reflect` — Reflect with the edge repeated.
- `Mirror` — Reflect without repeating the edge.
- `Nearest` — Extend the nearest edge sample.
- `Periodic` — Repeat the image periodically. A wrapped Z halo requires full depth.
- `Constant` — Use the supplied constant, or zero when no fill value is specified.

## CriticalKind

Local curvature at a simultaneous zero of all three partials.

- `Unknown` — Unspecified polarity. The Hessian classifier never emits this value.
- `Maximum` — Negative definite Hessian.
- `Minimum` — Positive definite Hessian.
- `Saddle` — Mixed signs.
- `Degenerate` — At least one numerically zero eigenvalue.

## CriticalPoint

A subpixel stationary point with descending Hessian eigenvalues.

- `Position` — Global XYZ sample coordinates.
- `Largest` — Largest eigenvalue.
- `Middle` — Middle eigenvalue.
- `Smallest` — Smallest eigenvalue.
- `Kind` — Local curvature classification.

### `CriticalPoint constructor`

A subpixel stationary point with descending Hessian eigenvalues.

```csharp
public readonly record struct CriticalPoint(
    Point3 Position,
    double Largest,
    double Middle,
    double Smallest,
    CriticalKind Kind)
```

- `Position` — Global XYZ sample coordinates.
- `Largest` — Largest eigenvalue.
- `Middle` — Middle eigenvalue.
- `Smallest` — Smallest eigenvalue.
- `Kind` — Local curvature classification.

## CriticalPoint2

A stationary point in a plane, with descending curvature eigenvalues.

- `Position` — Subpixel XY coordinates.
- `Largest` — Larger Hessian eigenvalue.
- `Smallest` — Smaller Hessian eigenvalue.
- `Kind` — Local curvature classification.

### `CriticalPoint2 constructor`

A stationary point in a plane, with descending curvature eigenvalues.

```csharp
public readonly record struct CriticalPoint2(
    Point2 Position,
    double Largest,
    double Smallest,
    CriticalKind Kind)
```

- `Position` — Subpixel XY coordinates.
- `Largest` — Larger Hessian eigenvalue.
- `Smallest` — Smaller Hessian eigenvalue.
- `Kind` — Local curvature classification.

## DistanceScratch

Describe the workspace for signed distances using the field length in elements, line storage in bytes and its alignment.

- `FieldLength` — Number of double elements required in the distance field.
- `LineBytes` — Total line workspace in bytes, including any external plane table.
- `LineAlignment` — Required alignment of the line buffer in bytes.

### `DistanceScratch constructor`

Describe the workspace for signed distances using the field length in elements, line storage in bytes and its alignment.

```csharp
public readonly record struct DistanceScratch(int FieldLength, int LineBytes, int LineAlignment)
```

- `FieldLength` — Number of double elements required in the distance field.
- `LineBytes` — Total line workspace in bytes, including any external plane table.
- `LineAlignment` — Required alignment of the line buffer in bytes.

## ExtremaBatch

Progress through a volume or cell layer.

- `Written` — Number of initialized points.
- `NextCell` — Continuation on the same input or null on completion.

### `ExtremaBatch constructor`

Progress through a volume or cell layer.

```csharp
public readonly record struct ExtremaBatch(int Written, ulong? NextCell)
```

- `Written` — Number of initialized points.
- `NextCell` — Continuation on the same input or null on completion.

## FftPlan

Reusable single-precision FFT. Shapes are ZYX, spectra are unshifted real/imaginary float pairs. One complex sample occupies two consecutive floats (eight bytes), compatible with native-endian NumPy complex64. Span lengths count floats. Z columns count complex samples per plane. Forward is unscaled and inverse is normalized. Supply disjoint active spans and independent scratch per concurrent call.

- `ForwardScratchLength` — Required float elements for a forward call.
- `InverseScratchLength` — Required float elements for a preserving inverse or in-place inverse Z. A preserving real inverse includes one packed spectrum.
- `ConsumeScratchLength` — Required float elements for a real inverse that consumes the packed input.

- [ComplexXY](#fftplancomplexxy) · [ComplexXYZ](#fftplancomplexxyz) · [ComplexZ](#fftplancomplexz) · [Dispose](#fftplandispose) · [ForwardInPlace](#fftplanforwardinplace)
- [ForwardInto](#fftplanforwardinto) · [ForwardZInPlace](#fftplanforwardzinplace) · [InverseConsume](#fftplaninverseconsume) · [InverseInPlace](#fftplaninverseinplace) · [InverseInto](#fftplaninverseinto)
- [InverseZInPlace](#fftplaninversezinplace) · [RealXY](#fftplanrealxy) · [RealXYZ](#fftplanrealxyz)

### `FftPlan.ComplexXY`

Prepare forward and inverse Fourier transforms of a complex XY plane with a full spectrum.

```csharp
public static FftPlan ComplexXY(int height, int width)
```

- `height` — Number of rows per plane.
- `width` — Logical pixels per row, excluding padding.

### `FftPlan.ComplexXYZ`

Prepare forward and inverse Fourier transforms of a complex volume with a full spectrum.

```csharp
public static FftPlan ComplexXYZ(Shape3 shape)
```

- `shape` — Logical depth, height and width in pixels, including planes outside this call.

### `FftPlan.ComplexZ`

Prepare a complex Fourier transform along Z for tiles spanning the full depth.

```csharp
public static FftPlan ComplexZ(int depth)
```

- `depth` — Number of XY planes in the complete stack.

### `FftPlan.Dispose`

Release native planning data after outstanding calls finish.

```csharp
public void Dispose()
```

### `FftPlan.ForwardInPlace`

Transform an exclusive complex XY or XYZ buffer in place.

```csharp
public void ForwardInPlace(Span<float> data, Span<float> scratch)
```

- `data` — Exclusive interleaved pairs of real and imaginary floats, overwritten in place.
- `scratch` — Disjoint float workspace of at least ForwardScratchLength elements.

### `FftPlan.ForwardInto`

Compute the Fourier spectrum of a plane or volume while preserving the spatial input.

```csharp
public void ForwardInto(ReadOnlySpan<float> src, Span<float> dst, Span<float> scratch)
```

- `src` — Spatial samples in the real or complex layout of this plan.
- `dst` — Unshifted complex pairs. For a real transform store width / 2 + 1 pairs per row.
- `scratch` — Disjoint float workspace of at least ForwardScratchLength elements.

### `FftPlan.ForwardZInPlace`

Transform a dense depth × columns complex tile in place.

```csharp
public void ForwardZInPlace(Span<float> data, Span<float> scratch)
```

- `data` — Exclusive interleaved pairs of real and imaginary floats, overwritten in place.
- `scratch` — Disjoint float workspace of at least ForwardScratchLength elements.

Compute a forward Fourier transform along Z in place across consecutive slabs. Z starts at zero. ByteLength must be a positive multiple of 8 × columns. Use Native.PlaneWorkspaceBytes for table size.

```csharp
public void ForwardZInPlace(
    ReadOnlySpan<Plane> slabs,
    int columns,
    Span<float> scratch,
    Span<byte> planeWorkspace = default)
```

- `slabs` — Exclusive consecutive complex slabs spanning all planned Z positions. The first Z is zero.
- `columns` — Complex samples per plane. Each column spans the complete Z axis.
- `scratch` — Disjoint float workspace of at least ForwardScratchLength elements.
- `planeWorkspace` — Aligned bytes from PlaneWorkspaceBytes for the descriptor count. Omit only when the query returns zero.

### `FftPlan.InverseConsume`

Invert a real XY or XYZ transform, overwriting the packed spectrum.

```csharp
public void InverseConsume(Span<float> src, Span<float> dst, Span<float> scratch)
```

- `src` — Packed spectrum overwritten during inversion.
- `dst` — Normalized spatial samples, real or complex according to the plan.
- `scratch` — Disjoint float workspace of at least ConsumeScratchLength elements.

### `FftPlan.InverseInPlace`

Invert an exclusive complex XY or XYZ spectrum in place.

```csharp
public void InverseInPlace(Span<float> data, Span<float> scratch)
```

- `data` — Exclusive interleaved pairs of real and imaginary floats, overwritten in place.
- `scratch` — Disjoint float workspace of at least InverseScratchLength elements.

### `FftPlan.InverseInto`

Reconstruct the spatial image or volume while preserving the input spectrum. Packed spectra must be Hermitian-compatible.

```csharp
public void InverseInto(ReadOnlySpan<float> src, Span<float> dst, Span<float> scratch)
```

- `src` — Unshifted spectrum in real/imaginary pairs.
- `dst` — Normalized spatial samples, real or complex according to the plan.
- `scratch` — Disjoint float workspace of at least InverseScratchLength elements.

### `FftPlan.InverseZInPlace`

Invert a dense depth × columns complex tile in place.

```csharp
public void InverseZInPlace(Span<float> data, Span<float> scratch)
```

- `data` — Exclusive interleaved pairs of real and imaginary floats, overwritten in place.
- `scratch` — Disjoint float workspace of at least InverseScratchLength elements.

Compute the inverse Fourier transform along Z in place across consecutive slabs, dividing by the planned depth.

```csharp
public void InverseZInPlace(
    ReadOnlySpan<Plane> slabs,
    int columns,
    Span<float> scratch,
    Span<byte> planeWorkspace = default)
```

- `slabs` — Exclusive consecutive complex slabs spanning all planned Z positions. The first Z is zero.
- `columns` — Complex samples per plane. Each column spans the complete Z axis.
- `scratch` — Disjoint float workspace of at least InverseScratchLength elements.
- `planeWorkspace` — Aligned bytes from PlaneWorkspaceBytes for the descriptor count. Omit only when the query returns zero.

### `FftPlan.RealXY`

Prepare a Fourier transform between a real XY plane and its packed spectrum of height × (width/2 + 1) complex bins.

```csharp
public static FftPlan RealXY(int height, int width)
```

- `height` — Number of rows per plane.
- `width` — Logical pixels per row, excluding padding.

### `FftPlan.RealXYZ`

Prepare a Fourier transform between a real volume and its complex spectrum packed along X. Supply original spatial dimensions.

```csharp
public static FftPlan RealXYZ(Shape3 shape)
```

- `shape` — Logical depth, height and width in pixels, including planes outside this call.

## GaussianPass

Reusable one-dimensional Float32 weights. Plan once before renting image buffers.

- `IsIdentity` — True if the host can forward the source and skip the pass.
- `Radius` — Required input support on each side of the output sample.
- `Taps` — Normalized Float32 weights, empty when the pass is an identity.

## Hdf5Options

Choose compression, byte shuffling and synchronization for a new HDF5 dataset. Deflate 0 disables compression, 1–9 select a level. Shuffle reorders bytes before compression. Sync requests a file barrier on finish.

- `Deflate` — Compression level from 1 to 9, or zero to disable.
- `Shuffle` — Reorder sample bytes before compression.
- `Sync` — Request a file synchronization barrier at finish.

### `Hdf5Options constructor`

Choose compression, byte shuffling and synchronization for a new HDF5 dataset. Deflate 0 disables compression, 1–9 select a level. Shuffle reorders bytes before compression. Sync requests a file barrier on finish.

```csharp
public readonly record struct Hdf5Options(int Deflate = 0, bool Shuffle = false, bool Sync = false)
```

- `Deflate` — Compression level from 1 to 9, or zero to disable.
- `Shuffle` — Reorder sample bytes before compression.
- `Sync` — Request a file synchronization barrier at finish.

## Hdf5Reader

One read-only numeric dataset in an existing local HDF5 file.

- `Shape` — Logical dimensions, last axis fastest.
- `Chunks` — Storage block dimensions, empty for contiguous.
- `DataType` — Exact managed scalar accepted by ReadInto.

### `Hdf5Reader constructor`

Open a local dataset such as /entry/data.

```csharp
public Hdf5Reader(string path, string dataset, int maxChunkBytes = 64 << 20)
```

- `path` — Local filesystem path.
- `dataset` — Dataset name within the HDF5 file, such as /entry/data.
- `maxChunkBytes` — Upper bound in bytes for a decoded storage chunk.

### `Hdf5Reader.Dispose`

Release the dataset and file.

```csharp
public void Dispose()
```

### `Hdf5Reader.ReadInto`

Read a packed logical region. Discard the destination after I/O errors.

```csharp
public void ReadInto<T>(
    ReadOnlySpan<ulong> origin,
    ReadOnlySpan<ulong> count,
    Span<T> dst) where T : unmanaged
```

- `origin` — Zero-based start on each dataset axis, in storage order.
- `count` — Positive length along each dataset axis. The product gives the sample count.
- `dst` — Writable result, disjoint from the inputs and workspace.

## Hdf5Writer

Create one staged HDF5 file. Finish explicitly before disposal to keep it.

### `Hdf5Writer.Create`

Create a typed dataset with optional chunks. The target must be new.

```csharp
public static Hdf5Writer Create<T>(
    string path,
    string dataset,
    ReadOnlySpan<ulong> shape,
    ReadOnlySpan<ulong> chunks = default,
    Hdf5Options options = default,
    int maxChunkBytes = 64 << 20) where T : unmanaged
```

- `path` — Local filesystem path.
- `dataset` — Dataset name within the HDF5 file, such as /entry/data.
- `shape` — Dataset lengths in storage order, fastest dimension last.
- `chunks` — Storage chunk extents in dataset order. Omit for contiguous storage.
- `options` — Creation options applied to the entire file.
- `maxChunkBytes` — Upper bound in bytes for a decoded storage chunk.

### `Hdf5Writer.Dispose`

Abort unfinished output and release the handle.

```csharp
public void Dispose()
```

### `Hdf5Writer.Finish`

Finalize and publish without replacing an existing file.

```csharp
public void Finish()
```

### `Hdf5Writer.Write`

Write a packed region, preserving previously written neighbors.

```csharp
public void Write<T>(
    ReadOnlySpan<ulong> origin,
    ReadOnlySpan<ulong> count,
    ReadOnlySpan<T> src) where T : unmanaged
```

- `origin` — Zero-based start on each dataset axis, in storage order.
- `count` — Positive length along each dataset axis. The product gives the sample count.
- `src` — Active input samples in logical order, excluding pool capacity.

## HessianResponse

Scale-normalized score from six symmetric Hessian components.

- `Blob` — Absolute Hessian determinant.
- `Tube` — Product of the two smaller absolute eigenvalues divided by the stabilized largest.
- `Sheet` — Product of largest and smallest absolute eigenvalues divided by the stabilized middle.

## HistogramView

Borrowed histogram coordinates and counts. Keep both spans unchanged during each synchronous call. Rust validates them on each use.

### `HistogramView.Explicit`

Describe a histogram with one increasing, finite coordinate per count, including empty bins.

```csharp
public static HistogramView Explicit(ReadOnlySpan<double> keys, ReadOnlySpan<ulong> counts)
```

- `keys` — Increasing sparse sample coordinates corresponding to counts.
- `counts` — Population of each histogram bin in coordinate order.

### `HistogramView.Integer`

Describe a histogram with consecutive integer bin coordinates in the exact Double range ±2⁵³.

```csharp
public static HistogramView Integer(long first, ReadOnlySpan<ulong> counts)
```

- `first` — Coordinate represented by the first count.
- `counts` — Population of each histogram bin in coordinate order.

### `HistogramView.Uniform`

Describe equally spaced histogram bins with finite, increasing coordinates first + i * step.

```csharp
public static HistogramView Uniform(double first, double step, ReadOnlySpan<ulong> counts)
```

- `first` — Coordinate represented by the first count.
- `step` — Positive spacing between successive bin coordinates.
- `counts` — Population of each histogram bin in coordinate order.

## Interpolation

Spatial sampling between grid locations.

- `Nearest` — Select the closest grid point.
- `Linear` — Interpolate between adjacent grid points.

## IntersectionBatch

Progress through two primitive lists in left-major order.

- `Written` — Number of intersections in the output prefix.
- `NextPair` — Continuation on the same inputs or null on completion.

### `IntersectionBatch constructor`

Progress through two primitive lists in left-major order.

```csharp
public readonly record struct IntersectionBatch(int Written, ulong? NextPair)
```

- `Written` — Number of intersections in the output prefix.
- `NextPair` — Continuation on the same inputs or null on completion.

## Line2

A finite straight segment in the plane.

- `A` — First endpoint.
- `B` — Second endpoint.

### `Line2 constructor`

A finite straight segment in the plane.

```csharp
public readonly record struct Line2(Point2 A, Point2 B)
```

- `A` — First endpoint.
- `B` — Second endpoint.

## Line3

A finite straight segment in space.

- `A` — First endpoint.
- `B` — Second endpoint.

### `Line3 constructor`

A finite straight segment in space.

```csharp
public readonly record struct Line3(Point3 A, Point3 B)
```

- `A` — First endpoint.
- `B` — Second endpoint.

## Logic

Byte operations on equal-length inputs.

- `And` — Bitwise intersection.
- `Or` — Bitwise union.
- `Xor` — Bitwise exclusive or.
- `Difference` — One for a nonzero left sample and a zero right sample.

## MeshBatch

Progress through one pair of planes. Process the written prefix before resuming.

- `Written` — Number of triangles written.
- `NextCell` — First unprocessed cell on this pair, or null when complete.

### `MeshBatch constructor`

Progress through one pair of planes. Process the written prefix before resuming.

```csharp
public readonly record struct MeshBatch(int Written, ulong? NextCell)
```

- `Written` — Number of triangles written.
- `NextCell` — First unprocessed cell on this pair, or null when complete.

## Moments3

Running XYZ sums and symmetric products for covariance.

- `Count` — Number of accumulated samples.
- `X` — Accumulated X component.
- `Y` — Accumulated Y component.
- `Z` — Accumulated Z component.
- `XX` — Accumulated XX product.
- `XY` — Accumulated XY product.
- `XZ` — Accumulated XZ product.
- `YY` — Accumulated YY product.
- `YZ` — Accumulated YZ product.
- `ZZ` — Accumulated ZZ product.

## NeighborhoodOp

Choose a rank or morphological operation for a flat neighborhood.

- `Median` — Middle sample of the ordered footprint.
- `Minimum` — Smallest sampled value.
- `Maximum` — Largest sampled value.
- `Dilation` — Maximum over reflected offsets.
- `Opening` — Erosion followed by dilation.
- `Closing` — Dilation followed by erosion.
- `WhiteTophat` — Subtract the opening from the input.
- `BlackTophat` — Subtract the input from its closing.

## Plane

Describe a borrowed XY plane at global index Z. The three-argument constructor starts at byte zero.

- `Z` — Zero-based global plane coordinate.
- `Storage` — Caller-owned storage, retained until the last consumer finishes.
- `ByteLength` — Active length in bytes, excluding unused pool capacity.
- `ByteOffset` — First active byte in the owner, independent of global Z.

### `Plane constructor`

Describe a borrowed XY plane at global index Z. The three-argument constructor starts at byte zero.

```csharp
public readonly record struct Plane(ulong Z, byte[] Storage, int ByteLength)
```

- `Z` — Zero-based global plane coordinate.
- `Storage` — Caller-owned storage, retained until the last consumer finishes.
- `ByteLength` — Active length in bytes, excluding unused pool capacity.

Borrow a plane within a larger buffer using ByteOffset and ByteLength to identify its active bytes.

```csharp
public Plane(ulong Z, byte[] Storage, int ByteOffset, int ByteLength)
```

- `Z` — Global index of the first plane.
- `Storage` — Caller-owned array retained until the operation completes.
- `ByteOffset` — First byte of this plane in Storage.
- `ByteLength` — Number of active bytes starting at ByteOffset.

## PlaneBoundary

Exterior used at physical X and Y edges. Supply real Z neighbors across partitions.

- `Zero` — Use zero outside the domain.
- `Replicate` — Repeat the closest edge sample.
- `Reflect` — Reflect with the edge repeated.
- `Mirror` — Reflect without repeating the edge.
- `Periodic` — Repeat the image periodically.
- `Constant` — Use the supplied constant.

## Point2

A Cartesian location in a plane.

- `X` — Column coordinate.
- `Y` — Row coordinate.

### `Point2 constructor`

A Cartesian location in a plane.

```csharp
public readonly record struct Point2(double X, double Y)
```

- `X` — Column coordinate.
- `Y` — Row coordinate.

## Point3

A Cartesian location in voxel coordinates.

- `X` — Column coordinate.
- `Y` — Row coordinate.
- `Z` — Plane coordinate.

### `Point3 constructor`

A Cartesian location in voxel coordinates.

```csharp
public readonly record struct Point3(double X, double Y, double Z)
```

- `X` — Column coordinate.
- `Y` — Row coordinate.
- `Z` — Plane coordinate.

## Projection

Sample transformation before projection accumulation.

- `Identity` — Accumulate the sample directly.
- `Abs` — Absolute value.
- `Square` — Square of the sample.
- `SqrtAbs` — Square root of the absolute value.
- `LogAbs` — Natural logarithm of one plus the absolute value.

## RandomGenerator

A caller-owned simulation stream. Reuse across consecutive spans. Give each worker its own generator. A fixed seed reproduces the same ordered calls on a given build.

### `RandomGenerator constructor`

Start a new simulation with an automatically chosen seed.

```csharp
public RandomGenerator()
```

Create a seeded random generator for a reproducible sequence of noise samples.

```csharp
public RandomGenerator(ulong seed)
```

- `seed` — Seed for the ordered random sequence.

## Relation

Pairwise comparison for a byte mask.

- `Equal` — Equal operands.
- `NotEqual` — Unequal operands.
- `Less` — Left is strictly smaller.
- `LessEqual` — Left is at most right.
- `Greater` — Left is strictly larger.
- `GreaterEqual` — Left is at least right.

## Shape2

Specify the positive dimensions of a plane in height, width order. X is contiguous.

- `Height` — Rows along Y.
- `Width` — Contiguous samples per row along X.

### `Shape2 constructor`

Specify the positive dimensions of a plane in height, width order. X is contiguous.

```csharp
public readonly record struct Shape2(ulong Height, ulong Width)
```

- `Height` — Rows along Y.
- `Width` — Contiguous samples per row along X.

## Shape3

Specify the positive dimensions of a volume in depth, height, width order. X is contiguous.

- `Depth` — Number of planes along Z.
- `Height` — Rows per plane along Y.
- `Width` — Contiguous samples per row along X.

### `Shape3 constructor`

Specify the positive dimensions of a volume in depth, height, width order. X is contiguous.

```csharp
public readonly record struct Shape3(ulong Depth, ulong Height, ulong Width)
```

- `Depth` — Number of planes along Z.
- `Height` — Rows per plane along Y.
- `Width` — Contiguous samples per row along X.

## Statistics

Mergeable scalar summary using a centered sum of squares.

- `Count` — Number of accumulated samples.
- `Min` — Smallest observed sample.
- `Max` — Largest observed sample.
- `Sum` — Sum of the samples.
- `Mean` — Running arithmetic mean.
- `Centered` — Sum of squared deviations from the mean.
- `Variance` — Sample variance with denominator Count minus one, or zero below two samples.
- `StdDev` — Square root of the sample variance.

## SurfaceFace

One physical boundary of the measured image.

- `MinX` — First column.
- `MaxX` — Last column.
- `MinY` — First row.
- `MaxY` — Last row.
- `MinZ` — First plane.
- `MaxZ` — Last plane.

## TensorKeypointPlan

Group the Gaussian passes for initial smoothing and integration shared by the tensor components.

- `Initial` — Smoothing pass applied before differentiation.
- `Integration` — Smoothing pass applied to each gradient product.
- `SourceRadius` — Source planes required on each side, including gradient and local selection.

### `TensorKeypointPlan constructor`

Group the Gaussian passes for initial smoothing and integration shared by the tensor components.

```csharp
public readonly record struct TensorKeypointPlan(GaussianPass Initial, GaussianPass Integration)
```

- `Initial` — Smoothing pass applied before differentiation.
- `Integration` — Smoothing pass applied to each gradient product.

## TensorResponse

Corner score from a symmetric structure tensor.

- `Harris` — Determinant minus k times the cubed trace.
- `Forstner` — Determinant divided by trace above the trace cutoff.

## TiffFinished

Report the page count, file length and BigTIFF flag of a completed TIFF file.

- `Pages` — Number of physical pages written.
- `Bytes` — Byte length of the result.
- `Big` — Nonzero for BigTIFF.

### `TiffFinished constructor`

Report the page count, file length and BigTIFF flag of a completed TIFF file.

```csharp
public readonly record struct TiffFinished(ulong Pages, ulong Bytes, ulong Big)
```

- `Pages` — Number of physical pages written.
- `Bytes` — Byte length of the result.
- `Big` — Nonzero for BigTIFF.

## TiffLayout

Describe the dimensions and native interleaved sample layout of a TIFF page. Format 1 unsigned, 2 signed, 3 IEEE.

- `Width` — Number of pixel columns.
- `Height` — Number of pixel rows.
- `Bits` — Bits per channel sample.
- `Format` — One for unsigned, two for signed, three for floating point.
- `Channels` — Interleaved samples per pixel.

### `TiffLayout constructor`

Describe the dimensions and native interleaved sample layout of a TIFF page. Format 1 unsigned, 2 signed, 3 IEEE.

```csharp
public readonly record struct TiffLayout(uint Width, uint Height, uint Bits, uint Format, uint Channels)
```

- `Width` — Number of pixel columns.
- `Height` — Number of pixel rows.
- `Bits` — Bits per channel sample.
- `Format` — One for unsigned, two for signed, three for floating point.
- `Channels` — Interleaved samples per pixel.

## TiffOptions

Choose the file format, byte order and compression for a new TIFF file. Variant 0 auto, 1 Classic, 2 Big. Byte order 0 native, 1 little, 2 big. Compression 0 or 1 raw, 5 LZW, 8 Deflate. Rows 0 targets 256 KiB strips. DeflateLevel selects 1 through 9, or 0 for the codec default.

- `Variant` — Zero for automatic, one for Classic or two for BigTIFF.
- `ByteOrder` — Zero for native, one for little endian or two for big endian.
- `Compression` — Compression tag. Use one for raw, five for LZW or eight for Deflate.
- `Rows` — Rows per strip. Zero selects automatic strip sizing on write.
- `Resolution` — Pixels per physical unit on X and Y.
- `DeflateLevel` — Deflate level from 1 to 9 or zero for the codec default.

### `TiffOptions constructor`

Choose the file format, byte order and compression for a new TIFF file. Variant 0 auto, 1 Classic, 2 Big. Byte order 0 native, 1 little, 2 big. Compression 0 or 1 raw, 5 LZW, 8 Deflate. Rows 0 targets 256 KiB strips. DeflateLevel selects 1 through 9, or 0 for the codec default.

```csharp
public readonly record struct TiffOptions(
    uint Variant,
    uint ByteOrder,
    uint Compression,
    uint Rows,
    TiffResolution Resolution = default,
    uint DeflateLevel = 0)
```

- `Variant` — Zero for automatic, one for Classic or two for BigTIFF.
- `ByteOrder` — Zero for native, one for little endian or two for big endian.
- `Compression` — Compression tag. Use one for raw, five for LZW or eight for Deflate.
- `Rows` — Rows per strip. Zero selects automatic strip sizing on write.
- `Resolution` — Pixels per physical unit on X and Y.
- `DeflateLevel` — Deflate level from 1 to 9 or zero for the codec default.

Choose TIFF output settings for a file without resolution tags.

```csharp
public TiffOptions(uint variant, uint byteOrder, uint compression, uint rows)
```

- `variant` — Zero selects automatically, one forces Classic TIFF and two forces BigTIFF.
- `byteOrder` — Zero uses native order, one little endian and two big endian.
- `compression` — Zero or one for raw, five for LZW or eight for Deflate.
- `rows` — Rows per strip. Zero targets 256 KiB strips.

## TiffPageInfo

Describe one physical TIFF page, its effective tag values and its eligibility for decoding. See tiff/include/tiff.h for flags.

- `Layout` — Decoded page dimensions and sample layout.
- `Resolution` — Pixels per physical unit on X and Y.
- `Big` — Nonzero for BigTIFF.
- `ByteOrder` — Zero for native, one for little endian or two for big endian.
- `Compression` — Compression tag. Use one for raw, five for LZW or eight for Deflate.
- `Photometric` — TIFF photometric interpretation code.
- `Planar` — TIFF planar configuration code.
- `Orientation` — TIFF orientation tag for this physical page.
- `Predictor` — TIFF predictor tag applied before compression.
- `Rows` — Rows per strip. Zero selects automatic strip sizing on write.
- `TileWidth` — Tile width in pixels.
- `TileHeight` — Tile height in pixels.
- `Flags` — Bit flags describing the storage layout.
- `Status` — Eligibility code for decoding this page.
- `Bytes` — Byte length of the result.
- `DescriptionBytes` — Length of the image description in bytes.
- `EncodedMax` — Largest encoded block in bytes.
- `DecodedMax` — Largest decoded block in bytes.
- `Spacing` — Reported spacing between planes.
- `ScaleX` — Reported pixel scale along X.
- `ScaleY` — Reported pixel scale along Y.
- `ScaleZ` — Reported pixel scale along Z.

### `TiffPageInfo constructor`

Describe one physical TIFF page, its effective tag values and its eligibility for decoding. See tiff/include/tiff.h for flags.

```csharp
public readonly record struct TiffPageInfo(
    TiffLayout Layout,
    TiffResolution Resolution,
    uint Big,
    uint ByteOrder,
    uint Compression,
    uint Photometric,
    uint Planar,
    uint Orientation,
    uint Predictor,
    uint Rows,
    uint TileWidth,
    uint TileHeight,
    uint Flags,
    uint Status,
    ulong Bytes,
    ulong DescriptionBytes,
    ulong EncodedMax,
    ulong DecodedMax,
    double Spacing,
    double ScaleX,
    double ScaleY,
    double ScaleZ)
```

- `Layout` — Decoded page dimensions and sample layout.
- `Resolution` — Pixels per physical unit on X and Y.
- `Big` — Nonzero for BigTIFF.
- `ByteOrder` — Zero for native, one for little endian or two for big endian.
- `Compression` — Compression tag. Use one for raw, five for LZW or eight for Deflate.
- `Photometric` — TIFF photometric interpretation code.
- `Planar` — TIFF planar configuration code.
- `Orientation` — TIFF orientation tag for this physical page.
- `Predictor` — TIFF predictor tag applied before compression.
- `Rows` — Rows per strip. Zero selects automatic strip sizing on write.
- `TileWidth` — Tile width in pixels.
- `TileHeight` — Tile height in pixels.
- `Flags` — Bit flags describing the storage layout.
- `Status` — Eligibility code for decoding this page.
- `Bytes` — Byte length of the result.
- `DescriptionBytes` — Length of the image description in bytes.
- `EncodedMax` — Largest encoded block in bytes.
- `DecodedMax` — Largest decoded block in bytes.
- `Spacing` — Reported spacing between planes.
- `ScaleX` — Reported pixel scale along X.
- `ScaleY` — Reported pixel scale along Y.
- `ScaleZ` — Reported pixel scale along Z.

## TiffReader

One open file. Reads are synchronous and address physical pages.

- `PageCount` — Number of top-level IFDs.

### `TiffReader constructor`

Open a TIFF file for reading with independent limits on page and block sizes. Tiles need an extra page.

```csharp
public TiffReader(
    string path,
    ulong pageBytes = 1UL << 30,
    ulong blockBytes = 64UL << 20,
    bool allowTiles = false)
```

- `path` — Local filesystem path.
- `pageBytes` — Maximum decoded page length in bytes.
- `blockBytes` — Maximum decoded strip or tile size in bytes.
- `allowTiles` — Permit supported tiled pages when true.

### `TiffReader.Description`

Return the optional image description. Allocates only when requested.

```csharp
public string? Description(ulong index)
```

- `index` — Zero-based physical page index.

### `TiffReader.Dispose`

Release the file. Safe to repeat.

```csharp
public void Dispose()
```

### `TiffReader.PageInfo`

Inspect tags and read eligibility without decoding pixels.

```csharp
public TiffPageInfo PageInfo(ulong index)
```

- `index` — Zero-based physical page index.

### `TiffReader.ReadPageInto`

Fill exactly one active page. Discard its contents on error.

```csharp
public void ReadPageInto(ulong index, TiffLayout layout, Span<byte> active)
```

- `index` — Zero-based physical page index.
- `layout` — Exact dimensions, channels and sample representation for this page.
- `active` — Exactly one page of packed, interleaved native-order samples.

## TiffResolution

Specify the horizontal and vertical pixel densities as rational numbers of pixels per unit. A zero denominator means unavailable.

- `Xn` — X resolution numerator.
- `Xd` — X resolution denominator. Zero means unavailable.
- `Yn` — Y resolution numerator.
- `Yd` — Y resolution denominator. Zero means unavailable.
- `Unit` — TIFF resolution unit code.

### `TiffResolution constructor`

Specify the horizontal and vertical pixel densities as rational numbers of pixels per unit. A zero denominator means unavailable.

```csharp
public readonly record struct TiffResolution(uint Xn, uint Xd, uint Yn, uint Yd, uint Unit)
```

- `Xn` — X resolution numerator.
- `Xd` — X resolution denominator. Zero means unavailable.
- `Yn` — Y resolution numerator.
- `Yd` — Y resolution denominator. Zero means unavailable.
- `Unit` — TIFF resolution unit code.

## TiffWriter

Exclusive TIFF writer. Always call Finish after the last page.

### `TiffWriter constructor`

Create a staged file in the destination directory.

```csharp
public TiffWriter(string path, TiffOptions options = default)
```

- `path` — Local filesystem path.
- `options` — Creation options applied to the entire file.

### `TiffWriter.Abort`

Close without finalizing. Only staged files are removed.

```csharp
public void Abort()
```

### `TiffWriter.CreateDirect`

Create an immediately visible new file in a private directory.

```csharp
public static TiffWriter CreateDirect(string path, TiffOptions options = default)
```

The caller owns cleanup of partial files on any failure, including creation, abort and disposal. Existing files are never replaced.

- `path` — Local filesystem path.
- `options` — Creation options applied to the entire file.

### `TiffWriter.Dispose`

Close and discard any staging file. Direct files remain. Safe to repeat.

```csharp
public void Dispose()
```

### `TiffWriter.Finish`

Finalize and close, installing staged files. Consumes the handle even on error.

```csharp
public TiffFinished Finish()
```

### `TiffWriter.WritePage`

Append a complete native-order page without retaining its span.

```csharp
public void WritePage(TiffLayout layout, ReadOnlySpan<byte> active, string description = "")
```

- `layout` — Exact dimensions, channels and sample representation for this page.
- `active` — Exactly one page of packed, interleaved native-order samples.
- `description` — Optional image description stored with this page.

## Triangle

One ordered triangle in an isosurface, stored as nine consecutive doubles.

- `A` — First vertex.
- `B` — Second vertex in winding order.
- `C` — Third vertex in winding order.

### `Triangle constructor`

One ordered triangle in an isosurface, stored as nine consecutive doubles.

```csharp
public readonly record struct Triangle(Point3 A, Point3 B, Point3 C)
```

- `A` — First vertex.
- `B` — Second vertex in winding order.
- `C` — Third vertex in winding order.

## Unary

Pointwise Float32 transform.

- `Abs` — Absolute value.
- `Square` — Square of the sample.
- `Sqrt` — Square root.
- `Log` — Natural logarithm.

## ZSpan

Range of planes touched before clipping, with the order of the input batch.

- `FirstPlane` — Lowest touched plane. Both bounds are zero for an empty batch.
- `EndPlane` — One beyond the greatest touched plane, including long segments and faces.
- `IsSorted` — True if the first touched planes are nondecreasing.

### `ZSpan constructor`

Range of planes touched before clipping, with the order of the input batch.

```csharp
public readonly record struct ZSpan(long FirstPlane, long EndPlane, bool IsSorted)
```

- `FirstPlane` — Lowest touched plane. Both bounds are zero for an empty batch.
- `EndPlane` — One beyond the greatest touched plane, including long segments and faces.
- `IsSorted` — True if the first touched planes are nondecreasing.

## ZarrAccess

File policy for full Zarr key replacements. No directory barrier.

- `ReadOnly` — Reject writes.
- `Close` — Close the staged file before renaming it.
- `SyncAll` — Sync the staged file before closing and renaming it.

## ZarrArray

One existing local Zarr v3 array. Use a separate handle per worker.

- `Shape` — Logical dimensions, last axis fastest.
- `Chunks` — Full padded storage block dimensions.
- `Fill` — Native bytes for one absent sample.
- `ChunkBytes` — Exact active byte length required per transfer.
- `Direct` — True for native raw blocks.
- `DataType` — Zarr data type name.
- `Metadata` — Original zarr.json including application attributes.

### `ZarrArray constructor`

Open the array directory itself, for example scan.zarr/0.

```csharp
public ZarrArray(string path, ZarrAccess access = ZarrAccess.ReadOnly, int maxChunkBytes = 64 << 20)
```

- `path` — Local filesystem path.
- `access` — Open for reading or allow replacement of full chunks.
- `maxChunkBytes` — Upper bound in bytes for a decoded storage chunk.

### `ZarrArray.Dispose`

Release the array plan.

```csharp
public void Dispose()
```

### `ZarrArray.ReadChunkInto`

Read a full native-order block including edge padding. Discard on failure.

```csharp
public void ReadChunkInto(ReadOnlySpan<ulong> indices, Span<byte> destination)
```

- `indices` — Zero-based storage chunk coordinates in dataset axis order.
- `destination` — Writable native-order bytes for a complete block including edge padding.

### `ZarrArray.WriteChunk`

Replace a full key from a native-order block including edge padding.

```csharp
public void WriteChunk(ReadOnlySpan<ulong> indices, ReadOnlySpan<byte> source)
```

- `indices` — Zero-based storage chunk coordinates in dataset axis order.
- `source` — Native-order bytes for a complete block including edge padding.
