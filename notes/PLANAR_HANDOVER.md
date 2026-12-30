# Planar integration prompts for numerical API 11

## qim3d

Work in qim3d. Treat ChunkProcessing as read-only. Test the current
0.2.0 development Python wrapper and matching native binary together.
Record both paths and the source revision. Require `API_REVISION >= 11`
and successful `open_backend()` for this new dispatch. Keep original,
auto and require behavior. Retain the public API, dtype and boundary
defaults and existing fallbacks. Keep calls on complete NumPy arrays.

Use genuine YX arrays for 2D and preserve the rank of singleton ZYX.
Start with filters, `gradient2_into`, `hessian2_into`, `sobel2_into`,
`structure_tensor_into`, `label_into`, `edit_into`, distances, sampling
and `fft_plan((h,w))`. Keep XY components separate and pass axes in YX
order. Use `critical_point_dtype(2)` for planar stationary points.
Check disk footprints against the intended operation. The packed
directional approximation has discrete anchors. In 2D a background
region meeting the border can be filled at the inclusive size limit.
Use the existing fallback wherever qim3d requires different semantics.

Run independent examples on non-square images, singletons, corners,
mismatched ranks, aliasing and noncontiguous views. Check all outputs,
input preservation, strict-mode errors, fallback and native selection.
Rerun the existing 3D acceptance suite. Report warm timings and temporary
bytes for representative cases. See ChunkProcessing's
[planar contract](../spec/operations/planar.md), [reference](../docs/reference/python.md)
and [fixtures](../bindings/python/test_planar.py). Do not publish.

## StackProcessing

Work in StackProcessing. Treat ChunkProcessing as read-only. Rebuild the
managed and native development binaries together. Check
`Native.ApiRevision >= 11u`, `Native.IsAvailable` and the loaded paths.
Test source mode. Preserve the existing DSL, scheduling, pooling,
cancellation and ownership contracts.

Select `Shape2(height,width)` only for logical planes. Keep `Shape3`
for ZYX even at depth one and for a single output plane of a 3D filter.
Compare dense output with uneven full-width strips for GradientInto,
HessianInto, SobelMagnitudeInto, LaplacianInto, StructureTensorInto
and SignedDistanceInto using their WindowInto counterparts.
A planar Plane descriptor indexes the first global row. Honor byte
offsets and active lengths. Supply actual halos, using whole-domain
coverage for connected components and editing. Use the workspace
queries and count caller loans separately from the embedded native
memory table. Pass field components in XY or XX, XY, YY order.

Exercise disk erosion, packed directional passes, four/eight-neighbor
labels, half-open YX boxes, coordinate sampling and FftPlan.RealXY.
Test a corner hole exactly at the limit. The YX border closes the
region while a ZYX face leaves it open. Check output guards, source
immutability, pool balance, strict-mode diagnostics and the complete 3D
suite. Record applications per second, peak live bytes and managed
allocations. Report any difference before changing dispatch. See the
[planar contract](../spec/operations/planar.md), [.NET reference](../docs/reference/dotnet.md)
and [F# fixtures](../bindings/dotnet/planar.fsx). Do not publish.
