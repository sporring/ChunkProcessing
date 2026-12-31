open System
open System.Reflection
open System.IO
open System.Runtime.CompilerServices
open ChunkProcessing

let readTable () =
    use source = typeof<Native>.Assembly.GetManifestResourceStream("ChunkProcessing.Memory.csv")
    if isNull source then failwith "No memory table in ChunkProcessing.dll"
    use reader = new StreamReader(source)
    if reader.ReadLine() <> "operation,phase,quality,units,peak_bytes_per_unit,retained_bytes_per_unit,loan_query" then
        failwith "Unexpected memory schema"
    let records = reader.ReadToEnd().Split('\n', StringSplitOptions.RemoveEmptyEntries)
    let rows = records |> Array.map (fun line ->
        let fields = line.TrimEnd('\r').Split(',')
        if fields.Length <> 7 then failwith line
        if not (List.contains fields[1] ["query"; "plan"; "apply"; "release"]) then failwith line
        match fields[2], fields[3] with
        | "unknown", "opaque" when fields[4] = "" && fields[5] = "" -> ()
        | ("exact" | "upper"), ("axis_taps" | "keypoint_taps" | "tensor_taps" | "binary_lines" | "zyx_taps" | "box_taps" | "one")
            when UInt64.Parse(fields[4]) >= UInt64.Parse(fields[5]) -> ()
        | _ -> failwith line
        fields[0], fields) |> Map.ofArray
    if rows.Count <> records.Length then failwith "Duplicate memory record"
    rows

let rows = readTable()
let methods =
    [for t in [typeof<Native>; typeof<BinaryPass>; typeof<FftPlan>] do
        for m in t.GetMethods(BindingFlags.Public ||| BindingFlags.DeclaredOnly ||| BindingFlags.Static ||| BindingFlags.Instance) do
            if not m.IsSpecialName then yield t.Name + "." + m.Name] |> Set.ofList
let keys = rows |> Map.keys |> Set.ofSeq
if keys <> methods then failwithf "Missing %A or stale %A" (methods - keys) (keys - methods)
let expect key quality units peak retained =
    let row = rows[key]
    if row[2..5] <> [|quality; units; string peak; string retained|] then failwith key
expect "Native.GaussianZyxInto" "exact" "zyx_taps" 8 0
expect "Native.BoxInto" "exact" "box_taps" 8 0
expect "Native.PlanGaussianAxis" "exact" "axis_taps" 4 4
expect "Native.PlanTensorKeypoints" "exact" "tensor_taps" 4 4
expect "Native.PlanKeypointGaussian" "exact" "keypoint_taps" 4 4
for key in ["Native.BinaryPlan"; "Native.BinaryPlanXY"] do
    let size = Unsafe.SizeOf<BinaryPass>()
    expect key "upper" "binary_lines" size size
for key in ["Native.Cross3Into"; "Native.StretchInto"; "Native.TryLabelPlaneInto";"Native.ConvolveAxisPlaneInto";"Native.SignedDistanceSlabInto";"FftPlan.ForwardInto"] do
    expect key "exact" "one" 0 0
for key in ["ComplexXY"; "ComplexXYZ"; "ComplexZ"; "RealXY"; "RealXYZ"] do
    expect ("FftPlan." + key) "unknown" "opaque" "" ""
let plan = Native.PlanTensorKeypoints(1.0, 1.5)
if plan.Initial.Taps.Length + plan.Integration.Taps.Length <> 18 then failwith "Tensor tap counts"
for filter in [BinaryFilter.Dilate; BinaryFilter.Erode; BinaryFilter.Open; BinaryFilter.Close] do
    let passes = if filter = BinaryFilter.Open || filter = BinaryFilter.Close then 2 else 1
    for radius in [1u; 3u; 5u] do
        if Native.BinaryPlan(filter, radius).Length > 13 * passes ||
           Native.BinaryPlanXY(filter, radius).Length > 12 * passes then failwith "Binary pass bound"
if Native.PlaneWorkspaceBytes(64) <> 0 || Native.PlaneWorkspaceBytes(65) <> 65 * 32 then
    failwith "Descriptor loan boundary"
for KeyValue(key,row) in rows do
    if row[6] <> "-" then
        for helper in row[6].Split('+') do
            if not (methods.Contains helper) && isNull (typeof<FftPlan>.GetProperty(helper)) then
                failwithf "Missing sizing helper %s for %s" helper key
printfn "Verified %d numerical memory records" rows.Count
