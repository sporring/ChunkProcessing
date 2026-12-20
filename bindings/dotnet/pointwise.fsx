open System
open ChunkProcessing
let check ok = if not ok then failwith "Pointwise result mismatch"
let rejects f =
    try f(); failwith "Expected rejection"
    with :? ArgumentException -> ()
let x = [|2.f;4.f;0.f;-0.f|]
let y = [|1.f;2.f;1.f;2.f|]
let dst = Array.create 5 77.f
let mask = Array.create 5 77uy
let test () =
    Native.ArithmeticInto(Arithmetic.Subtract,8.f,ReadOnlySpan x,dst.AsSpan(0,4))
    check (dst=[|6.f;4.f;8.f;8.f;77.f|])
    Native.ArithmeticInto(Arithmetic.Multiply,ReadOnlySpan x,2.f,dst.AsSpan(0,4))
    check (dst=[|4.f;8.f;0.f;0.f;77.f|])
    Native.ArithmeticInto(Arithmetic.DivideIeee,1.f,ReadOnlySpan x,dst.AsSpan(0,4))
    check (dst=[|0.5f;0.25f;Single.PositiveInfinity;Single.NegativeInfinity;77.f|])
    Native.ArithmeticInto(Arithmetic.Add,ReadOnlySpan x,ReadOnlySpan y,dst.AsSpan(0,4))
    check (dst=[|3.f;6.f;1.f;2.f;77.f|])
    for op in [Arithmetic.Minimum;Arithmetic.Maximum] do
        let a = [|0.f;-0.f;Single.NaN;1.f|]
        let b = [|-0.f;0.f;3.f;Single.NaN|]
        Native.ArithmeticInto(op,ReadOnlySpan a,ReadOnlySpan b,dst.AsSpan(0,4))
        check (Single.IsNegative dst[0] && not (Single.IsNegative dst[1]) && dst[2]=3.f && Single.IsNaN dst[3])
    Native.UnaryInto(Unary.Square, ReadOnlySpan x,dst.AsSpan(0,4))
    check (dst=[|4.f;16.f;0.f;0.f;77.f|])
    for op in [Unary.Sqrt;Unary.Log;Unary.Abs] do
        Native.UnaryInto(op, ReadOnlySpan [|-1.f;0.f;1.f;Single.NaN|],dst.AsSpan(0,4))
        check (Single.IsNaN dst[3])
        if op=Unary.Abs then check (dst[0]=1.f) else check (Single.IsNaN dst[0])
        if op=Unary.Log then check (Single.IsNegativeInfinity dst[1])
    Native.ShiftScaleInto(ReadOnlySpan x,3.f,2.f,dst.AsSpan(0,4))
    check (dst=[|10.f;14.f;6.f;6.f;77.f|])
    Native.ClampInto(ReadOnlySpan x,1.f,3.f,dst.AsSpan(0,4))
    check (dst=[|2.f;3.f;1.f;1.f;77.f|])
    rejects(fun () -> Native.ClampInto(ReadOnlySpan x,3.f,1.f,dst.AsSpan(0,4)))
    rejects(fun () -> Native.UnaryInto(enum<Unary> 4,ReadOnlySpan x,dst.AsSpan(0,4)))
    rejects(fun () -> Native.ArithmeticInto(Arithmetic.Add,ReadOnlySpan x,1.f,x.AsSpan()))
    check (dst=[|2.f;3.f;1.f;1.f;77.f|])
    let zeros = [|0.f;-0.f;Single.NaN;1.f|]
    Native.ClampInto(ReadOnlySpan zeros,0.f,1.f,dst.AsSpan(0,4))
    check (not (Single.IsNegative dst[1]) && Single.IsNaN dst[2])
    Native.ClampInto(ReadOnlySpan zeros,-1.f,-0.f,dst.AsSpan(0,4))
    check (Single.IsNegative dst[0] && Single.IsNegative dst[1])
    Native.RangeInto(ReadOnlySpan x,2.f,4.f,mask.AsSpan(0,4))
    check (mask=[|1uy;1uy;0uy;0uy;77uy|])
    let bytes = [|0uy;1uy;2uy;255uy|]
    let words = [|0us;1us;2us;65535us|]
    for level in [0uy;1uy;255uy] do
        Native.ThresholdInto(ReadOnlySpan bytes,level,mask.AsSpan(0,4))
        check (Array.forall2 (fun v m -> (v>=level)=(m=1uy)) bytes mask[..3])
    Native.ThresholdInto(ReadOnlySpan<byte>.Empty,0uy,Span<byte>.Empty)
    Native.CompareInto(Relation.Greater,ReadOnlySpan x,ReadOnlySpan y,mask.AsSpan(0,4))
    check (mask=[|1uy;1uy;0uy;0uy;77uy|])
    Native.CompareInto(Relation.Less,ReadOnlySpan words,ReadOnlySpan words,mask.AsSpan(0,4))
    check (mask=[|0uy;0uy;0uy;0uy;77uy|])
    Native.CompareInto(Relation.Equal,ReadOnlySpan bytes,ReadOnlySpan bytes,mask.AsSpan(0,4))
    check (mask=[|1uy;1uy;1uy;1uy;77uy|])
    let narrowed = Array.create 5 77us
    let ties = [|0.5f;1.5f;2.5f;Single.PositiveInfinity|]
    Native.CastInto(ReadOnlySpan ties,mask.AsSpan(0,4))
    Native.CastInto(ReadOnlySpan ties,narrowed.AsSpan(0,4))
    check (mask=[|0uy;2uy;2uy;255uy;77uy|] && narrowed=[|0us;2us;2us;65535us;77us|])
    Native.CastInto(ReadOnlySpan bytes,dst.AsSpan(0,4))
    check (dst=[|0.f;1.f;2.f;255.f;77.f|])
    Native.CastInto(ReadOnlySpan words,dst.AsSpan(0,4))
    check (dst=[|0.f;1.f;2.f;65535.f;77.f|])
    rejects(fun () -> Native.CastInto(ReadOnlySpan bytes,dst.AsSpan()))
    rejects(fun () -> Native.CompareInto(enum<Relation> 8,ReadOnlySpan x,ReadOnlySpan y,mask.AsSpan(0,4)))
    rejects(fun () -> Native.ThresholdInto(ReadOnlySpan bytes,0uy,bytes.AsSpan()))
test ()
printfn "Pointwise arithmetic, transforms, masks and casts passed"

open System.IO
open System.Text.Json

let bits = BitConverter.SingleToInt32Bits
let same x y = if Single.IsNaN y then Single.IsNaN x else bits x = bits y

let extendedClamp () =
    use doc = JsonDocument.Parse(File.ReadAllText(Path.Combine(__SOURCE_DIRECTORY__, "../../tests/fixtures/clamp-extended.json")))
    let number (v:JsonElement) =
        match v.GetString() with
        | "-inf" -> Single.NegativeInfinity
        | "+inf" -> Single.PositiveInfinity
        | "nan" -> Single.NaN
        | value -> Single.Parse(value, Globalization.CultureInfo.InvariantCulture)
    let values (v:JsonElement) = v.EnumerateArray() |> Seq.map number |> Seq.toArray
    let samples = values (doc.RootElement.GetProperty("samples"))
    for entry in doc.RootElement.GetProperty("cases").EnumerateArray() do
        let lo, hi, expected = number entry[0], number entry[1], values entry[2]
        for n in [0;1;3;4;5;7;8;9;15;16;17;31;32;33;131] do
            let src = Array.init (n+9) (fun i -> if i < 2 || i >= n+2 then 111.f else samples[(i-2)%samples.Length])
            let original = Array.map bits src
            let result = Array.create (n+11) 77.f
            let apply i count =
                Native.ClampExtendedInto(ReadOnlySpan(src,2+i,count),lo,hi,result.AsSpan(i+3,count))
            let verify () =
                check (original = Array.map bits src)
                for i in 0..result.Length-1 do
                    let want = if i < 3 || i >= n+3 then 77.f else expected[(i-3)%expected.Length]
                    if not (same result[i] want) then failwithf "Clamp [%A,%A] n=%d i=%d got %A expected %A" lo hi n i result[i] want
            apply 0 n
            verify()
            Array.Fill(result,77.f)
            let cut = n/3
            apply 0 cut
            apply cut (n-cut)
            verify()
            if n>0 then
                let strict () = Native.ClampInto(ReadOnlySpan(src,2,n),lo,hi,result.AsSpan(3,n))
                if Single.IsFinite lo && Single.IsFinite hi && lo<=hi then
                    Array.Fill(result,77.f)
                    strict()
                else rejects strict
                verify()
    let a = [|1.f;2.f;3.f;4.f|]
    let b = Array.create 7 77.f
    for lo,hi in [(1.f,0.f);(Single.NaN,1.f);(-1.f,1.f)] do
        rejects(fun () -> Native.ClampExtendedInto(ReadOnlySpan a,lo,hi,a.AsSpan()))
        rejects(fun () -> Native.ClampExtendedInto(ReadOnlySpan(a,0,3),lo,hi,a.AsSpan(1,3)))
        rejects(fun () -> Native.ClampExtendedInto(ReadOnlySpan a,lo,hi,b.AsSpan()))
        rejects(fun () -> Native.ClampExtendedInto(ReadOnlySpan<single>.Empty,lo,hi,b.AsSpan()))
        check (a=[|1.f;2.f;3.f;4.f|] && Array.forall ((=) 77.f) b)
    let run () = Native.ClampExtendedInto(ReadOnlySpan a,Single.NegativeInfinity,2.f,b.AsSpan(1,4))
    for _ in 1..100 do run()
    let before = GC.GetAllocatedBytesForCurrentThread()
    for _ in 1..1000 do run()
    check (GC.GetAllocatedBytesForCurrentThread() = before)
    check (b=[|77.f;1.f;2.f;2.f;2.f;77.f;77.f|])

let verifyClampOwners n =
    let samples = [| Single.MinValue; -Single.Epsilon; -0.f; 0.f; Single.Epsilon; Single.MaxValue; Single.NaN |]
    let src = Array.init n (fun i -> samples[i % samples.Length])
    let output = Array.create n 88.f
    Native.ClampExtendedInto(ReadOnlySpan src,Single.NegativeInfinity,Single.PositiveInfinity,output.AsSpan())
    check (Array.forall2 same output src)
    rejects(fun () -> Native.ClampExtendedInto(ReadOnlySpan src,Single.NaN,0.f,output.AsSpan(1)))
    check (Array.forall2 same output src)
    WeakReference(src), WeakReference(output)

extendedClamp()
let sourceOwner, destinationOwner = verifyClampOwners 131
GC.Collect()
GC.WaitForPendingFinalizers()
GC.Collect()
check (not sourceOwner.IsAlive && not destinationOwner.IsAlive)
System.Threading.Tasks.Parallel.For(1,34, fun n -> verifyClampOwners n |> ignore) |> ignore
printfn "Extended Float32 clamp passed, zero warmed managed allocations"
