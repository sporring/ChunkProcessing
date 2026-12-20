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
