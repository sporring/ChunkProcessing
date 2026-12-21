// Run via fft_layout.py. Borrow only the active bytes of actual pooled chunks.
#load "Chunk.fs"

open System
open System.IO
open ChunkProcessing
open Chunk

let root = fsi.CommandLineArgs[1]
let file name = Path.Combine(root,name)
let check ok = if not ok then failwith "Invalid FFT storage or lifetime"
let active (p:Chunk<single>) = p.Bytes.AsSpan(0,p.ByteLength)

let exchange width real =
    let height, depth = 3, 5
    let columns = height * (if real then width/2+1 else width)
    let w,h = uint64 width,uint64 height
    let layout = if real then HermitianPackedComplex64Interleaved(0,w) else FullComplex64Interleaved
    let name = (if real then "packed" else "full") + string width
    use xy = if real then FftPlan.RealXY(height,width) else FftPlan.ComplexXY(height,width)
    use z = FftPlan.ComplexZ(depth)
    let xyInverse = if real then xy.ConsumeScratchLength else xy.InverseScratchLength
    let size = max (max xy.ForwardScratchLength xyInverse) (max z.ForwardScratchLength z.InverseScratchLength)
    let scratch = Array.zeroCreate<single> size
    use src = File.OpenRead(file (name+".input"))
    use fromPython = File.OpenRead(file (name+".python"))
    use toPython = File.Create(file (name+".dotnet"))
    use restored = File.Create(file (name+".inverse"))
    let spectra = ResizeArray<SpectralChunk>()
    let plane = create<single> ((if real then w else 2UL*w),h,1UL)
    try
        for i in 0..depth-1 do
            let p = create<single> (uint64 (2*columns/height),h,1UL)
                    |> withIndex (0,0,i+17) |> withSourceDepth 32u
            spectra.Add({LogicalSize=(w,h,1UL); Layout=layout; Chunk=p})
            p.Bytes.AsSpan(p.ByteLength).Fill(193uy)
            src.ReadExactly(active plane)
            xy.ForwardInto(span<single> plane,span<single> p,scratch)
        let table = spectra |> Seq.mapi (fun i s ->
            check (s.Chunk.ByteLength = 8*columns)
            Plane(uint64 i,s.Chunk.Bytes,s.Chunk.ByteLength)) |> Seq.toArray
        z.ForwardZInPlace(table,columns,scratch,Span.Empty)
        for s in spectra do
            toPython.Write(active s.Chunk)
            fromPython.ReadExactly(active s.Chunk)
        check (src.Position=src.Length && fromPython.Position=fromPython.Length)
        z.InverseZInPlace(table,columns,scratch,Span.Empty)
        for i in 0..depth-1 do
            let p = spectra[i].Chunk
            if real then xy.InverseConsume(span<single> p,span<single> plane,scratch)
            else xy.InverseInto(span<single> p,span<single> plane,scratch)
            restored.Write(active plane)
            check (p.Index=Some(0,0,i+17) && p.SourceDepth=Some 32u)
            check (p.Bytes.AsSpan(p.ByteLength).IndexOfAnyExcept(193uy) = -1)
    finally
        decRef plane
        for s in spectra do decRef s.Chunk

ChunkStats.reset()
for w in [4;5] do
    exchange w true
    exchange w false
let stats = ChunkStats.snapshot()
check (stats.Live=0L && stats.LiveBytes=0L && stats.Created=stats.Released)
printfn "Released all %d pooled FFT chunks" stats.Released
