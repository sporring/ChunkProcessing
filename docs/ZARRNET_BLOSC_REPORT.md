# Zarr.NET Blosc/LZ4 output fails in Python at both metadata parsing and chunk decoding

**Impact** — A UInt16 volume can round-trip through the tested .NET codec yet be unreadable by Python consumers. Fixing the metadata alone leaves the chunk failure. Please track the two issues separately. No evidence here of a defect in the StackProcessing scheduler or ChunkProcessing kernels.

## Environment and scope

Reproduced on Apple M1, macOS arm64, .NET 10, Python 3.12.16, NumPy 2.5.5, zarr 3.4.2 and numcodecs 0.17.1 (Blosc 1.21.7.dev).

- Zarr.NET checkout `d7f500e2f192069c9bd958e0991c3088eb193466` in the sporring fork. The project declares version 0.5.0. StackProcessing checkout `597b5a66010c9bdd5abf0784d4d67d7f027ea151`.
- SHA-256 of `ZarrNET.dll` tested was `48b7da8c694603c80607211792262d4500481e20fd98bd45c7fdb496df25b17a`. The binaries in the local Release/net10.0 outputs of Zarr.NET, StackProcessing and StackProcessing.Benchmarks were identical. These were prebuilt binaries. Their exact build commit has not been independently established. Retest a clean build before assigning affected releases.
- Zarr v3, little-endian UInt16, T=C=1, X fastest, Blosc LZ4 level 5, byte shuffle, typesize 2, automatic block size. No claim about all Blosc modes or Zarr.NET versions.

## A. Encoded frame fails independent decoding

**Expected** — `numcodecs.blosc.decompress` returns the input bytes exactly. Different encoders may emit different compressed bytes.

**Actual** — `BloscCodec.DecodeAsync` returns the original data on the minimal example. Python reports `RuntimeError: error during blosc decompression: -1`. No Zarr metadata, file store, interop binding or image pipeline is needed to reproduce this.

### Minimal reproduction

Use a fresh scratch directory. Save the following as `Repro.csproj` and `Program.cs`. Set `AssemblyDir` to an absolute directory containing the three assemblies from the same build. For a source-level regression test a project reference to Zarr.NET can replace the assembly references.

```xml
<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup>
    <TargetFramework>net10.0</TargetFramework>
    <OutputType>Exe</OutputType>
    <ImplicitUsings>enable</ImplicitUsings>
  </PropertyGroup>
  <ItemGroup>
    <Reference Include="$(AssemblyDir)/ZarrNET.dll" />
    <Reference Include="$(AssemblyDir)/K4os.Compression.LZ4.dll" />
    <Reference Include="$(AssemblyDir)/ZstdSharp.dll" />
  </ItemGroup>
</Project>
```

```csharp
using System.Buffers.Binary;
using ZarrNET;

var codec = new BloscCodec(cname: "lz4", clevel: 5,
    shuffle: BloscShuffle.ByteShuffle, typesize: 2, blocksize: 0);
byte[] raw = new byte[32768];
for (int i = 0; i < raw.Length / 2; ++i)
    BinaryPrimitives.WriteUInt16LittleEndian(raw.AsSpan(2 * i), (ushort)(i >> 3));
var frame = await codec.EncodeAsync(raw);
File.WriteAllBytes("expected.bin", raw);
File.WriteAllBytes("frame.bin", frame);
Console.WriteLine(Convert.ToHexString(frame.AsSpan(0, 16)));
var decoded = await codec.DecodeAsync(frame);
Console.WriteLine($"Self round trip: {decoded.SequenceEqual(raw)}");
```

```sh
dotnet build -c Release -p:AssemblyDir="/absolute/path/to/assemblies"
dotnet bin/Release/net10.0/Repro.dll
python -m pip install numpy==2.5.5 numcodecs==0.17.1 zarr==3.4.2
python check.py
```

The observed first 16 bytes were `01 01 31 02 00 80 00 00 00 80 00 00 bb 08 00 00`. The console printed `Self round trip: True`.

Save this as `check.py`. It changes header fields only in fresh in-memory copies of the frame.

```python
from pathlib import Path
from numcodecs import blosc

expected = Path("expected.bin").read_bytes()
original = Path("frame.bin").read_bytes()
for version in (1, 2):
    for bit4 in (1, 0):
        frame = bytearray(original)
        frame[0] = version
        frame[2] = (frame[2] & ~0x10) | (bit4 << 4)
        try:
            result = blosc.decompress(bytes(frame))
            print(frame[:3].hex(" "), "exact match", result == expected)
        except RuntimeError as err:
            print(frame[:3].hex(" "), err)
```

| First three bytes (hex) | Change from emitted frame | Python result |
|---|---|---|
| 01 01 31 | None | Decompression error −1 |
| 01 01 21 | Clear flag 0x10 | Decompression error −1 |
| 02 01 31 | Version 2 | Decompression error −1 |
| 02 01 21 | Both | Exact match, 32,768 bytes |

For a continuing regression test decode the **unmodified** output and assert equality. The table is a diagnostic for this particular split layout. **Do not patch stored data based on the table.** Other blocks may require different flags and framing.

### Evidence from Zarr arrays

I also created arrays with Python's metadata (`"shuffle": "shuffle"`) and used Zarr.NET's `ReadChunkDecodedAsync` and `WriteChunkDecodedAsync` with a caller-provided block. Python-generated input decoded correctly in .NET. Python failed to decode the .NET output. The first chunk in each of three independent fixtures gave the same four outcomes as above, including the byte-exact match with both changes.

| Chunk Z × Y × X | Decoded bytes |
|---|---:|
| 2 × 16 × 24 | 1,536 |
| 4 × 64 × 64 | 32,768 |
| 8 × 128 × 128 | 262,144 |

For the noisy gradient 32 KiB fixture the Python and .NET headers were respectively `02 01 21 02 00 80 00 00 00 80 00 00 6d 42 00 00` and `01 01 31 02 00 80 00 00 00 80 00 00 60 42 00 00`. The final four bytes record frame length and need not agree.

### Likely cause and proposed investigation

- [BloscCodec.cs, frame writer](https://github.com/sporring/Zarr.NET/blob/d7f500e2f192069c9bd958e0991c3088eb193466/BloscCodec.cs#L574-L611) emits format version 1 and sets 0x10 for split streams. The C-Blosc source bundled with `blosc-src 0.3.9` defines `BLOSC_VERSION_FORMAT` as 2 in `c-blosc/blosc/blosc.h`. In `blosc.c` the decoder checks the version and interprets 0x10 as `dont_split`. For this particular full two-stream block the bit must be clear.
- [Header parsing and block decoding](https://github.com/sporring/Zarr.NET/blob/d7f500e2f192069c9bd958e0991c3088eb193466/BloscCodec.cs#L123-L220) label the flag as enabling splitting, then infer splitting from shuffle and element width. Review both encoder and decoder together. C-Blosc also considers block size, element width and whether the block is a short final block. A blanket bit inversion could break other layouts.
- Keep a fixture from the old writer. Decide explicitly how to recognize and read legacy output without silently interpreting arbitrary malformed frames.

## B. The OME writer emits a shuffle name Python rejects

Append this to the same `Program.cs`, rebuild and run in a fresh directory. It only creates the dataset metadata.

```csharp
var image = new ZarrNET.Core.BioImageDescriptor(
    64, 64, new ZarrNET.Core.ZCT(4, 1, 1))
    { ChunkX = 64, ChunkY = 64, ChunkZ = 4 };
await using var writer = await ZarrNET.Core.OmeZarrWriter.CreateAsync("sample.zarr", image);
```

```python
import zarr
a = zarr.open_array("sample.zarr/0", mode="r")
assert a.shape == (1, 1, 4, 64, 64)
```

**Actual** — `ValueError: shuffle must be one of ['noshuffle', 'shuffle', 'bitshuffle']. Got 'byteshuffle'.` Changing only the Blosc configuration in a disposable copy of `0/zarr.json` from `"byteshuffle"` to `"shuffle"` allowed the array to open with the expected shape. This test needed no chunk payloads.

[OmeZarrWriter.cs](https://github.com/sporring/Zarr.NET/blob/d7f500e2f192069c9bd958e0991c3088eb193466/OmeZarrWriter.cs#L385-L400) emits `byteshuffle`. StackProcessing uses this writer in `src/StackProcessing.Core/StackIO.fs`. Consider emitting `shuffle` for v3 and explicitly recognizing both spellings in [CodecFactory.cs](https://github.com/sporring/Zarr.NET/blob/d7f500e2f192069c9bd958e0991c3088eb193466/CodecFactory.cs#L285-L290) for backward compatibility. Check the v2 numeric configuration separately.

## Proposed acceptance tests

1. Run the direct codec case in both directions against an independent Blosc implementation. Compare every decoded byte. Include shuffled and unshuffled UInt8, UInt16 and UInt32, short and full blocks, multiple blocks with a partial tail, and compressible and incompressible inputs.
2. Open untouched OME writer metadata in Python, write known chunks in .NET, read every voxel in Python, then reverse the writers. Include a partial edge and a missing fill chunk.
3. Exercise the legacy fixture, truncated frames and inconsistent length fields. Reject malformed input without returning plausible but incorrect pixels.
4. Repeat on Windows, Linux and macOS. Keep these interop tests separate from routine timing runs. Until fixed, avoid this writer/codec combination for data intended for Python readers.
