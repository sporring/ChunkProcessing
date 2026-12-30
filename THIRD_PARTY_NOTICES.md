# Third-party notices

The [source inventory](notices/README.md) supplements these direct
attributions with [component and version mappings](notices/dependencies.tsv)
and [dependency license texts](notices/licenses.txt). It covers the locked
macOS arm64 and x64, Windows x64 and Linux x64 source dependency graphs, including FFT and both TIFF profiles. Check
the actual artifacts and target dependencies again before distribution.

## Morphology parameters

StackProcessing credits the zonohedral line coefficients to [Gorpho](https://github.com/patmjen/gorpho/blob/master/LICENSE.txt) and [pygorpho](https://github.com/patmjen/pygorpho/blob/master/LICENSE.txt). Their MIT notices are reproduced together below. See the [operation specification](spec/operations/binary-morphology.md) for the numerical reference.

MIT License

Copyright (c) 2019 Patrick Moeller Jensen

Copyright (c) 2020 Patrick Moeller Jensen

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

# qim3d integration tests

The optional [maximum test patch](reference/qim3d/batched-maximum-tests.patch) includes context from [qim3d's experimental filter tests](https://github.com/sporring/qim3d/blob/5eea56b17fb852b696d84f0b35d14d87022f40a1/tests/filters/test_chunkprocessing_native.py).

MIT License

Copyright (c) 2023 QIM

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

# Seeded noise and histogram fixtures

The Rust simulation code implements the published [Philox4x32-10 algorithm of Salmon, Moraes, Dror and Shaw](https://www.thesalmons.org/john/random123/papers/random123sc11.pdf) and [Hörmann's Poisson transformed rejection method](https://research.wu.ac.at/ws/portalfiles/portal/18953249/document.pdf). The two Philox known-answer checks use numerical results from the [Random123 test vectors](https://github.com/DEShawResearch/random123/blob/main/tests/kat_vectors). No external generator source or binary is included.

The [replay fixture](tests/fixtures/replay.json) is hand-calculated from the occurrence-rank and interpolation definitions. The binned example was also checked through [StackProcessing's corrected dispatch](https://github.com/sporring/stackProcessing/blob/b9f7a42b/src/StackProcessing.Core/StackChunk.fs#L2645). The .NET noise examples use independent evaluations of the counter, transform and integer rounding rules in the [specification](spec/operations/equalization-noise.md).

# StackProcessing isosurface reference

The [marching tetrahedra implementation](crates/chunkprocessing/src/geometry/surface.rs)
follows the decomposition and winding of [StackProcessing's StackMesh.fs](https://github.com/sporring/stackProcessing/blob/08fa6071/src/StackProcessing.Core/StackMesh.fs)
under [MPL-2.0](LICENSE). The optional [comparison driver](benchmarks/geometry/compare.py)
reads the reference routines from that checkout into a temporary local test script.

# StackProcessing outer product baseline

The [F# benchmark](benchmarks/outer-product/Program.fs) adapts the SIMD loop
in [StackProcessing's StackChunk.fs](https://github.com/sporring/stackProcessing/blob/d1cda8f184d3de83b1d41caf3590bb56babdf93f/src/StackProcessing.Core/StackChunk.fs#L1008)
under [MPL-2.0](LICENSE). It uses preallocated buffers in place of the host stage.

# Optional FFT dependencies

The Rust `fft` feature is enabled in the shared library. These are the MIT
notices from the locked packages, including the build dependency autocfg.
The external FFTW benchmark uses a user-supplied library. No FFTW binary
or source is bundled.

## realfft-3.5.1

```text
MIT License

Copyright (c) 2020 Henrik Enquist and RealFFT contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## rustfft-6.4.1, strength_reduce-0.2.4

```text
Copyright (c) 2015 The RustFFT Developers

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## transpose-0.2.3

```text
Copyright (c) 2022 The transpose Developers

Permission is hereby granted, free of charge, to any
person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the
Software without restriction, including without
limitation the rights to use, copy, modify, merge,
publish, distribute, sublicense, and/or sell copies of
the Software, and to permit persons to whom the Software
is furnished to do so, subject to the following
conditions:

The above copyright notice and this permission notice
shall be included in all copies or substantial portions
of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF
ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED
TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A
PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT
SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR
IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
DEALINGS IN THE SOFTWARE.
```

## primal-check-0.3.4

```text
Copyright (c) 2014 Huon Wilson

Permission is hereby granted, free of charge, to any
person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the
Software without restriction, including without
limitation the rights to use, copy, modify, merge,
publish, distribute, sublicense, and/or sell copies of
the Software, and to permit persons to whom the Software
is furnished to do so, subject to the following
conditions:

The above copyright notice and this permission notice
shall be included in all copies or substantial portions
of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF
ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED
TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A
PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT
SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR
IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
DEALINGS IN THE SOFTWARE.
```

## num-traits-0.2.19, num-integer-0.1.47, num-complex-0.4.6

```text
Copyright (c) 2014 The Rust Project Developers

Permission is hereby granted, free of charge, to any
person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the
Software without restriction, including without
limitation the rights to use, copy, modify, merge,
publish, distribute, sublicense, and/or sell copies of
the Software, and to permit persons to whom the Software
is furnished to do so, subject to the following
conditions:

The above copyright notice and this permission notice
shall be included in all copies or substantial portions
of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF
ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED
TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A
PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT
SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR
IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
DEALINGS IN THE SOFTWARE.
```

## autocfg-1.5.2

```text
Copyright (c) 2018 Josh Stone

Permission is hereby granted, free of charge, to any
person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the
Software without restriction, including without
limitation the rights to use, copy, modify, merge,
publish, distribute, sublicense, and/or sell copies of
the Software, and to permit persons to whom the Software
is furnished to do so, subject to the following
conditions:

The above copyright notice and this permission notice
shall be included in all copies or substantial portions
of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF
ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED
TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A
PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT
SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR
IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
DEALINGS IN THE SOFTWARE.
```

# Batched matrix and histogram benchmark

The [opt-in runner](benchmarks/batched/run.py) reads the numerical loops
from StackProcessing [StackChunk.fs](https://github.com/sporring/stackProcessing/blob/2786511c/src/StackProcessing.Core/StackChunk.fs#L1064-L1397)
and [ChunkReplay.fs](https://github.com/sporring/stackProcessing/blob/2786511c/src/Chunk/ChunkReplay.fs#L13-L32)
under [MPL-2.0](LICENSE). It adapts them to preallocated spans in the
temporary benchmark project. A second comparator changes the sort parameter
types. Neither baseline is linked into the distributed library.

# UInt64 sparse replay comparison

The [optional comparison](benchmarks/integer64_replay.py) reads
[ChunkReplay.fs](https://github.com/sporring/stackProcessing/blob/2d6d11a5/src/Chunk/ChunkReplay.fs)
and [ChunkScalarOps.fs](https://github.com/sporring/stackProcessing/blob/2d6d11a5/src/Chunk/ChunkScalarOps.fs)
under [MPL-2.0](LICENSE) from the adjacent StackProcessing checkout.
It uses the original numerical loop with preallocated spans in a
temporary F# script. The product contains no F# reference code.

# Optional TIFF workspace

ChunkProcessing's TIFF integration is MPL-2.0. The optional
[tiff workspace](tiff/README.md) uses tiff-core, tiff-reader and
tiff-writer 0.11.1 from the [local fork](https://github.com/sporring/geotiff-rust)
of [geotiff-rust](https://github.com/roteiro-gis/geotiff-rust),
revision 39e1615f2f94d68b27ccc6f69615943907a38ee5, including borrowed
page reads. Copyright (c) 2026 Ian Norden. Upstream offers
[MIT](tiff/licenses/geotiff-MIT.txt) OR [Apache-2.0](tiff/licenses/geotiff-Apache-2.0.txt).
No fork source was vendored.

The [separate lock](tiff/Cargo.lock) resolves flate2 and zlib-rs for
Deflate and weezl for LZW. Lerc-core, lerc-reader, lerc-writer,
ndarray, memmap2, lru and parking_lot are present through the fork even
though the adapter disables block caching and does not expose LERC or
mmap. Default features are disabled, including Rayon, JPEG, Zstd and WebP.
The macOS arm64 dependency metadata lists MIT OR Apache-2.0 for the
dual-licensed dependencies, with separate notices for
[lru](tiff/licenses/lru.txt), [foldhash](tiff/licenses/foldhash.txt),
[zlib-rs](tiff/licenses/zlib-rs.txt) and the [Unicode data](tiff/licenses/unicode-ident.txt)
in unicode-ident. Recheck the resolved dependency and notice set for
each target before packaging. Include applicable license texts and
corresponding sources with release materials.

The optional TIFF `libdeflate` feature enables libdeflater and
libdeflate-sys 1.27.1 ([Apache-2.0](tiff/licenses/libdeflater-Apache-2.0.txt)).
The bundled libdeflate 1.27 is copyright 2016 Eric Biggers and 2024
Google LLC. Include its [MIT notice](tiff/licenses/libdeflate.txt) in
native distributions. The reader also enables [memchr 2.8.4](tiff/licenses/memchr.txt)
(MIT OR Unlicense). cc, find-msvc-tools and shlex support the native build.
The portable-only build excludes the native codec.

The shared integer fixture is authored here. The independent scripts
invoke tifffile, imagecodecs and LibTIFF tools for validation only.
Scientific examples and benchmark data remain in the neighboring
checkouts. No sample files or external binaries are redistributed.

# Optional Zarr workspace

The [local Zarr implementation](zarr/README.md) is MPL-2.0. Its
[separate lockfile](zarr/Cargo.lock) pins zarrs 0.23.15 (MIT OR Apache-2.0)
and the dependency graph. serde_json (MIT OR Apache-2.0) parses array
metadata. Direct use of zstd 0.13.6 and blosc-src 0.3.9 (both BSD-3-Clause)
reuses zarrs' native backends for bounded destination decoding. zstd-sys
declares BSD-3-Clause AND BSD-2-Clause. Native builds also include C-Blosc
and dependencies such as LZ4, zlib and Snappy through enabled features.
The [collected texts](notices/licenses.txt) include C-Blosc and its
Bitshuffle, FastLZ and zlib-ng attributions, the native compression
libraries, Moka's NOTICE and Unicode data. The [inventory notes](notices/README.md)
explain the missing standalone blosc-src license and record its declared
terms. The [local packages](notes/PACKAGING.md) include these records. Public distribution is pending.

The optional [pipeline benchmark](https://github.com/sporring/ChunkProcessing/blob/2bb133114d9ed87a2a5c09a572a4e0808030406b/benchmarks/zarr/README.md) adapts
StackProcessing's MPL-2.0 ZarrPathBench in a temporary build. Host binaries,
Zarr.NET, Python Zarr and NumPy are external validation tools. No sibling
library is bundled in this repository.

# Optional HDF5 workspace

The [HDF5 adapter](hdf5/README.md) is MPL-2.0. Its [lockfile](hdf5/Cargo.lock)
pins rust-hdf5 0.8.7, copyright 2026 Sang Woo Kim
([MIT](hdf5/licenses/rust-hdf5.txt)). Retain the accompanying
[HDF5 notices](hdf5/licenses/HDF5.txt). The adapter links no HDF5 C library.
The optional Rust filters bring in rust-zstd under both
[BSD-3-Clause](hdf5/licenses/rust-zstd-BSD.txt) and
[MIT](hdf5/licenses/rust-zstd-MIT.txt), [snap](hdf5/licenses/snap.txt),
[simd-adler32](hdf5/licenses/simd-adler32.txt) and
[zlib-rs](hdf5/licenses/zlib-rs.txt). Include applicable transitive
notices, including [Unicode data](tiff/licenses/unicode-ident.txt), before
binary distribution. No filter plug-in binaries are loaded by the Rust
adapter. h5py and hdf5plugin are independent test dependencies.

The acceptance matrix follows the user-supplied [HDF5 study](notes/hdf5-interop-probe.zip).
The HDF5 and TIFF benchmarks read the fly example from the adjacent
qim3d checkout. The repository records measurements and distributes
no copies of those image samples.
