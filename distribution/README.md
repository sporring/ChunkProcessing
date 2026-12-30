# ChunkProcessing

A numerical package for macOS arm64 and x64, Windows x64 and Linux x64
(glibc 2.35 or later). ChunkProcessing runs synchronous
scientific image processing and FFT kernels in Rust. The caller supplies
destinations, keeps input buffers alive and chooses how to schedule work.
Python uses NumPy arrays and .NET 10 uses spans. For selected kernels
both bindings also accept independently allocated Z slabs. Python uses
`cp.window` and .NET uses `Native.*WindowInto`. The caller lends the
required neighbors and chooses which output planes to compute.
Storage libraries are separate.

Apply a 3 × 3 × 3 maximum to a UInt16 image in Python.

```python
import numpy as np
import chunkprocessing as cp

volume = np.zeros((3, 5, 7), dtype=np.uint16)
volume[1, 2, 3] = 100
result = np.empty_like(volume)
cp.maximum_into(volume, result)
assert np.count_nonzero(result) == 27  # True
```

The same operation in C# uses spans.

```csharp
using ChunkProcessing;

var image = new ushort[105];
image[52] = 100;
var result = new ushort[105];
Native.MaximumInto(new Shape3(3, 5, 7), image, result);
```

See the [API guide](https://github.com/sporring/ChunkProcessing/blob/main/docs/API.md)
for layout, numerical and scratch requirements. Use matching managed
and native components. The accompanying source archive contains
the source for this version under MPL-2.0.
See LICENSE and NOTICE.txt in the distribution.
