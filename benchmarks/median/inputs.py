"""Generate ephemeral little-endian trial inputs. Run from the repository root."""

import sys
from pathlib import Path

import numpy as np
import tifffile

root = Path(sys.argv[1])
root.mkdir(parents=True, exist_ok=True)
bone = tifffile.imread("../qim3d/qim3d/examples/bone_128x128x128.tif")
assert bone.shape == (128, 128, 128) and bone.dtype == np.uint8
for bits in (8, 16):
    rng = np.random.default_rng(42 + bits)
    dtype = np.dtype(f"<u{bits // 8}")
    shape = (12, 80, 129)
    z, y, x = np.ogrid[:12, :80, :129]
    ramp = (3 * x + 5 * y + 11 * z) % 256
    noise = rng.integers(0, 1 << bits, shape, dtype=dtype)
    smooth = noise.astype(np.uint32)
    for axis in range(3):
        smooth = np.roll(smooth, 1, axis) + 2 * smooth + np.roll(smooth, -1, axis)
    for name, a in (
        ("ramp", ramp),
        ("noise", noise),
        ("smooth", smooth // 64),
        ("bone", bone[58:70].astype(dtype) * (1 if bits == 8 else 257)),
    ):
        a.astype(dtype).tofile(root / f"{name}-{bits}.raw")
    for z in range(7):
        with (root / f"wide-{bits}.raw").open("wb" if z == 0 else "ab") as f:
            rng.integers(0, 1 << bits, (1024, 1024), dtype=dtype).tofile(f)

    y, x = np.ogrid[:1024, :1024]
    with (root / f"wide_ramp-{bits}.raw").open("wb") as f:
        for z in range(7):
            ((3 * x + 5 * y + 11 * z) % 256).astype(dtype).tofile(f)
