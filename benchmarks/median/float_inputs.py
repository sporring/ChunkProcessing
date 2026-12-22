"""Generate ephemeral Float32 ZYX inputs for the exact median trials."""

import sys
from pathlib import Path

import numpy as np
import tifffile

root = Path(sys.argv[1])
root.mkdir(parents=True, exist_ok=True)


def save(name, volume):
    depth, height, size = volume.shape
    assert depth == 7 and height == size
    volume.astype("<f4").tofile(root / f"{name}-{size}.raw")


for width in (128, 1024):
    rng = np.random.default_rng(20261222)
    shape = (7, width, width)
    z, y, x = np.ogrid[:7, :width, :width]

    save("ramp", (3 * x + 5 * y + 11 * z) % 256)
    save("uniform", rng.uniform(-1, 1, shape))
    if width == 128:
        save("normal", rng.standard_normal(shape))
        save("smooth", np.sin(x / 14) + np.cos(y / 23) + np.sin((z + x + y) / 37))
        save("repeats", rng.integers(-2, 3, shape))
        for name in ("bone_128x128x128", "fly_150x256x256"):
            a = tifffile.imread(f"../qim3d/qim3d/examples/{name}.tif")
            assert a.dtype == np.uint8
            i, j, k = (np.array(a.shape) - shape) // 2
            save(name.split("_")[0], a[i : i + 7, j : j + width, k : k + width])
