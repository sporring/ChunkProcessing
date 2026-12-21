"""Exchange native-endian spectra with real F# pool rentals, without a format converter."""

import argparse
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import chunkprocessing as cp
import numpy as np


def exchange(managed, root):
    rng = np.random.default_rng(42)
    cases = []
    for width in (4, 5):
        for real in (True, False):
            name = ("packed" if real else "full") + str(width)
            x = rng.random((5, 3, width), dtype=np.float32)
            if not real:
                x = x + 1j * rng.random(x.shape, dtype=np.float32)
            shape = (5, 3, width // 2 + 1 if real else width)
            f = np.empty(shape, np.complex64)
            with cp.fft_plan(x.shape, real=real) as p:
                p.forward_into(x, f)
            x.tofile(root / (name + ".input"))
            f.tofile(root / (name + ".python"))
            cases.append((name, x, f))

    subprocess.run(
        [
            "dotnet",
            "fsi",
            "--lib:../stackProcessing/src/Chunk",
            "--reference:" + str(managed.resolve()),
            "--exec",
            str(Path(__file__).with_suffix(".fsx")),
            str(root),
        ],
        check=True,
    )
    for name, x, f in cases:
        real = x.dtype == np.float32
        g = np.fromfile(root / (name + ".dotnet"), np.complex64).reshape(f.shape)
        ref = np.fft.rfftn(x) if real else np.fft.fftn(x)
        for spectrum in (g, f):
            np.testing.assert_allclose(spectrum, ref, rtol=1e-5, atol=1e-5)
        with cp.fft_plan(x.shape, real=real) as p:
            y = p.inverse_into(g, np.empty_like(x))
        restored = np.fromfile(root / (name + ".inverse"), x.dtype).reshape(x.shape)
        for result in (y, restored):
            np.testing.assert_allclose(result, x, rtol=1e-5, atol=1e-5)
        print(name, "passed in both directions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("managed", type=Path, help="Path to the matching ChunkProcessing.dll")
    args = parser.parse_args()
    with TemporaryDirectory() as directory:
        exchange(args.managed, Path(directory))
