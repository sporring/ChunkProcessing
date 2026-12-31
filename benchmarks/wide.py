"""Single-worker wide correlation and reflected Gaussian on matching release libraries."""

import argparse
import csv
import sys
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bindings.python import _native


def measure(writer, builds, src, operation, parameter):
    dst = np.empty_like(src)
    if operation == "correlation":
        weights = parameter
        size = len(weights)
        # Exact dyadic weights and small integers keep every sum representable.
        # Evaluate one full volume independently, outside the measurements.
        radius = size // 2
        padded = np.pad(src, radius)
        expected = np.zeros(src.shape, dtype=np.float64)
        for offset in np.ndindex(weights.shape):
            region = tuple(slice(i, i + n) for i, n in zip(offset, src.shape))
            expected += padded[region] * float(weights[offset])
        if src.dtype.kind == "u":
            expected = np.clip(np.rint(expected), 0, 65535).astype(src.dtype)

        def run(lib):
            return _native.correlate_into(lib, src, weights, dst)

    else:
        size = parameter
        scratch = np.empty(2 * src.shape[1] * src.shape[2], dtype=src.dtype)

        def run(lib):
            return _native.gaussian_zyx_into(lib, src, size, dst, boundary="reflect", scratch=scratch)

        # These seeded volumes agree across the measured builds. Other inputs
        # can legitimately differ from historical SciPy at truncation boundaries.
        expected = run(builds["candidate"]).copy()

    def check():
        for lib in builds.values():
            dst.fill(0)
            if run(lib) is not dst:
                raise RuntimeError("Unexpected destination")
            np.testing.assert_array_equal(dst, expected, strict=True)

    check()
    names = list(builds)
    times = {key: [] for key in names}
    for i in range(14):
        shift = (i // 2) % len(names)
        order = names[shift:] + names[:shift]
        for name in order if i % 2 == 0 else reversed(order):
            lib = builds[name]
            start = perf_counter_ns()
            run(lib)
            times[name].append((perf_counter_ns() - start) / 1e6)
    check()
    for name, samples in times.items():
        writer.writerow([operation, size, src.dtype, *src.shape, name, median(samples[2:]), *samples])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--fma-only", type=Path, help="Optional intermediate build before row reuse")
    args = parser.parse_args()
    paths = {k: v.resolve() for k, v in vars(args).items() if v}
    if len(set(paths.values())) != len(paths):
        parser.error("Use distinct release libraries")
    builds = {name: _native._load(str(Path(path).resolve()))[0] for name, path in paths.items()}
    if None in builds.values():
        parser.error("All release libraries must load")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow([
        "operation", "kernel_side_or_sigma", "dtype", "depth", "height", "width",
        "build", "median_ms", "warm1_ms", "warm2_ms", *[f"run{i}_ms" for i in range(1, 13)],
    ])
    rng = np.random.default_rng(42)
    for dtype in ("f8", "u2"):
        for shape in [(31, 65, 97), (64, 96, 128), (8, 192, 512), (5, 47, 2048)]:
            src = rng.integers(0, 2000, shape, dtype="u2").astype(dtype)
            src.flags.writeable = False
            for n in ([3, 7] if shape[2] == 128 else [3]):
                weights = rng.integers(-4, 6, (n, n, n)).astype("f8" if dtype == "f8" else "f4") / 32
                measure(writer, builds, src, "correlation", weights)
    for sigma in (1.0, 3.0):
        src = rng.integers(0, 65536, (64, 96, 128), dtype="u2")
        src.flags.writeable = False
        measure(writer, builds, src, "gaussian", sigma)


if __name__ == "__main__":
    main()
