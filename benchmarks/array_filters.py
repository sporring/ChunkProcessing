"""Opt-in single caller whole-array comparison. Requires SciPy and a release build."""

import statistics
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bindings/python"))
import chunkprocessing as cp


def measure(label, work, rust, scipy):
    timings = [[], []]
    outputs = [None, None]
    for i in range(8):
        for j in (i % 2, 1 - i % 2):
            run = (rust, scipy)[j]
            start = time.perf_counter_ns()
            outputs[j] = run()
            timings[j].append((time.perf_counter_ns() - start) / 1e6)
        if i in (0, 7):
            if label.startswith("Gaussian"):
                np.testing.assert_allclose(*outputs, atol=3, rtol=0)
            elif label.startswith("Sobel"):
                np.testing.assert_allclose(*outputs, atol=1e-5, rtol=1e-5)
            else:
                np.testing.assert_array_equal(*outputs)
    print(label, work, *[f"{t[0]:.3f} {statistics.median(t[1:]):.3f}" for t in timings])


def main():
    rng = np.random.default_rng(20261220)
    a = rng.integers(65536, size=(64, 96, 128), dtype="u2")
    out, ref = np.empty_like(a), np.empty_like(a)
    ball = ndi.generate_binary_structure(3, 1)
    print(
        "operation scratch_bytes native_first_ms native_median_ms scipy_first_ms scipy_median_ms"
    )
    for name, function, opts in (
        ("median", ndi.median_filter, {"size": 2}),
        ("maximum", ndi.maximum_filter, {"footprint": ball}),
        ("opening", ndi.grey_opening, {"footprint": ball}),
    ):
        plan = (
            cp.median_plan(a.dtype, boundary="reflect", **opts)
            if name == "median"
            else cp.grey_plan(name, a.dtype, boundary="reflect", **opts)
        )
        work = np.empty(plan.workspace(a.shape), a.dtype)
        measure(
            name,
            work.nbytes,
            partial(plan.apply_into, a, out, work),
            partial(function, a, output=ref, **opts),
        )
    work = np.empty(2 * 96 * 128, a.dtype)
    for mode in ("reflect", "nearest", "constant"):
        measure(
            "Gaussian-" + mode,
            work.nbytes,
            partial(cp.gaussian_into, a, 1, out, boundary=mode, scratch=work),
            partial(ndi.gaussian_filter, a, 1, output=ref, mode=mode),
        )
    f = rng.standard_normal(a.shape, dtype="f4")
    dst = np.empty_like(f)
    # Reuse a direction and the final output, with typed NumPy ufunc stores.
    ref, direction = np.empty_like(f), np.empty_like(f)

    def magnitude():
        ndi.sobel(f, 0, output=ref)
        np.square(ref, out=ref)
        for i in (1, 2):
            ndi.sobel(f, i, output=direction)
            np.square(direction, out=direction)
            np.add(ref, direction, out=ref)
        return np.sqrt(ref, out=ref)

    measure("Sobel", 0, lambda: cp.sobel_magnitude_into(f, dst), magnitude)


if __name__ == "__main__":
    main()
