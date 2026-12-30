"""Run with PYTHONPATH=bindings/python and a release CHUNKPROCESSING_LIB."""

import csv
import os
import statistics
import sys
import time
import tracemalloc

import _native
import chunkprocessing as cp
import numpy as np


def main():
    report = csv.writer(sys.stdout, lineterminator="\n")
    report.writerow(
        ["case", "first_ms", "warmup_ms", "median_ms", "Msamples_s", "python_peak_B", "work_B"]
    )
    shape = (64, 96, 128)
    old = os.environ.get("CP_BASELINE")
    lib = _native.load_matched(os.environ["CHUNKPROCESSING_LIB"])
    if lib is None:
        raise RuntimeError("Matching release library required")

    def measure(name, run, check, work=0):
        times = []
        for i in range(9):
            t = time.perf_counter_ns()
            result = run()
            times.append((time.perf_counter_ns() - t) / 1e6)
            if i in (0, 8):
                check(result)
        tracemalloc.start()
        run()
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        ms = statistics.median(times[2:])
        report.writerow(
            [
                name,
                *(f"{v:.3f}" for v in [times[0], times[1], ms, np.prod(shape) / ms / 1e3]),
                peak,
                work,
            ]
        )

    z, y, x = np.indices(shape, dtype=np.float64)
    src = (128 * z + 16 * y + 4 * x).astype(np.uint16)
    rgb = np.zeros((*shape, 3), src.dtype)
    rgb[..., 1] = src
    channel = rgb[..., 1]
    out = np.empty_like(src)
    coords = (z + 0.25, y + 0.5, x + 0.25)
    expected = src + 32 * (z < 63) + 8 * (y < 95) + (x < 127)

    def sample(library, image):
        return _native.sample_into(library, image, coords, 1, "nearest", 0, out)

    def verify(result):
        np.testing.assert_array_equal(result, expected)

    if old:
        baseline = _native._load(os.path.abspath(old))[0]
        measure("baseline_dense", lambda: sample(baseline, src), verify)
    measure("dense", lambda: sample(lib, src), verify)
    measure("channel", lambda: sample(lib, channel), verify)
    np.testing.assert_array_equal(channel, src)
    np.testing.assert_array_equal(rgb[..., ::2], 0)
    opts = {"boundary": "reflect", "order": (1, 0, 0), "radius": 4}
    n = cp.gaussian_derivative_workspace_bytes(shape, src.dtype, 1, **opts)
    scratch = np.empty(n // 8, np.float64)
    # A linear ramp gives one spatial response along Z, constant along Y and X.
    ramp = np.pad(np.arange(64) * 128, 4, mode="symmetric")
    t = np.arange(-4, 5, dtype=float)
    g = np.exp(-0.5 * t * t)
    response = np.lib.stride_tricks.sliding_window_view(ramp, 9) @ (g * t / g.sum())
    oracle = np.broadcast_to(np.rint(response)[:, None, None], shape)
    measure(
        "integer_derivative",
        lambda: cp.gaussian_derivative_into(src, 1, out, **opts, scratch=scratch),
        lambda a: np.testing.assert_array_equal(a, oracle),
        n,
    )
    f = src.astype(np.float32)
    result = np.empty_like(f)
    line = np.empty(2 * shape[1] * shape[2], f.dtype)

    def bounds(v):
        if v != (0.0, float(f.max()), False, False):
            raise AssertionError(v)

    measure("float_bounds", lambda: cp.float_bounds(f), bounds)
    maxima = src + 128 * (z < 63) + 16 * (y < 95) + 4 * (x < 127)
    for policy in ("total", "propagate"):
        measure(
            "max_" + policy,
            lambda p=policy: cp.maximum_into(f, result, policy=p),
            lambda v: np.testing.assert_array_equal(v, maxima),
        )

    # Independent separable smoothing at reflected edges of a linear ramp.
    def axis(n):
        return np.lib.stride_tricks.sliding_window_view(
            np.pad(np.arange(n), 4, mode="symmetric"), 9
        ) @ (g / g.sum())

    smoothed = 128 * axis(64)[:, None, None] + 16 * axis(96)[None, :, None] + 4 * axis(128)
    for policy in ("standard", "propagate"):
        measure(
            "smooth_" + policy,
            lambda p=policy: cp.gaussian_into(f, 1, result, boundary="reflect", scratch=line, policy=p),
            lambda v: np.testing.assert_allclose(v, smoothed, rtol=3e-7),
            line.nbytes,
        )

    # One active NaN forces exceptional arithmetic across the full call.
    f[32, 48, 64] = np.nan
    smoothed[28:37, 44:53, 60:69] = np.nan
    measure(
        "smooth_nan",
        lambda: cp.gaussian_into(f, 1, result, boundary="reflect", scratch=line, policy="propagate"),
        lambda v: np.testing.assert_allclose(v, smoothed, rtol=3e-7, equal_nan=True),
        line.nbytes,
    )


if __name__ == "__main__":
    main()
