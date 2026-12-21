"""Compare Float64 Gaussian policies. See QIM_BUFFERS.md for reproduction."""

import argparse
import csv
import os
import statistics
import sys
import time

import _native
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scipy", action="store_true")
    args = parser.parse_args()
    lib = _native.load_matched(os.environ["CHUNKPROCESSING_LIB"])
    baseline = os.environ.get("CP_BASELINE")
    old = _native.load_matched(baseline) if baseline else None
    if lib is None or (baseline and old is None):
        raise RuntimeError("Matching release libraries required")

    shape = (64, 96, 128)
    src = np.random.default_rng(42).normal(size=shape)
    dst = np.empty_like(src)
    work = np.empty(2 * shape[1] * shape[2])
    report = csv.writer(sys.stdout, lineterminator="\n")
    report.writerow(
        ["data", "path", "first_ms", "warmup_ms", "median_ms", "Msamples_s"]
    )

    def measure(data, path, run, check):
        times = []
        for i in range(9):
            start = time.perf_counter_ns()
            result = run()
            times.append((time.perf_counter_ns() - start) / 1e6)
            if i in (0, 8):
                check(result)
        ms = statistics.median(times[2:])
        report.writerow(
            [data, path, *(f"{v:.3f}" for v in [*times[:2], ms, src.size / ms / 1e3])]
        )

    def smooth(library, policy):
        return _native.gaussian_into(
            library, src, 1.0, dst, scratch=work, policy=policy
        )

    limit = np.finfo(np.float64).max / 4

    def dispatch():
        lo, hi, bad, neg = _native.float_bounds(lib, src)
        strict = bad or neg or lo < -limit or hi > limit
        return smooth(lib, "propagate" if strict else "standard")

    # Independent finite reference using reflected samples and all nine taps.
    taps = np.exp(-0.5 * np.arange(-4, 5) ** 2)
    taps /= taps.sum()
    expected = src
    for axis in range(3):
        pad = [(0, 0)] * 3
        pad[axis] = (4, 4)
        windows = np.lib.stride_tricks.sliding_window_view(
            np.pad(expected, pad, mode="symmetric"), 9, axis=axis
        )
        expected = np.einsum("...i,i->...", windows, taps)

    def close(result):
        np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)

    if args.scipy:
        from scipy.ndimage import gaussian_filter

        measure("finite", "scipy", lambda: gaussian_filter(src, 1.0, output=dst), close)

    bounds = (src.min(), src.max(), False, False)
    measure(
        "finite",
        "scan",
        lambda: _native.float_bounds(lib, src),
        lambda result: np.testing.assert_equal(result, bounds),
    )
    measure("finite", "standard", lambda: smooth(lib, "standard"), close)

    # A mode tuple with line scratch forces the scalar reference traversal.
    line = np.empty(max(shape))
    reference = np.empty_like(src)

    def exact(result):
        np.testing.assert_array_equal(np.isnan(result), np.isnan(reference))
        valid = ~np.isnan(reference)
        np.testing.assert_array_equal(
            result[valid].view(np.uint64), reference[valid].view(np.uint64)
        )

    def compare(data):
        _native.gaussian_into(
            lib,
            src,
            1.0,
            reference,
            mode=("reflect",) * 3,
            scratch=line,
            policy="propagate",
        )
        if data == "finite":
            close(reference)
        if old is not None:
            measure(data, "previous", lambda: smooth(old, "propagate"), exact)
        measure(data, "propagate", lambda: smooth(lib, "propagate"), exact)
        measure(data, "dispatch", dispatch, close if data == "finite" else exact)

    compare("finite")
    src[32, 48, 64] = np.nan
    compare("one_nan")
    src[32, 48, 64] = 0.0
    src[20:32, 30:42, 40:52] = np.finfo(np.float64).max
    src[32:44, 30:42, 40:52] = -np.finfo(np.float64).max
    compare("extreme")


if __name__ == "__main__":
    main()
