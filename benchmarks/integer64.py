"""Issue #8 single-worker benchmarks with caller-owned, reused destinations."""

import argparse
import csv
import ctypes as c
import sys
from fractions import Fraction
from statistics import median
from time import perf_counter_ns

import chunkprocessing as cp
import numpy as np
from test_integer64 import interpolate


def measure(name, run, out, expected):
    def once():
        start = perf_counter_ns()
        run()
        return (perf_counter_ns() - start) / 1e6

    first = once()
    np.testing.assert_array_equal(out, expected)
    warm = once()
    samples = [once() for _ in range(7)]
    np.testing.assert_array_equal(out, expected)
    ms = median(samples)
    writer.writerow(
        [
            name,
            out.size,
            round(first, 6),
            round(warm, 6),
            round(ms, 6),
            round(out.size / ms / 1000, 3),
        ]
    )


def plane(n, compare):
    rng = np.random.default_rng(42)
    src = rng.integers(0, 1000, (4, n, n), dtype=np.int64)
    dst = np.empty(src.shape, bool)
    expected = src > 500
    measure("threshold", lambda: cp.threshold_into(src, 500, dst), dst, expected)
    if compare:
        measure("numpy", lambda: np.greater(src, 500, out=dst), dst, expected)

    # In-bounds exact dyadic coordinates. Independent integer ramp formula.
    if compare:
        from scipy import ndimage
    src = np.arange(4 * n * n, dtype=np.int64).reshape(4, n, n)
    scale = 2**24
    q = rng.integers(0, (np.array([3, n - 1, n - 1]) * scale)[:, None, None], (3, n, n))
    expected = ((q[0] * n + q[1]) * n + q[2] + scale // 2) // scale
    xyz = q / scale
    out = np.empty_like(expected)

    def call():
        cp.sample_into(src, xyz, 1, "constant", 0, out)

    measure("ramp", call, out, expected)
    if compare:
        measure(
            "scipy",
            lambda: ndimage.map_coordinates(
                src, xyz, order=1, output=out, prefilter=False
            ),
            out,
            expected,
        )
    src += 2**53
    measure("offset", call, out, expected + 2**53)


def extremes():
    rng = np.random.default_rng(3)
    src = rng.bit_generator.random_raw((3, 4, 5))
    points = rng.random((3, 1024)) * np.array([2, 3, 4])[:, None]
    expected = np.array([interpolate(src, q) for q in points.T], np.uint64)
    out = np.empty(65536, np.uint64)
    fields = np.tile(points, 64)
    measure(
        "full-width",
        lambda: cp.sample_into(src, fields, 1, "constant", 0, out),
        out,
        np.tile(expected, 64),
    )


def replay(n, wide):
    # Private ABI, no new public Python operation. One count per key means
    # every exact hit wraps and the model is reusable across timed calls.
    fn = cp._library().cp_v1_equalize_keys_u64
    fn.argtypes = [c.c_void_p, c.c_uint64] * 6
    fn.restype = c.c_int32
    high = 2**64 - 1 if wide else 2**53 + 4096
    low = 0 if wide else 2**53
    keys = np.array([low, high], np.uint64)
    values = [low, low + 1, (low + high) // 2, high - 1, high]
    target = [
        round(low + Fraction(high - low, 4) + Fraction(x - low, 2)) for x in values
    ]
    src = np.resize(np.array(values, np.uint64), n)
    dst = np.empty_like(src)
    ranks = np.zeros(2, np.uint64)
    model = [
        src,
        keys,
        np.ones(2, np.uint64),
        np.arange(3, dtype=np.uint64),
        ranks,
        dst,
    ]
    args = [v for a in model for v in (a.ctypes.data, a.size)]

    def call():
        if fn(*args):
            raise RuntimeError("replay failed")

    measure(
        "sparse-full" if wide else "sparse",
        call,
        dst,
        np.resize(np.array(target, np.uint64), n),
    )
    np.testing.assert_array_equal(ranks, [0, 0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--references", action="store_true", help="Include NumPy and SciPy timings"
    )
    opts = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "operation",
            "samples",
            "first_ms",
            "warm_ms",
            "median_ms",
            "million_samples_s",
        ]
    )
    for side in [64, 255, 256, 512, 1024]:
        plane(side, opts.references)
    extremes()
    for size in [257, 4096, 65536, 262144]:
        replay(size, False)
        replay(size, True)
