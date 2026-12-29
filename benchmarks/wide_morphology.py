"""Optional typed versus wide non-flat morphology. Requires NumPy and a paired native library."""

import sys
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bindings/python"))
import chunkprocessing as cp


def transform(src, heights, sign):
    # Independent full-volume reference, outside the timed region. The
    # limited range in this benchmark makes both profiles exactly comparable.
    out = None
    reduce = np.minimum if sign < 0 else np.maximum
    for p, h in np.ndenumerate(heights):
        offset = tuple(sign * (i - 1) for i in p)
        vote = np.roll(src, offset, (0, 1, 2)) + sign * int(h)
        if out is None:
            out = vote
        else:
            reduce(out, vote, out=out)
    return out


def measure(a, kind, h, expected):
    plans = [
        cp.grey_plan(kind, a.dtype, structure=h, boundary="periodic", arithmetic=m)
        for m in ("typed", "wide")
    ]
    work = [np.empty(p.workspace(a.shape), p.workspace_dtype) for p in plans]
    times = [[], []]
    out = np.empty_like(a)
    for i in range(6):
        for j in (i % 2, 1 - i % 2):
            out.fill(0)
            start = perf_counter_ns()
            plans[j].apply_into(a, out, work[j])
            times[j].append((perf_counter_ns() - start) / 1e6)
            np.testing.assert_array_equal(out, expected)
    for name, w, t in zip(("typed", "wide"), work, times, strict=True):
        print(f"{a.dtype},{kind},{name},{w.nbytes},{t[0]:.3f},{median(t[1:]):.3f}")


def run():
    rng = np.random.default_rng(42)
    a = rng.integers(40, 210, (64, 96, 128), dtype="u1")
    h = rng.integers(-9, 10, (3, 3, 3))
    erosion = transform(a.astype(np.int64), h, -1)
    opening = transform(erosion, h, 1)
    print("dtype,operation,arithmetic,cache_bytes,first_ms,median_ms")
    for dtype in ("u1", "u2", "u4"):
        src = a.astype(dtype, copy=False)
        measure(src, "erosion", h, erosion)
        measure(src, "opening", h, opening)


if __name__ == "__main__":
    run()
