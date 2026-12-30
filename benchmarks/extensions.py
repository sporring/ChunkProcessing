"""Opt-in whole-array calls. Run against a matching release build."""

from functools import partial
from time import perf_counter

import numpy as np
from scipy import ndimage as ndi
from spatial import cp, measure


def shear(a, shifts, ref):
    coords = np.indices(a.shape, dtype=float)
    for i in range(3):
        for j in (2, 1, 0):
            if i == j:
                continue
            q = shifts[i][j]
            size = [1] * 3
            size[j] = a.shape[j]
            coords[i] += np.linspace(-q, q, a.shape[j]).reshape(size)
    return ndi.map_coordinates(a, coords, output=ref, mode="nearest", order=1)


def run():
    rng = np.random.default_rng(42)
    shape = (64, 96, 128)
    start = perf_counter()
    cp._library()
    print(f"Native load and signature setup {(perf_counter() - start) * 1e3:.3f} ms")
    print("case,scratch_bytes,first_cp_ms,first_ref_ms,cp_ms,ref_ms,speedup")
    for t in (np.float32, np.float64):
        a = rng.standard_normal(shape).astype(t)
        out = np.empty_like(a)
        ref = np.empty_like(a)

        # Both tests use a known finite, mixed-sign image, without negative zeros.
        def bounds(a=a):
            lo, hi, bad, neg = cp.float_bounds(a)
            assert not bad and not neg
            return lo, hi

        def reductions(a=a):
            return a.min(), a.max()

        measure(f"bounds_{a.dtype}", bounds, reductions)

        def checked_maximum(check, out, a=a):
            check()
            return cp.maximum_into(a, out)

        measure(
            f"checked_maximum_{a.dtype}",
            partial(checked_maximum, bounds, out),
            partial(checked_maximum, reductions, ref),
        )
    a = rng.integers(0, 65536, shape, dtype="u2")
    shifts = [[0, 3, -2], [-1, 0, 2], [4, -1, 0]]
    plan = cp.shear_plan(shape, a.dtype, shifts)
    measure(
        "shear",
        partial(plan.apply_into, a, np.empty_like(a)),
        partial(shear, a, shifts, np.empty_like(a)),
    )
    a = rng.standard_normal(shape).astype("f4")
    out = np.empty_like(a)
    ref = np.empty_like(a)
    line = np.empty(max(shape), a.dtype)
    orders = (0, 1, 1)
    measure(
        "gaussian_011",
        partial(cp.gaussian_derivative_into, a, 1, out, boundary="reflect", order=orders, scratch=line),
        partial(ndi.gaussian_filter, a, 1, order=orders, output=ref),
        line.nbytes,
    )
    f = rng.standard_normal((3, 3, 3))
    for op in ("erosion", "opening"):
        plan = cp.grey_plan(op, a.dtype, boundary="reflect", structure=f)
        work = np.empty(plan.workspace(shape), a.dtype)
        measure(
            op,
            partial(plan.apply_into, a, out, work),
            partial(getattr(ndi, "grey_" + op), a, structure=f, output=ref),
            work.nbytes,
        )
    for mode in ("constant", "nearest"):
        plan = cp.zoom_plan(shape, (48, 72, 96), a.dtype, 3, mode, prefilter=True)
        work = np.empty(plan.workspace(), float)
        out = np.empty(plan.output_shape, a.dtype)
        measure(
            f"cubic_{mode}",
            partial(plan.apply_into, a, out, work),
            partial(ndi.zoom, a, 0.75, order=3, mode=mode, output=np.empty_like(out)),
            work.nbytes,
        )


if __name__ == "__main__":
    run()
