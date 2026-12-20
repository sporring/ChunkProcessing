"""Opt-in differential checks. No import of either neighboring repository."""

import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "bindings/python"))
import chunkprocessing as cp


def check():
    rng = np.random.default_rng(42)
    checks = 0

    def equal(a, b):
        nonlocal checks
        if a.dtype.kind == "f":
            tol = 2e-6 if a.itemsize == 4 else 2e-12
            np.testing.assert_allclose(a, b, rtol=tol, atol=tol)
        else:
            np.testing.assert_array_equal(a, b)
        checks += 1

    for shape in [(1, 1, 1), (3, 2, 7), (4, 7, 9), (2, 1, 31)]:
        for dtype in ("?", "u1", "i1", "u2", "i2", "u4", "i4", "f4", "f8"):
            for p in (0.0, 0.2, 0.6, 1.0):
                a = (rng.random(shape) < p).astype(dtype)
                equal(cp.edt_into(a, np.empty(shape)), ndi.distance_transform_edt(a))
                for k in (1, 2, 3):
                    expected, n = ndi.label(a, ndi.generate_binary_structure(3, k))
                    labels = np.empty_like(expected)
                    work = np.empty(cp.label_workspace_len(shape, k), np.uint32)
                    assert cp.label_into(a, k, labels, work) == n
                    equal(labels, expected)
                    labels[labels % 3 == 2] = 0
                    lo = np.empty((n, 3), np.intp)
                    hi = np.empty_like(lo)
                    present = np.empty(n, bool)
                    cp.boxes_into(labels, n, lo, hi, present)
                    boxes = [
                        tuple(slice(x, y) for x, y in zip(l, h)) if valid else None
                        for l, h, valid in zip(lo, hi, present)
                    ]
                    assert boxes == ndi.find_objects(labels, max_label=n)
                    checks += 1
    for w in range(2, 27):
        a = np.arange(w, dtype=np.uint16).reshape(1, 1, w)
        for n in range(1, 28):
            for order in (0, 1):
                ref = ndi.zoom(a, (1, 1, n / w), order=order)
                plan = cp.zoom_plan(a.shape, ref.shape, a.dtype, order)
                equal(plan.apply_into(a, np.empty_like(ref)), ref)
    for shape in [(1, 7), (4, 7), (2, 3, 5), (4, 7, 9), (1, 5, 1)]:
        for t in ("?", "u1", "i1", "u2", "i2", "u4", "i4", "f4", "f8"):
            a = rng.integers(0, 40, shape).astype(t)
            if a.dtype.kind in "if":
                a -= 20
            for order in range(1 if t == "?" else 2):
                for mode in ("constant", "nearest", "grid-constant"):
                    for grid in [False, True] if mode != "constant" else [False]:
                        ref = ndi.zoom(a, 1.7, order=order, mode=mode, grid_mode=grid)
                        plan = cp.zoom_plan(shape, ref.shape, t, order, mode, 0, grid)
                        equal(plan.apply_into(a, np.empty_like(ref)), ref)
                    coords = np.stack([rng.uniform(-1, n, (7, 5)) for n in shape])
                    ref = ndi.map_coordinates(a, coords, order=order, mode=mode)
                    equal(cp.sample_into(a, coords, order, mode, 0, np.empty_like(ref)), ref)
                for angle in (0, 30, 45, -17, 90, 180):
                    for reshape in (False, True):
                        ref = ndi.rotate(a, angle, axes=(0, -1), order=order, reshape=reshape)
                        plan = cp.rotate_plan(shape, t, angle, (0, -1), reshape, order)
                        equal(plan.apply_into(a, np.empty_like(ref)), ref)
    for shape in [(3, 7), (2, 5, 7)]:
        for t in ("u1", "u2"):
            a = rng.integers(0, 200, shape, dtype=t)
            for axes in [(0,), (-1,), (-1, 0), (0, -1)]:
                for dtype in ("f4", "f8"):
                    kw = {
                        "axes": axes,
                        "mode": ("nearest", "mirror")[: len(axes)],
                        "sigma": (1.1, 0.7)[: len(axes)],
                    }
                    ref = ndi.gaussian_filter(a, output=dtype, **kw)
                    equal(cp.gaussian_into(a, out=np.empty_like(ref), **kw), ref)
                for side in (3, 6):
                    kw = {"size": side, "axes": axes}
                    ref = ndi.maximum_filter(a, **kw)
                    equal(cp.grey_plan("maximum", t, **kw).apply_into(a, np.empty_like(a)), ref)
                    ref = ndi.median_filter(a, **kw)
                    equal(cp.median_plan(t, **kw).apply_into(a, np.empty_like(a)), ref)
    for axes in [(0, 1), (0, 2), (1, 2)]:
        a = rng.integers(0, 65535, (6, 7, 9), dtype=np.uint16)
        for angle in rng.uniform(-180, 180, 30):
            ref = ndi.rotate(a, angle, axes, order=1)
            plan = cp.rotate_plan(a.shape, a.dtype, angle, np.array(axes))
            equal(plan.apply_into(a, np.empty_like(ref)), ref)
    for shape in [(2, 7), (1, 4, 7), (5, 9, 13)]:
        for t in ("f4", "f8"):
            for mode in ("nearest", "reflect"):
                for axis in range(len(shape)):
                    for radius in (None, 1, 5):
                        a = rng.uniform(-1, 1, shape).astype(t)
                        a.flags.writeable = False
                        kw = {
                            "sigma": (0.6, 1.1, 1.4)[-a.ndim :],
                            "order": tuple(int(i == axis) for i in range(a.ndim)),
                            "radius": radius,
                            "mode": mode,
                        }
                        ref = ndi.gaussian_filter(a, **kw)
                        equal(cp.gaussian_into(a, out=np.empty_like(a), **kw), ref)
    for axes in [(0, 2), (2, 0)]:
        a = rng.integers(0, 200, (3, 6, 9), dtype=np.uint8)
        f = np.array([[0, 1, 0], [1, 1, 0]], bool)
        for op in ("minimum", "median", "dilation", "opening"):
            kw = {"axes": axes, "footprint": f}
            if axes == (2, 0) and op in ("dilation", "opening"):
                continue  # Unmatched footprint reversal stays with the host.
            ref = getattr(ndi, op + "_filter" if op in ("minimum", "median") else "grey_" + op)(
                a, **kw
            )
            plan = (
                cp.median_plan(a.dtype, **kw) if op == "median" else cp.grey_plan(op, a.dtype, **kw)
            )
            equal(plan.apply_into(a, np.empty_like(a)), ref)
    print(checks, "SciPy comparisons passed")


if __name__ == "__main__":
    check()
