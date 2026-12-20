"""Opt-in direct comparisons of dense extensions with SciPy ndimage."""

import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "bindings/python"))
import chunkprocessing as cp


def check():
    rng = np.random.default_rng(42)
    checks = 0

    def equal(out, ref):
        nonlocal checks
        if out.dtype.kind == "f":
            tol = 2e-5 if out.itemsize == 4 else 1e-10
            np.testing.assert_allclose(out, ref, rtol=tol, atol=tol)
        else:
            np.testing.assert_array_equal(out, ref)
        checks += 1

    modes = ("constant", "nearest", "wrap", "reflect", "mirror")
    for dtype in ("u1", "i1", "u2", "i2", "u4", "i4", "f4", "f8"):
        for shape in [(5, 6, 9), (1, 4, 8), (3, 1, 1), (3, 4, 131)]:
            if dtype.startswith("f"):
                a = rng.standard_normal(shape).astype(dtype)
            else:
                lim = np.iinfo(dtype)
                a = rng.integers(lim.min, lim.max, shape, dtype=dtype, endpoint=True)
            a.flags.writeable = False
            out = np.empty_like(a)
            for shifts in (
                [[0, 3, -2], [-1, 0, 2], [4, -1, 0]],
                [[0, -2, 3], [2, 0, -1], [-3, 1, 0]],
            ):
                coords = np.indices(shape, dtype=float)
                for i in range(3):
                    for j in (2, 1, 0):
                        if i == j:
                            continue
                        q = shifts[i][j]
                        s = [1] * 3
                        s[j] = shape[j]
                        coords[i] += np.linspace(-q, q, shape[j]).reshape(s)
                coords.flags.writeable = False
                for order in (0, 1):
                    ref = ndi.map_coordinates(a, coords, order=order, mode="nearest")
                    equal(cp.shear_plan(shape, dtype, shifts, order).apply_into(a, out), ref)
                    equal(cp.sample_into(a, coords, order, "nearest", 0, out), ref)
            for offset in ([5.1, 4.5, -0.6], [-4.7, 0.5, 12.4]):
                matrix = np.eye(3)
                equal(
                    cp.affine_plan(shape, shape, dtype, matrix, offset, 1, "nearest").apply_into(
                        a, out
                    ),
                    ndi.affine_transform(a, matrix, offset, order=1, mode="nearest"),
                )
            if a.dtype.kind != "f":
                a = rng.integers(30, 90, shape, dtype=dtype)
            for mode in modes:
                if dtype == "u4":
                    continue
                for axes in [(0, 2), (0, 1, 2)]:
                    k = (2, 4) if len(axes) == 2 else (3, 1, 2)
                    heights = rng.integers(-7, 8, k).astype(float)
                    if a.dtype.kind == "f":
                        heights /= 3
                    mask = rng.random(k) > 0.25
                    mask.flat[0] = True
                    kw = {
                        "axes": axes,
                        "mode": mode,
                        "cval": 30,
                        "structure": heights,
                        "origin": (-1, 1) if len(k) == 2 else (1, 0, -1),
                    }
                    for footprint in (None, mask):
                        for op in (
                            "erosion",
                            "dilation",
                            "opening",
                            "closing",
                            "white_tophat",
                            "black_tophat",
                        ):
                            fn = getattr(ndi, op if "hat" in op else "grey_" + op)
                            plan = cp.grey_plan(op, dtype, footprint, **kw)
                            equal(plan.apply_into(a, out), fn(a, footprint=footprint, **kw))
                if a.dtype.kind == "f":
                    for order in range(1, 6):
                        for orders in [(order, 0), (1, order), (order, order)]:
                            kw = {
                                "axes": (2, 0),
                                "mode": (mode, "reflect"),
                                "order": orders,
                                "cval": -0.5,
                                "radius": (2, 3),
                            }
                            equal(
                                cp.gaussian_derivative_into(a, (0.9, 1.3), out, **kw),
                                ndi.gaussian_filter(a, (0.9, 1.3), **kw),
                            )
    # Keep unsigned extremes in the suite including deliberate divergences.
    for dtype, base in (("u1", 0), ("u2", 0), ("i1", -128), ("i2", -32768)):
        a = np.array([[base, base + 1, base + 2]], dtype)
        f = np.array([[0, 4, 0]])
        out = cp.grey_plan("erosion", dtype, structure=f).apply_into(a, np.empty_like(a))
        equal(out, (a.astype(np.int64) - 4).astype(dtype))
        wide = cp.grey_plan("erosion", dtype, structure=f, arithmetic="wide")
        equal(wide.apply_into(a, np.empty_like(a)), np.full_like(a, base))
        observed = ndi.grey_erosion(a, structure=f)
        historical = a[:, [0, 0, 1]]
        print(
            dtype,
            "erosion at the lower limit, SciPy",
            observed.tolist(),
            "pinned result",
            historical.tolist(),
            "saturated minimum",
            base,
        )
    large = np.full((1, 3), 100, np.uint32)
    f = np.array([[0, 0, 4]])
    equal(
        cp.grey_plan("erosion", "u4", structure=f).apply_into(large, np.empty_like(large)),
        large - 4,
    )
    print(
        "SciPy UInt32 erosion center (mathematical 96):", ndi.grey_erosion(large, structure=f)[0, 1]
    )
    for dtype in ("f4", "f8"):
        # Exercise the exceptional-value path and both contiguous and strided lines.
        for axis in (0, 1, 2):
            a = rng.standard_normal((7, 11, 71)).astype(dtype)
            for value in (0.0, np.inf, -np.inf, np.nan, -0.0):
                a[3, 4, 36] = value
                lo, hi, bad, neg = cp.float_bounds(a)
                finite = a[np.isfinite(a)]
                assert (lo, hi, bad, neg) == (
                    finite.min(),
                    finite.max(),
                    not np.isfinite(value),
                    value == 0.0 and np.signbit(value),
                )
                for order in range(1, 6):
                    kw = {"axes": (axis,), "order": order, "mode": "constant", "cval": 0.25}
                    equal(
                        cp.gaussian_derivative_into(a, 1, np.empty_like(a), **kw),
                        ndi.gaussian_filter(a, 1, **kw),
                    )
        for shape in ((1, 4), (3, 7), (4, 1, 7), (3, 6, 9)):
            a = rng.standard_normal(shape).astype(dtype)
            a.flags.writeable = False
            coords = rng.uniform(-2, 9, (a.ndim, 127))
            coords[:, :7] = np.array([[0, n - 1, -1e-6, n - 1 + 1e-6, -20, 32, 0.5] for n in shape])
            coords.flags.writeable = False
            for order in range(2, 6):
                for mode in ("constant", "nearest", "grid-constant"):
                    kw = {"order": order, "mode": mode, "cval": 0.375, "prefilter": True}
                    out = np.empty(coords.shape[1:], dtype)
                    equal(
                        cp.sample_into(a, coords, out=out, **kw),
                        ndi.map_coordinates(a, coords, **kw),
                    )
                    for grid in (False, True):
                        if grid and mode == "constant":
                            continue
                        ref = ndi.zoom(a, 1.35, grid_mode=grid, **kw)
                        plan = cp.zoom_plan(shape, ref.shape, dtype, grid_mode=grid, **kw)
                        equal(plan.apply_into(a, np.empty_like(ref)), ref)
                    for angle in (0, 90, 27.5):
                        axes = (0, a.ndim - 1)
                        ref = ndi.rotate(a, angle, axes, **kw)
                        plan = cp.rotate_plan(shape, dtype, angle, axes, **kw)
                        equal(plan.apply_into(a, np.empty_like(ref)), ref)
    print(checks, "extension comparisons passed")


if __name__ == "__main__":
    check()
