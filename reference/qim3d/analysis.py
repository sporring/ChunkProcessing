"""Opt-in numerical comparison with SciPy and structure-tensor 0.3.4."""

import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "bindings/python"))
import chunkprocessing as cp


def spatial():
    rng = np.random.default_rng(42)
    checks = 0
    for shape in [(2, 1), (4, 7), (3, 1, 7), (4, 7, 9), (9, 8, 7)]:
        for t in ("?", "u1", "i1", "u2", "i2", "u4", "i4", "f4", "f8"):
            if t == "?":
                a = rng.random(shape) > 0.5
            elif t[0] == "f":
                a = rng.normal(size=shape).astype(t)
            else:
                lim = np.iinfo(t)
                a = rng.integers(lim.min, lim.max, shape, dtype=t, endpoint=True)
                # SciPy's 32-bit stores can clip directional responses. Use
                # exact signed directions, then apply each arithmetic rule.
                directions = [ndi.sobel(a, i, output=np.int64) for i in range(a.ndim)]
                with np.errstate(invalid="ignore"):
                    wrapped = np.sqrt(sum(d.astype(t) ** 2 for d in directions))
                squares = sum(d.astype(object) ** 2 for d in directions)
                wide = np.sqrt(squares.astype(np.float64)).astype(wrapped.dtype)
                for policy, expected in (("wrap", wrapped), ("wide", wide)):
                    result = cp.sobel_magnitude_into(a, np.empty_like(expected), directional=policy)
                    np.testing.assert_array_equal(result, expected)
                    checks += 1
            original = a.copy()
            a.flags.writeable = False
            for mode in ("constant", "nearest", "wrap", "reflect", "mirror"):
                for side in (3, 5, 6, 7, 9, 15, None):
                    size = (side,) * a.ndim if side else (7, 4, 8)[-a.ndim :]
                    origin = tuple(
                        -(v // 2) if i == 0 else (v - 1) // 2 for i, v in enumerate(size)
                    )
                    kw = {"size": size, "origin": origin, "cval": 1}
                    boundary = "periodic" if mode == "wrap" else mode
                    for op, ref in (
                        ("minimum", ndi.minimum_filter),
                        ("maximum", ndi.maximum_filter),
                        ("erosion", ndi.grey_erosion),
                        ("dilation", ndi.grey_dilation),
                        ("opening", ndi.grey_opening),
                        ("closing", ndi.grey_closing),
                        ("white_tophat", ndi.white_tophat),
                        ("black_tophat", ndi.black_tophat),
                    ):
                        if t == "?" and "tophat" in op:
                            continue
                        expected = ref(a, mode=mode, **kw)
                        plan = cp.grey_plan(op, a.dtype, boundary=boundary, **kw)
                        result = plan.apply_into(a, np.empty_like(a))
                        np.testing.assert_array_equal(
                            result, expected, err_msg=str((shape, t, op, kw))
                        )
                        checks += 1
            np.testing.assert_array_equal(original, a)
    print(checks, "rectangle and Sobel comparisons passed")


def gradient(a, sigma, method):
    grad = np.empty((3, *a.shape), a.dtype)
    cp.gradient_into(a, sigma, grad, method=method)
    return grad


def direction(a, b):
    # Component axis first. Preserve gradient sign.
    norm = np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0)
    mask = norm > np.max(norm) * 1e-4
    cos = (a * b).sum(axis=0)[mask] / norm[mask]
    return np.percentile(np.degrees(np.arccos(cos.clip(-1, 1))), [50, 95])


def five_point(a, sigma, *, extend):
    # Independent reference only. The native implementation never pads an image.
    source = np.pad(a, 2, mode="edge") if extend else a
    smooth = ndi.gaussian_filter(source, sigma, mode="nearest")
    weights = np.array([1, -8, 0, 8, -1]) / 12
    g = np.stack([ndi.correlate1d(smooth, weights, axis=i, mode="nearest") for i in range(3)])
    return g[:, 2:-2, 2:-2, 2:-2] if extend else g


def border_stats(label, angles, distances):
    p95 = [
        np.percentile(angles[m], 95)
        for m in (distances < 2, (distances >= 2) & (distances < 5), distances >= 5)
    ]
    top = angles >= np.percentile(angles, 95)
    print(
        label,
        "p95 degrees 0-1 / 2-4 / 5+",
        np.round(p95, 5),
        "outer fraction of top 5%",
        np.mean(distances[top] < 2),
    )


def accuracy():
    import structure_tensor as st

    step = (np.arange(129) >= 64).astype(float).reshape(1, 1, 129)
    z, y, x = np.indices((17, 21, 25), dtype=float)
    pattern = np.sin(0.42 * z + 0.38 * y + 0.13 * x) + np.cos(0.2 * y + 0.82 * x)
    fiber = np.exp(-((y - 0.4 * z - 7) ** 2 + (x - 0.7 * z - 6) ** 2) / 10)
    fiber += 0.03 * np.sin(0.31 * y + 0.09 * x)
    distance = np.minimum.reduce([z, y, x, 16 - z, 20 - y, 24 - x])
    print("outer two voxel share", np.mean(distance < 2))
    for sigma in (1, 2, 3):
        sampled, centered = [
            gradient(step, sigma, m)[2, 0, 0, 64] for m in ("gaussian", "centered")
        ]
        g = gradient(pattern, sigma, "gaussian")
        ref = np.stack(
            [
                ndi.gaussian_filter(pattern, sigma, order=v, mode="nearest")
                for v in np.eye(3, dtype=int)
            ]
        )
        np.testing.assert_allclose(g, ref, rtol=1e-10, atol=1e-10)
        gc = gradient(pattern, sigma, "centered")
        smooth = ndi.gaussian_filter(pattern, sigma, mode="nearest")
        for axis in range(3):
            np.testing.assert_allclose(
                gc[axis],
                ndi.correlate1d(smooth, [-0.5, 0, 0.5], axis=axis, mode="nearest"),
                rtol=1e-10,
                atol=1e-10,
            )
        print(
            "sigma",
            sigma,
            "peaks",
            sampled,
            centered,
            "gradient median/p95 degrees",
            direction(g, gc),
        )
        with np.errstate(invalid="ignore", divide="ignore"):
            ev, vec = st.eig_special_3d(
                st.structure_tensor_3d(fiber, sigma, 3), full=True, eigenvalue_order="asc"
            )
        g4 = gradient(pattern, sigma, "centered4")
        np.testing.assert_allclose(
            g4, five_point(pattern, sigma, extend=True), atol=1e-10, rtol=1e-10
        )
        print(
            "centered4 step",
            gradient(step, sigma, "centered4")[2, 0, 0, 64],
            "gradient median/p95 degrees",
            direction(g, g4),
        )
        # Isolate stencil order from the boundary change with the old
        # nearest-smoothed exterior and the same five-point formula.
        ux, uy, uz = five_point(fiber, sigma, extend=False)[::-1]
        fields = np.stack(
            [
                ndi.gaussian_filter(p, 3, mode="nearest")
                for p in (ux * ux, uy * uy, uz * uz, ux * uy, ux * uz, uy * uz)
            ]
        )
        _, old = st.eig_special_3d(fields, full=True, eigenvalue_order="asc")
        old_angle = np.degrees(np.arccos(np.abs((old[0] * vec[0]).sum(0)).clip(0, 1)))
        border_stats("five-point old boundary", old_angle, distance)
        for method in ("gaussian", "centered", "centered4"):
            vals = np.empty_like(ev)
            basis = np.empty_like(vec)
            cp.tensor_plan(fiber.dtype, sigma, 3, vectors="full", method=method).apply_into(
                fiber, vals[::-1], basis[::-1]
            )
            if method == "gaussian":
                np.testing.assert_allclose(vals, ev, atol=1e-10, rtol=1e-10)
            valid = ((ev[1] - ev[0]) > 1e-3 * ev[-1]) & np.isfinite(vec[0]).all(axis=0)
            dot = (vec[0] * basis[0]).sum(axis=0)[valid]
            orient = np.degrees(np.arccos(np.abs(dot).clip(0, 1)))
            if method == "gaussian":
                np.testing.assert_allclose(np.abs(dot), 1, atol=1e-7)
            else:
                border_stats(method, orient, distance[valid])
            if method == "centered4":
                assert np.percentile(orient, 95) < 0.15
                assert np.linalg.norm(vals - ev) / np.linalg.norm(ev) < 0.007
            print(
                "fiber",
                method,
                "relative L2 values",
                np.linalg.norm(vals - ev) / np.linalg.norm(ev),
                "excluded",
                valid.size - valid.sum(),
                "orientation median/p95",
                np.percentile(orient, [50, 95]),
                "sign reversals",
                (dot < 0).sum(),
            )
    # Nearly planar data has two closely spaced small eigenvalues.
    # Check the residual without treating a small gap as a stable orientation.
    a = x + 1e-4 * pattern
    fields = st.structure_tensor_3d(a, 1, 3)
    with np.errstate(invalid="ignore", divide="ignore"):
        ev, vec = st.eig_special_3d(fields, eigenvalue_order="asc")
    vals, basis = np.empty((2, 3, *a.shape))
    cp.tensor_plan(a.dtype, 1, 3, vectors="smallest", method="gaussian").apply_into(a, vals[::-1], basis)
    xx, yy, zz, xy, xz, yz = fields
    vx, vy, vz = basis
    residual = (
        np.stack(
            [xx * vx + xy * vy + xz * vz, xy * vx + yy * vy + yz * vz, xz * vx + yz * vy + zz * vz]
        )
        - vals[0] * basis
    )
    assert np.max(np.abs(residual)) < 1e-10
    near = (vals[1] - vals[0]) < 1e-3 * vals[2]
    print(
        "near ties",
        near.sum(),
        "of",
        near.size,
        "maximum residual",
        np.max(np.abs(residual)),
        "reference nonfinite",
        np.count_nonzero(~np.isfinite(vec)),
        "maximum eigenvalue difference",
        np.max(np.abs(ev - vals)),
    )
    a = np.ones((5, 6, 7))
    with np.errstate(invalid="ignore", divide="ignore"):
        _, vec = st.eig_special_3d(st.structure_tensor_3d(a, 1, 3), eigenvalue_order="asc")
    v, b = np.empty((2, 3, *a.shape))
    cp.tensor_plan(a.dtype, 1, 3, vectors="smallest").apply_into(a, v[::-1], b)
    assert not v.any() and np.isfinite(b).all()
    print(
        "constant vector components, reference nonfinite",
        np.count_nonzero(~np.isfinite(vec)),
        "of",
        vec.size,
    )


if __name__ == "__main__":
    spatial()
    accuracy()
