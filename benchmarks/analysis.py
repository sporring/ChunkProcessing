"""Opt-in whole-array measurements. Run in an isolated single-worker process."""

import os
import statistics
import subprocess
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bindings/python"))
import chunkprocessing as cp


def measure(label, run, verify, work=0, repeat=5):
    timings = []
    for i in range(repeat + 1):
        start = time.perf_counter_ns()
        value = run()
        timings.append((time.perf_counter_ns() - start) / 1e6)
        if i in (0, repeat):
            verify(value)
        del value
    print(f"{label},{work},{timings[0]:.4f},{statistics.median(timings[1:]):.4f}", flush=True)


def fresh(a, op, side):
    return cp.grey_plan(op, a.dtype, boundary="reflect", size=side).apply_into(a, np.empty_like(a))


def setup(a, op, side):
    plan = cp.grey_plan(op, a.dtype, boundary="reflect", size=side)
    plan.workspace(a.shape)
    return plan


def public():
    from qim3d import filters, morphology

    a = np.random.default_rng(20261220).integers(65536, size=(64, 96, 128), dtype="u2")
    for op, call, oracle in [
        ("maximum", partial(filters.maximum, a, size=7), ndi.maximum_filter),
        ("opening", partial(morphology.opening, a, kernel=7), ndi.grey_opening),
    ]:
        check = partial(np.testing.assert_array_equal, oracle(a, size=7))
        for mode in ("original", "require"):
            os.environ["QIM3D_BACKEND"] = mode
            measure(f"public-{op}-7-{mode}", call, check)


def rectangles():
    a = np.random.default_rng(42).integers(65536, size=(64, 96, 128), dtype="u2")
    out = np.empty_like(a)
    for op, ref in [("maximum", ndi.maximum_filter), ("opening", ndi.grey_opening)]:
        for side in (3, 5, 6, 7, 9, 15):
            plan = cp.grey_plan(op, a.dtype, boundary="reflect", size=side)
            work = np.empty(plan.workspace(a.shape), a.dtype)
            check = partial(np.testing.assert_array_equal, ref(a, size=side))
            label = f"{op}-{side}"
            measure(
                label + "-setup",
                partial(setup, a, op, side),
                lambda p: p.workspace(a.shape),
                repeat=101,
            )
            measure(label + "-reuse", partial(plan.apply_into, a, out, work), check, work.nbytes)
            measure(label + "-fresh", partial(fresh, a, op, side), check, work.nbytes)
            measure(label + "-scipy", partial(ref, a, size=side), check)

    def sobel():
        return np.sqrt(sum(ndi.sobel(a, i) ** 2 for i in range(3)))

    check = partial(np.testing.assert_array_equal, sobel())
    measure("sobel-u16", lambda: cp.sobel_magnitude_into(a, np.empty(a.shape, "f4")), check)
    measure("sobel-scipy", sobel, check)


def derivative_reference(a, method):
    if method == "gaussian":
        return np.stack(
            [ndi.gaussian_filter(a, 1, order=v, mode="nearest") for v in np.eye(3, dtype=int)]
        )
    if method == "centered4":
        sm = ndi.gaussian_filter(np.pad(a, 2, mode="edge"), 1, mode="nearest")
        weights = np.array([1, -8, 0, 8, -1]) / 12
        return np.stack(
            [
                ndi.correlate1d(sm, weights, axis=i, mode="nearest")[2:-2, 2:-2, 2:-2]
                for i in range(3)
            ]
        )
    sm = ndi.gaussian_filter(a, 1, mode="nearest")
    return np.stack([ndi.correlate1d(sm, [-0.5, 0, 0.5], axis=i, mode="nearest") for i in range(3)])


def derivatives():
    a = np.random.default_rng(42).standard_normal((64, 96, 128), dtype="f4")
    for method in ("gaussian", "centered", "centered4"):
        check = partial(
            np.testing.assert_allclose, derivative_reference(a, method), atol=2e-5, rtol=2e-5
        )
        measure(
            "gradient-" + method,
            lambda m=method: cp.gradient_into(a, 1, np.empty((3, *a.shape), a.dtype), boundary="nearest", method=m),
            check,
            (cp.tensor_plan(a.dtype, 1, 0, method=method).workspace(a.shape) - 3 * a[0].size)
            * a.itemsize,
        )
        measure("gradient-scipy-" + method, partial(derivative_reference, a, method), check)
    sm = ndi.gaussian_filter(a, 1, mode="nearest")
    expected = []
    for i in range(3):
        for j in range(i, 3):
            if i == j:
                expected.append(ndi.correlate1d(sm, [1, -2, 1], axis=i, mode="nearest"))
            else:
                d = ndi.correlate1d(sm, [-0.5, 0, 0.5], axis=j, mode="nearest")
                expected.append(ndi.correlate1d(d, [-0.5, 0, 0.5], axis=i, mode="nearest"))
    check = partial(np.testing.assert_allclose, np.stack(expected), atol=2e-5, rtol=2e-5)
    measure(
        "hessian",
        lambda: cp.hessian_into(a, 1, np.empty((6, *a.shape), a.dtype), boundary="nearest"),
        check,
        5 * a[0].nbytes,
    )


def tensor(method):
    import resource

    if method == "st":
        import structure_tensor as st

    a = np.random.default_rng(42).standard_normal((48, 64, 96), dtype="f4")

    def run():
        if method == "st":
            with np.errstate(all="ignore"):
                return st.eig_special_3d(
                    st.structure_tensor_3d(a, 1, 6), full=False, eigenvalue_order="asc"
                )
        plan = cp.tensor_plan(a.dtype, 1, 6, vectors="smallest", method=method)
        return plan.apply_into(
            a, np.empty((3, *a.shape), a.dtype), np.empty((3, *a.shape), a.dtype)
        )

    times = []
    for i in range(6):
        start = time.perf_counter_ns()
        result = run()
        times.append((time.perf_counter_ns() - start) / 1e6)
        if i != 5:
            del result
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    mib = rss / (1024**2 if sys.platform == "darwin" else 1024)
    vals, vec = result
    if method != "st":
        vals = vals[::-1]  # Match NumPy's ascending order for verification.
    g = derivative_reference(a, "gaussian" if method == "st" else method)[::-1]
    matrix = np.empty((*a.shape, 3, 3), float)
    for i in range(3):
        for j in range(3):
            matrix[..., i, j] = ndi.gaussian_filter(g[i] * g[j], 6, mode="nearest")
    expected, basis = np.linalg.eigh(matrix)
    np.testing.assert_allclose(np.moveaxis(vals, 0, -1), expected, rtol=2e-5, atol=2e-5)
    dot = np.abs(np.sum(np.moveaxis(vec, 0, -1) * basis[..., 0], axis=-1))
    stable = (expected[..., 1] - expected[..., 0]) > 1e-3 * expected[..., 2]
    if method != "st":
        np.testing.assert_allclose(dot[stable], 1, atol=2e-5)
    work = (
        0
        if method == "st"
        else cp.tensor_plan(a.dtype, 1, 6, vectors="smallest", method=method).workspace(a.shape) * a.itemsize
    )
    print(
        f"tensor-{method},{work},{times[0]:.4f},{statistics.median(times[1:]):.4f},rss_MiB={mib:.2f},nonfinite={np.sum(~np.isfinite(dot))}"
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["--consumer"]:
        public()
    elif len(sys.argv) > 1:
        tensor(sys.argv[1])
    else:
        print("operation,native_work_bytes,first_ms,warm_ms")
        rectangles()
        derivatives()
        if os.name == "posix":
            for variant in ("gaussian", "centered", "centered4", "st"):
                subprocess.run([sys.executable, "-B", __file__, variant], check=True)
