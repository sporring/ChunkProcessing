"""Opt-in dense spatial benchmarks with preallocated results and a SciPy oracle."""

import sys
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bindings/python"))
import chunkprocessing as cp


def measure(name, native, reference, scratch=0):
    times = [[], []]
    for i in range(6):
        for j in (i % 2, 1 - i % 2):
            run = (native, reference)[j]
            start = perf_counter_ns()
            value = run()
            times[j].append((perf_counter_ns() - start) / 1e6)
            if j == 0:
                actual = value
            else:
                expected = value
        if isinstance(actual, list):
            assert actual == expected
        elif isinstance(actual, tuple):
            for a, b in zip(actual, expected, strict=True):
                np.testing.assert_array_equal(a, b)
        elif actual.dtype == np.float64 and name.startswith("gaussian"):
            np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=2e-12)
        elif actual.dtype == np.float32:
            np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-6)
        else:
            np.testing.assert_array_equal(actual, expected)
    a, b = times
    x, y = median(a[1:]), median(b[1:])
    print(f"{name},{scratch},{a[0]:.3f},{b[0]:.3f},{x:.3f},{y:.3f},{y / x:.2f}", flush=True)


def gaussian_axes(a):
    for dtype in (np.float32, np.float64):
        out = np.empty(a.shape, dtype)
        floating = a.astype(dtype)
        ref = np.empty_like(out)
        for label, sigma in (
            ("x", (0, 0, 1)),
            ("y", (0, 1, 0)),
            ("z", (1, 0, 0)),
            ("zyx", (1, 1, 1)),
        ):
            for src in (a, floating):
                length = max(a.shape) if src is a else (sum(sigma) - 1) * a.shape[1] * a.shape[2]
                line = np.empty(length, dtype)
                measure(
                    f"gaussian_{src.dtype}_{out.dtype}_{label}",
                    partial(cp.gaussian_into, src, sigma, out, scratch=line),
                    partial(ndi.gaussian_filter, src, sigma, output=ref),
                    line.nbytes,
                )


def main():
    rng = np.random.default_rng(42)
    a = rng.integers(0, 256, (64, 96, 128), dtype=np.uint16)
    mask = a < 32
    labels = np.empty(a.shape, np.int32)
    expected = np.empty_like(labels)
    print("operation,scratch_bytes,cp_first_ms,scipy_first_ms,cp_ms,scipy_ms,speedup")
    if "--gaussian" in sys.argv:
        return gaussian_axes(a)
    for k in (1, 2, 3):
        work = np.empty(cp.label_workspace_len(a.shape, k), np.uint32)
        structure = ndi.generate_binary_structure(3, k)
        measure(
            f"label_{k}",
            lambda k=k, work=work: (cp.label_into(mask, k, labels, work), labels),
            lambda structure=structure: (ndi.label(mask, structure, expected), expected),
            work.nbytes,
        )
    n = int(labels.max())
    boxes = (np.empty((n, 3), np.intp), np.empty((n, 3), np.intp), np.empty(n, bool))

    def native_boxes():
        lo, hi, present = cp.boxes_into(labels, n, *boxes)
        return [
            (slice(z, Z), slice(y, Y), slice(x, X)) if ok else None
            for z, y, x, Z, Y, X, ok in zip(*lo.T, *hi.T, present)
        ]

    baseline = ndi.find_objects(labels, n)
    assert native_boxes() == baseline
    timings = []
    for _ in range(6):
        start = perf_counter_ns()
        cp.boxes_into(labels, n, *boxes)
        timings.append((perf_counter_ns() - start) / 1e6)
    print(f"boxes_only,0,{timings[0]:.3f},,{median(timings[1:]):.3f},,")
    # Both sides return Python slices for the end-to-end box timing.
    measure(
        "boxes_with_slices",
        native_boxes,
        partial(ndi.find_objects, labels, n),
        sum(t.nbytes for t in boxes),
    )
    d = np.empty(a.shape)
    expected_d = np.empty_like(d)
    line = np.empty(3 * max(a.shape))
    measure(
        "edt",
        partial(cp.edt_into, mask, d, line),
        lambda: (ndi.distance_transform_edt(mask, distances=expected_d), expected_d)[1],
        line.nbytes,
    )
    coords = np.indices(a.shape, dtype=float)
    coords += 0.125
    b = np.empty_like(a)
    c = np.empty_like(a)
    measure(
        "sample",
        partial(cp.sample_into, a, coords, 1, "nearest", 0, b),
        partial(ndi.map_coordinates, a, coords, order=1, mode="nearest", output=c),
    )
    for op, plan, other in [
        (
            "zoom",
            cp.zoom_plan(a.shape, tuple(i // 2 for i in a.shape), a.dtype),
            partial(ndi.zoom, a, 0.5, order=1),
        ),
        (
            "rotate",
            cp.rotate_plan(a.shape, a.dtype, 17, axes=(1, 2)),
            partial(ndi.rotate, a, 17, axes=(1, 2), order=1),
        ),
    ]:
        b = np.empty(plan.output_shape, a.dtype)
        measure(op, partial(plan.apply_into, a, b), partial(other, output=np.empty_like(b)))
    b = np.empty(a.shape, np.float32)
    line = np.empty(max(a.shape), np.float32)
    measure(
        "gaussian_u16_f32",
        partial(cp.gaussian_into, a, 1, b, scratch=line),
        partial(ndi.gaussian_filter, a, 1, output=np.empty_like(b)),
        line.nbytes,
    )


if __name__ == "__main__":
    main()
