"""One-worker complete Python calls, no SciPy or sibling imports."""

import statistics
import time
import tracemalloc

import chunkprocessing as cp
import numpy as np


def time_call(name, src, dtype, apply, work=None, output_shape=None):
    dst = np.empty(output_shape or src.shape, dtype)
    scratch = None if work is None else np.empty(*work)
    snapshot = src.copy()
    for fresh in (False, True):

        def run(fresh=fresh):
            output = np.empty_like(dst) if fresh else dst
            answer = apply(output, None if fresh else scratch)
            if answer is not output:
                raise AssertionError("Destination replaced")
            return output

        start = time.perf_counter_ns()
        result = run()
        warm = (time.perf_counter_ns() - start) / 1e6
        expected = result.copy()
        np.testing.assert_array_equal(expected, dst)
        samples = []
        for _ in range(7):
            start = time.perf_counter_ns()
            result = run()
            samples.append((time.perf_counter_ns() - start) / 1e6)
            np.testing.assert_array_equal(result, expected)
        tracemalloc.start()
        result = run()
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        np.testing.assert_array_equal(result, expected)
        np.testing.assert_array_equal(src, snapshot)
        print(
            name,
            "x".join(map(str, src.shape)),
            "fresh" if fresh else "reuse",
            f"{warm:.3f}",
            f"{statistics.median(samples):.3f}",
            peak,
            dst.nbytes,
            0 if scratch is None else scratch.nbytes,
            sep=",",
        )


def filters(a):
    line = (max(a.shape), np.float32)
    time_call(
        "sobel", a, np.float64, lambda dst, _: cp.sobel_magnitude_into(a, dst, directional="wide")
    )
    time_call(
        "partial",
        a,
        np.float32,
        lambda dst, w: cp.gaussian_derivative_into(a, 1.0, dst, boundary="reflect", order=(0, 0, 1), scratch=w),
        line,
    )
    time_call(
        "smooth", a, np.float32, lambda dst, w: cp.gaussian_into(a, 1.0, dst, boundary="reflect", scratch=w), line
    )
    plan = cp.zoom_plan(a.shape, a.shape, a.dtype, order=3, prefilter=True)
    time_call(
        "cubic",
        a,
        a.dtype,
        lambda dst, w: plan.apply_into(a, dst, w),
        (plan.workspace(), np.float64),
    )
    x = a.astype(np.float32)
    time_call(
        "six",
        x,
        np.float32,
        lambda dst, w: cp.gaussian_derivative_into(x, 1.0, dst, boundary="reflect", axes=(-1,), order=6, scratch=w),
        line,
    )
    for name, p in [
        (
            "ordered",
            cp.grey_plan(
                "maximum",
                a.dtype,
                size=(4, 3),
                axes=(2, 0),
                origin=(1, -1),
                boundary=("periodic", "constant"),
                cval=7,
            ),
        ),
        ("maximum", cp.grey_plan("maximum", a.dtype, boundary="reflect", size=3)),
        ("median", cp.median_plan(a.dtype, boundary="reflect", size=3)),
    ]:
        time_call(
            name,
            a,
            np.float32,
            lambda dst, w, p=p: p.apply_into(a, dst, w),
            (p.workspace(a.shape), p.workspace_dtype),
        )


def objects(a):
    time_call(
        "edt", a, np.float64, lambda dst, w: cp.edt_into(a, dst, w), (3 * max(a.shape), np.float64)
    )

    def label(dst, work):
        if work is None:
            work = np.empty(cp.label_workspace_len(a.shape, 2), np.uint32)
        cp.label_into(a, 2, dst, work)
        return dst

    time_call("label", a, np.int32, label, (cp.label_workspace_len(a.shape, 2), np.uint32))

    labels = label(np.empty(a.shape, np.int32), None)
    n = int(labels.max())
    half = 2 * n * np.dtype(np.intp).itemsize

    def boxes(dst, _):
        starts = dst[:half].view(np.intp).reshape(n, 2)
        stops = dst[half : 2 * half].view(np.intp).reshape(n, 2)
        mask = dst[2 * half :].view(bool)
        result = cp.boxes_into(labels, n, starts, stops, mask)
        assert all(got is want for got, want in zip(result, (starts, stops, mask)))
        return dst

    time_call("boxes", labels, np.uint8, boxes, output_shape=(2 * half + n,))


if __name__ == "__main__":
    print("operation,shape,storage,warm_ms,median_ms,python_peak_bytes,out_bytes,work_bytes")
    rng = np.random.default_rng(42)
    for shape in [(1, 31, 65), (17, 33, 67), (64, 96, 128)]:
        src = rng.integers(0, 2**32, shape, dtype=np.uint32)
        src.flags.writeable = False
        filters(src)
        objects(src[0] > 2**31)
