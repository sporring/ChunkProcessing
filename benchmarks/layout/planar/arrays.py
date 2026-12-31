"""One comparison process. Input and output have X contiguous."""

import sys
import time
from pathlib import Path

import numpy as np

clock = time.perf_counter_ns
tool, case, side = sys.argv[1:]
n = int(side)
shape = (n, n)
dtype = (
    "u2"
    if case.startswith("u16")
    else "u1"
    if case.startswith("labels") or case == "disk"
    else "f4"
)
a = np.fromfile("input", dtype=dtype).reshape(shape)
cp = None
if tool == "python":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "bindings/python"))
    import chunkprocessing

    cp = chunkprocessing.open_backend()
    if chunkprocessing.API_REVISION < 11:
        raise RuntimeError("Need planar API")
    print("native", cp._lib._name)
    print("wrapper", chunkprocessing.__file__, chunkprocessing.API_REVISION)
elif case == "fft":
    from scipy import fft
elif case in ("disk", "conv") or case.startswith(("labels", "median")):
    from scipy import ndimage


def execute():
    if case == "fft":
        if cp:
            p = cp.fft_plan(shape, real=True)
            out = np.empty((n, n // 2 + 1), "c8")
            back = np.empty_like(a)
            work = np.empty(max(p.workspace_len(), p.workspace_len(True)), "f4")
        with open("times", "w") as log:
            for i in range(1, 5):
                if cp:
                    start = clock()
                    p.forward_into(a, out, work)
                    mid = clock()
                    p.inverse_into(out, back, work)
                    end = clock()
                else:
                    start = clock()
                    out = fft.rfft2(a, workers=1)
                    mid = clock()
                    back = fft.irfft2(out, s=shape, workers=1)
                    end = clock()
                print(mid - start, end - mid, file=log)
                back.tofile(f"back{i}")
                if not cp and i < 4:
                    del out, back
        if cp:
            p.close()
        out.tofile("output")
        return
    rounds = 10 if case.startswith("u16") or case in ("disk", "conv") else 7
    if case.startswith(("threshold", "u16")):
        level = 127 if case.startswith("u16") or case.endswith("ramp") else 0.125
        out = np.empty(shape, "u1" if case.endswith("-byte") else bool)
        call = (
            (lambda: cp.threshold_into(a, level, out))
            if cp
            else (lambda: np.greater(a, level, out=out))
        )
    elif case.startswith("labels"):
        out = np.empty(shape, "i4")
        if cp:
            parents = np.empty(cp.label_workspace_len(shape, 1), "u4")
            call = lambda: cp.label_into(a, 1, out, parents)
        else:
            call = lambda: ndimage.label(a, output=out)
    elif case.startswith("median"):
        out = np.empty_like(a)
        work = np.empty(25, "f4")
        call = (
            (lambda: cp.median_into(a, 2, out, scratch=work))
            if cp
            else (lambda: ndimage.median_filter(a, 5, output=out, mode="constant"))
        )
    elif case == "disk":
        footprint = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], bool)
        if cp:
            out = np.empty_like(a)
            call = lambda: cp.disk_into(a, "dilation", 1, out)
        else:
            call = lambda: ndimage.grey_dilation(
                a, footprint=footprint, mode="constant"
            )
    elif case == "conv":
        kernel = np.full((3, 3), 1 / 32, "f4")
        kernel[1, 1] = 6 / 32
        if cp:
            out = np.empty_like(a)
            call = lambda: cp.convolve_into(a, kernel, out)
        else:
            call = lambda: ndimage.convolve(a, kernel, mode="constant")
    else:
        raise ValueError(case)
    with open("times", "w") as log:
        allocate = not cp and case in ("conv", "disk")
        for i in range(rounds):
            start = clock()
            value = call()
            elapsed = clock() - start
            print(elapsed, file=log)
            if allocate:
                if i == rounds - 1:
                    out = value
                del value
    out.tofile("output")


execute()
