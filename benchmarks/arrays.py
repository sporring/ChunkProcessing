"""Time the public NumPy/SciPy and qim3d operations in separate processes."""
import sys
import time

import numpy as np

backend, op, size, path, output, *extra = sys.argv[1:]
if op in ("convolve", "copy", "convolve-io"):
    from scipy import ndimage

    shape = (int(size),) * 3
    if extra:
        h, w, k, kernel_path = extra
        shape = (int(size), int(h), int(w))
        taps = np.fromfile(kernel_path, dtype="<f4").reshape((int(k),) * 3)
        weights = np.flip(taps).copy()  # convolve reverses the kernel
    else:
        weights = np.full((3, 3, 3), 1 / 32, dtype=np.float32)
        weights[1, 1, 1] = 6 / 32

    def read_volume():
        return np.fromfile(path, dtype="<f4").reshape(shape)

    if op == "convolve":
        src = read_volume()
    for i in range(10):
        start = time.perf_counter_ns()
        if op != "convolve":
            src = read_volume()
        result = src if op == "copy" else ndimage.convolve(src, weights, mode="constant", cval=0)
        if op != "convolve":
            result.tofile(output)
            del src
        print("ms", (time.perf_counter_ns() - start) / 1e6)
        if i < 9:
            del result
    if op == "convolve":
        result.tofile(output)
    sys.exit(0)
src = np.fromfile(path, dtype="<u2" if op == "threshold" else "u1").reshape((int(size),)*3)
if backend == "qim3d":
    import qim3d

    if op == "threshold":
        # Strict >127 is equivalent to >=128 for integral samples.
        apply = qim3d.filters.Threshold(127)
    else:
        func = getattr(qim3d.morphology, op)
        origin = (0, -1, 0) if op == "dilate" else (-1, 0, -1)
        def apply(a):
            return func(a, kernel=(2, 2, 2), origin=origin, mode="constant", cval=0)
elif op == "threshold":
    dest = np.empty(src.shape, dtype=np.bool_ if backend == "numpy-bool" else np.uint8)
    def apply(a):
        return np.greater_equal(a, np.uint16(128), out=dest)
else:
    from scipy import ndimage

    func = ndimage.maximum_filter if op == "dilate" else ndimage.minimum_filter
    def apply(a):
        return func(a, size=2, origin=(-1, 0, -1), mode="constant", cval=0)

for i in range(10):
    start = time.perf_counter_ns()
    result = apply(src)
    print("ms", (time.perf_counter_ns() - start) / 1e6)
    if i < 9:
        del result
result.tofile(output)
