import sys
import time

import numpy as np
from scipy import ndimage

op, n, source, dest, rounds = sys.argv[1:]
median = op == "median"
a = np.fromfile(source, dtype="<f4" if median else "u1").reshape((int(n),) * 3)
out = np.empty_like(a, dtype="float32" if median else "int32")
for i in range(int(rounds)):
    start = time.perf_counter_ns()
    if median:
        ndimage.median_filter(a, size=5, mode="constant", cval=0, output=out)
    else:
        ndimage.label(a, output=out)
    print("ms", (time.perf_counter_ns() - start) / 1e6, flush=True)
out.tofile(dest)
