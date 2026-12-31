"""Check production Python medians against complete matched.m volumes."""

import sys
from pathlib import Path

import chunkprocessing as cp
import numpy as np


def check(root):
    count = 0
    for name in ("ramp", "noise", "smooth", "bone"):
        shape = (12, 128, 128) if name == "bone" else (12, 80, 129)
        for bits in (8, 16):
            dtype = np.dtype(f"<u{bits // 8}")
            src = np.fromfile(root / f"{name}-{bits}.raw", dtype).reshape(shape)
            src.flags.writeable = False
            for side in (3, 5, 7):
                r = side // 2
                n = cp.median_preferred_scratch_len(shape, dtype, r)
                work = np.full(n, 77, dtype)
                for mode, pad in (("zero", "zeros"), ("reflect", "symmetric")):
                    path = root / f"{name}-{bits}-{pad}-{side}.expected"
                    expected = np.fromfile(path, dtype).reshape(shape)
                    out = ~expected
                    cp.median_into(src, r, out, boundary=mode, scratch=work)
                    np.testing.assert_array_equal(out, expected, err_msg=str(path))
                    count += 1
    print(f"{count} complete production volumes matched MATLAB")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
