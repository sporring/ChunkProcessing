"""Check 30 native integer casts and time four of them. See README.md at 2bb1331."""
import ctypes as c
import sys
import time

import numpy as np


def main():
    old, new = (c.CDLL(path) for path in sys.argv[1:])
    n = 1024**2
    timed = {"u16_u8", "i16_u8", "i32_u16", "u8_u16"}
    rng = np.random.default_rng(42)
    types = {f"{s}{b}": np.dtype(f"{s}{b // 8}") for s in "iu" for b in (8, 16, 32)}
    print("operation,samples,round,position,route,calls,batch_ns")
    for a, src_type in types.items():
        lo, hi = np.iinfo(src_type).min, np.iinfo(src_type).max
        src = rng.integers(lo, hi + 1, n, dtype=src_type)
        src[:3] = [lo, 0, hi]
        src.flags.writeable = False
        for b, dst_type in types.items():
            if a == b:
                continue
            bounds = np.iinfo(dst_type)
            expected = np.clip(src.astype(np.int64), bounds.min, bounds.max).astype(dst_type)
            dst = np.empty(n + 2, dtype=dst_type)
            name = f"{a}_{b}"
            funcs = []
            for lib in old, new:
                fn = getattr(lib, "cp_v1_cast_" + name)
                fn.argtypes = [c.c_void_p, c.c_uint64, c.c_void_p, c.c_uint64]
                fn.restype = c.c_int32
                funcs.append(fn)
            args = src.ctypes.data, n, dst[1:].ctypes.data, n
            for turn in range(11 if name in timed else 1):
                for position in range(2):
                    idx = (turn + position) % 2
                    call = funcs[idx]
                    dst.fill(43)
                    start = time.perf_counter_ns()
                    status = call(*args)
                    ns = time.perf_counter_ns() - start
                    if status or dst[0] != 43 or dst[-1] != 43 or not np.array_equal(expected, dst[1:-1]):
                        raise ValueError(f"{name} status {status} or incorrect output")
                    if name in timed:
                        route = "candidate" if idx else "baseline"
                        print(f"{name},{n},{turn},{position},{route},1,{ns}")


if __name__ == "__main__":
    main()
