"""Opt-in numerical comparison with the installed StackProcessing axis exports."""
import ctypes as c
import math
import os

import numpy as np

from u16 import Plane


def gaussian(sigma, radius):
    # StackConvolve.gaussianKernel converts each weight before summation.
    a = np.array([math.exp(-x*x / (2*sigma*sigma))
                  for x in range(-radius, radius+1)], dtype="f4")
    total = np.float32(0)
    for x in a:
        total += x
    return a / total


def main():
    native = c.CDLL(os.environ["LOWLEVEL"])
    cp = c.CDLL(os.environ["CHUNKPROCESSING_LIB"])
    rng = np.random.default_rng(42)
    counts = {"float32": 0, "uint16": 0}
    differences = dict.fromkeys(counts, 0)

    def compare(src, code, taps):
        d, h, w = src.shape
        name = src.dtype.name
        axis = "xyz"[code]
        baseline = getattr(native, f"sp_convolve_{name}_{axis}_slices")
        baseline.argtypes = [c.POINTER(c.c_void_p)]*2 + [c.c_void_p] + [c.c_int]*6
        baseline.restype = None
        candidate = getattr(cp, "cp_v1_convolve_axis_" + ("f32" if name == "float32" else "u16"))
        u, p = c.c_uint64, c.c_void_p
        candidate.argtypes = [u]*4 + [c.POINTER(Plane), u, c.c_int32, p, u, p, u]
        candidate.restype = c.c_int32
        planes = [a.copy() for a in src]
        pointers = (p*d)(*(a.ctypes.data for a in planes))
        expected = np.empty_like(src)
        outputs = (p*d)(*(a.ctypes.data for a in expected))
        baseline(pointers, outputs, taps.ctypes.data, w, h, d, taps.size, 0, d)
        actual = np.empty_like(src)
        r = taps.size//2 if axis == "z" else 0
        for z, dst in enumerate(actual):
            indices = range(max(0, z-r), min(d, z+r+1))
            table = (Plane*len(indices))(*(Plane(pointers[i], h*w, i) for i in indices))
            status = candidate(d, h, w, z, table, len(table), code, taps.ctypes.data,
                               taps.size, dst.ctypes.data, dst.size)
            if status:
                raise RuntimeError(status)
        msg = f"{src.shape}, {name}, {axis}, length {taps.size}"
        if name == "float32":
            np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6, err_msg=msg)
        else:
            np.testing.assert_array_equal(actual, expected, strict=True, err_msg=msg)
        differences[name] += np.count_nonzero(actual != expected)
        counts[name] += actual.size
        return actual

    for code, values, center in [
        (0, [12070,64950,5757,24685,29366,62365,49555], 25500),
        (1, [41578,18487,40871,38259,12279,44097,27252], 31817),
    ]:
        shape = (1, 1, 7) if code == 0 else (1, 7, 1)
        result = compare(np.array(values, dtype="u2").reshape(shape), code, gaussian(1, 3))
        assert result.flat[3] == center
    for w in [1,2,3,4,5,6,7,8,9,11,12,15,16,17,19,23,24,27,31,32,33,63,64,65,128,131]:
        shape = (15, 17, w)
        for src in [rng.uniform(-1,1,shape).astype("f4"), rng.integers(65536,size=shape,dtype="u2")]:
            for n in (1,3,5,7,9,11,13,31,63):
                weights = rng.uniform(-0.2,0.3,n).astype("f4")
                for code in range(3):
                    compare(src, code, weights)
            for chain in [(3,3,3), (2,4,6), (0,1,5)]:
                out = src
                for code, radius in enumerate(chain):
                    out = compare(out, code, gaussian(max(1, radius/3), radius))
    for name in counts:
        print(f"{name}: {counts[name]} samples, {differences[name]} unequal")


if __name__ == "__main__":
    main()
