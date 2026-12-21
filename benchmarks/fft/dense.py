"""Opt-in resident real FFT comparison. Set PYTHONPATH and CHUNKPROCESSING_LIB."""

import argparse
import ctypes as c
from time import perf_counter_ns

import chunkprocessing as cp
import numpy as np


def ms(t):
    return (perf_counter_ns() - t) * 1e-6


def fftw(path):
    lib = c.CDLL(path)
    i, p = c.c_int, c.c_void_p
    for op in ("r2c", "c2r"):
        fn = getattr(lib, "fftwf_plan_dft_" + op + "_3d")
        fn.argtypes = [i, i, i, p, p, c.c_uint]
        fn.restype = p
    lib.fftwf_execute.argtypes = [p]
    lib.fftwf_execute.restype = None
    lib.fftwf_destroy_plan.argtypes = [p]
    lib.fftwf_destroy_plan.restype = None
    return lib


def verify(a, b):
    # Avoid extra image-sized allocations during verification.
    diff = norm = 0.0
    for x, y in zip(a, b):
        diff += np.sum(abs(x - y) ** 2, dtype=np.float64)
        norm += np.sum(abs(y) ** 2, dtype=np.float64)
    assert diff**0.5 < 2e-5 * norm**0.5


def run(lib, shape):
    d, h, w = shape
    x = np.random.default_rng(42).random(shape, dtype=np.float32) - 0.5
    ref = np.fft.rfftn(x)
    f = np.empty_like(ref, dtype=np.complex64, order="C")
    y = np.empty_like(x)
    t = perf_counter_ns()
    plan = cp.fft_plan(shape)
    cp_time = ms(t)
    work = np.empty(max(plan.workspace_len(), plan.workspace_len(True, consume=True)), np.float32)
    t = perf_counter_ns()
    fw = lib.fftwf_plan_dft_r2c_3d(d, h, w, x.ctypes.data, f.ctypes.data, 64)
    bw = lib.fftwf_plan_dft_c2r_3d(d, h, w, f.ctypes.data, y.ctypes.data, 64)
    fftw_time = ms(t)
    if not fw or not bw:
        raise RuntimeError("FFTW estimate failed")
    scale = np.float32(1 / x.size)
    try:
        for i in range(6):
            for use_cp in (i % 2 == 0, i % 2 != 0):
                t = perf_counter_ns()
                if use_cp:
                    plan.forward_into(x, f, work)
                else:
                    lib.fftwf_execute(fw)
                forward = ms(t)
                verify(f, ref)
                t = perf_counter_ns()
                if use_cp:
                    plan.inverse_consume(f, y, work)
                else:
                    lib.fftwf_execute(bw)
                    y *= scale
                inverse = ms(t)
                verify(y, x)
                name, dt = ("python", cp_time) if use_cp else ("fftw", fftw_time)
                print(f"{w}x{h}x{d},{name},{i},{dt:.5f},{forward:.5f},{inverse:.5f}")
    finally:
        plan.close()
        lib.fftwf_destroy_plan(fw)
        lib.fftwf_destroy_plan(bw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("fftw3f", help="Path to a local single precision FFTW library")
    lib = fftw(parser.parse_args().fftw3f)
    print("xyz,method,round,plan_ms,forward_ms,inverse_ms")
    with cp.fft_plan((1, 1, 1)):
        pass  # Load the shared library before measuring planning.
    for shape in [(7, 65, 97), (32, 96, 128), (128, 128, 128), (32, 512, 512), (256, 256, 256)]:
        run(lib, shape)
