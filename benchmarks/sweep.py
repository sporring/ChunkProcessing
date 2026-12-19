"""Opt-in asymmetric Float32 kernel sweep. Only time the direct client calls."""
import argparse
import csv
import hashlib
from pathlib import Path
import sys
import tempfile

import numpy as np

from run import VOLUME_CASES, command, run

RESIDENT_ONLY = ("dotnet-abi", "python-abi", "rust-window")


def reference(values, weights):
    # Linear convolution with the reversed kernel equals StackProcessing correlation.
    size = tuple(n + k - 1 for n, k in zip(values.shape, weights.shape))
    axes = (0, 1, 2)
    a = np.fft.rfftn(values.astype(np.float64), s=size, axes=axes)
    b = np.fft.rfftn(np.flip(weights).astype(np.float64), s=size, axes=axes)
    full = np.fft.irfftn(a * b, s=size, axes=axes)
    r = len(weights) // 2
    return full[tuple(slice(r, r + n) for n in values.shape)].copy()


def digest(a):
    return hashlib.sha256(a).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("--shape", nargs=3, type=int, default=(64, 96, 128), metavar=("Z", "Y", "X"))
    parser.add_argument("--kernels", nargs="+", type=int, choices=(3, 5, 7, 11), default=(3, 5, 7, 11))
    parser.add_argument("--backends", nargs="+", choices=[*VOLUME_CASES, *RESIDENT_ONLY], default=["rust"])
    parser.add_argument("--io", action="store_true", help="Include read and write in the timer")
    parser.add_argument("--staged", action="store_true", help="Also measure Rust with copied windows")
    args = parser.parse_args()
    if sys.byteorder != "little" or min(args.shape) < 1:
        parser.error("Use a little-endian host and positive dimensions")
    if args.staged and "rust" not in args.backends:
        parser.error("--staged requires Rust")
    if args.io and set(args.backends).intersection(RESIDENT_ONLY):
        parser.error("Window and adapter comparisons use resident data")
    build = args.build.resolve()
    d, h, w = args.shape
    operation = "convolve-io" if args.io else "convolve"
    csvout = csv.writer(sys.stdout, lineterminator="\n")
    csvout.writerow(["backend", "case", "depth", "height", "width", "kernel",
                     "input_sha256", "kernel_sha256", "output_sha256", "max_abs_error",
                     "wall_ms", "peak_mib", "first_ms", "warm1_ms", "warm2_ms",
                     *[f"run{i}_ms" for i in range(1, 8)]])
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        src, taps, dst = (directory / name for name in ("source", "weights", "output"))
        values = np.random.default_rng(20261219).uniform(-1, 1, args.shape).astype("<f4")
        values.tofile(src)
        for k in args.kernels:
            rng = np.random.default_rng(20261219 + k)
            weights = rng.uniform(-1, 1, (k, k, k))
            weights = (weights / np.abs(weights).sum()).astype("<f4")
            weights.tofile(taps)
            expected = reference(values, weights)
            for backend in args.backends:
                cases = [operation]
                if backend == "rust" and args.staged:
                    cases.append(operation + "-staged")
                for case in cases:
                    params = [case, str(d), src, dst, str(h), str(w), str(k), taps]
                    if backend == "rust-window":
                        cmd = command("rust", ["convolve-window", *params[1:]], build)
                    elif backend == "dotnet-abi":
                        cmd = ["dotnet", build / "dotnet/bin/Bindings/release/Bindings.dll", *params]
                    elif backend == "python-abi":
                        cmd = [sys.executable, "-B", "bindings/python_abi.py", *params]
                    else:
                        cmd = command(backend, params, build)
                    samples, wall, rss = run(cmd, directory / "log")
                    if dst.stat().st_size != values.nbytes:
                        raise ValueError(f"{backend} {case} {k} wrong output length")
                    actual = np.fromfile(dst, dtype="<f4").reshape(values.shape)
                    error = np.abs(actual - expected)
                    if not np.all(error <= 1e-6 + 1e-6 * np.abs(expected)):
                        raise ValueError(f"{backend} {case} {k} failed validation, max error {error.max()}")
                    dst.unlink()
                    csvout.writerow([backend, case, d, h, w, k, digest(values), digest(weights),
                                     digest(actual), error.max(), round(wall, 3),
                                     round(rss, 2) if rss else "", *samples])
                    sys.stdout.flush()


if __name__ == "__main__":
    main()
