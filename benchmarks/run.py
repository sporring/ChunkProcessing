"""One process per case. Emit raw samples only after exact full-volume validation."""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np


ROOT = Path(__file__).resolve().parent
COMMON = ("threshold", "dilate", "erode")
CASES = {
    "rust": COMMON + ("threshold-planes", "dilate-full", "erode-full", "dilate3", "dilate3-full",
                      "dilate-staged", "erode-staged", "dilate3-staged"),
    "stack": COMMON + ("dilate3",),
    "qim3d": COMMON, "scipy": COMMON, "itk": COMMON, "matlab": COMMON,
    "numpy-bool": ("threshold",),
}
CONVOLUTION = ("convolve", "copy", "convolve-io")
VOLUME_CASES = {
    "rust": CONVOLUTION + ("convolve-staged", "convolve-io-staged", "zline", "zline-staged"),
    "stack": CONVOLUTION, "scipy": CONVOLUTION, "itk": CONVOLUTION, "matlab": CONVOLUTION,
}


def generate_convolution(n, directory):
    # Integer samples and dyadic weights give the same answer in f32 and f64.
    rng = np.random.default_rng(20261219)
    values = rng.integers(0, 256, (n,) * 3, dtype=np.uint16).astype("<f4")
    values.tofile(directory / "copy")
    padded = np.pad(values, 1)
    result = values * 5
    for z, y, x in np.ndindex(3, 3, 3):
        result += padded[z:z+n, y:y+n, x:x+n]
    result /= 32
    result.tofile(directory / "convolve")
    result = 2 * values
    result[1:] += values[:-1]
    result[:-1] += values[1:]
    result /= 4
    result.tofile(directory / "zline")


def generate(n, directory, ramp):
    rng = np.random.default_rng(20261219)
    shape = (n,) * 3
    if ramp:
        # StackProcessing benchmarks/tools/generate_tiff_stack.py, ramp pattern.
        z, y, x = np.ogrid[:n, :n, :n]
        values = ((3*x + 5*y + 11*z) % 256).astype("<u2")
        values.tofile(directory / "values")
        (values >= 128).tofile(directory / "threshold")
        return
    values = rng.integers(0, 256, shape, dtype="<u2")
    values.tofile(directory / "values")
    (values >= 128).tofile(directory / "threshold")
    # Keep both interiors and isolated features after seven passes.
    blocks = rng.integers(0, 2, (n // 8,) * 3, dtype=np.uint8)
    mask = blocks.repeat(8, 0).repeat(8, 1).repeat(8, 2) ^ (values < 2)
    mask.tofile(directory / "mask")
    # Independent shift oracle, with zero outside the domain after every line.
    axes = [(0, 0, 1), (0, -1, 0), (1, 0, 0)]
    diagonals = [(-1, -1, -1), (-1, 1, 1), (1, -1, 1), (1, 1, -1)]
    for op in ("dilate", "erode", "dilate3"):
        combine = np.minimum if op == "erode" else np.maximum
        result = mask
        directions = axes + (diagonals if op == "dilate3" else [])
        if op == "erode":
            directions = [tuple(-v for v in d) for d in reversed(directions)]
        for direction in directions:
            shifts = (-1, 1) if op == "dilate3" and direction in axes else (1,)
            padded = np.pad(result, 1)
            for shift in shifts:
                starts = [1 + shift * d for d in direction]
                view = padded[tuple(slice(i, i + n) for i in starts)]
                result = combine(result, view)
        result.tofile(directory / op)


def command(backend, args, build):
    if backend == "rust":
        return [build / "rust/release/cp-bench", *args]
    if backend == "stack":
        return ["dotnet", build / "stack/bin/StackBench/release/StackBench.dll", *args]
    if backend == "itk":
        return [build / "itk/cp-itk", *args]
    if backend == "matlab":
        op, n, src, dst, *extra = args
        def quote(value):
            return "'" + str(value).replace("'", "''") + "'"
        params = [quote(op), n, quote(src), quote(dst)]
        if extra:
            h, w, k, weights = extra
            params.extend([h, w, k, quote(weights)])
        expr = f"cp_matlab({','.join(params)})"
        return [os.environ.get("MATLAB", "matlab"), "-singleCompThread", "-batch", expr]
    return [sys.executable, "-B", "arrays.py", backend, *args]


def run(cmd, log):
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS="1")
    if cmd[0] == "dotnet":
        env.setdefault("DOTNET_TieredCompilation", "0")
    with log.open("w") as stream:
        start = time.perf_counter()
        with subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT) as proc:
            if hasattr(os, "wait4"):
                _, status, usage = os.wait4(proc.pid, 0)
                proc.returncode = os.waitstatus_to_exitcode(status)
                rss = usage.ru_maxrss / (1024**2 if sys.platform == "darwin" else 1024)
            else:
                proc.wait()
                rss = None
        wall = (time.perf_counter() - start) * 1000
    output = log.read_text()
    samples = [float(line.split()[1]) for line in output.splitlines() if line.startswith("ms ")]
    if proc.returncode or len(samples) != 10 or not all(0 < x < wall for x in samples):
        raise RuntimeError(output[-3000:])
    return samples, wall, rss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("build", type=Path)
    parser.add_argument("--size", type=int, default=256)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--ramp", action="store_true", help="Threshold only on the StackProcessing ramp")
    mode.add_argument("--convolution", action="store_true", help="Float32 convolution and raw I/O")
    parser.add_argument("--backends", nargs="+", choices=CASES)
    args = parser.parse_args()
    suite = VOLUME_CASES if args.convolution else CASES
    if args.backends and set(args.backends) - set(suite):
        parser.error("No corresponding convolution API for this backend")
    if sys.byteorder != "little":
        parser.error("These raw benchmark drivers require a little-endian host")
    if args.size < 8 or args.size % 8:
        parser.error("Use a positive multiple of eight")
    csvout = csv.writer(sys.stdout, lineterminator="\n")
    csvout.writerow(["backend", "case", "side", "output_sha256", "wall_ms", "peak_mib",
                     "first_ms", "warm1_ms", "warm2_ms", *[f"run{i}_ms" for i in range(1,8)]])
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        if args.convolution:
            generate_convolution(args.size, directory)
        else:
            generate(args.size, directory, args.ramp)
        for backend in args.backends or suite:
            for case in (("threshold",) if args.ramp else suite[backend]):
                op = case.split("-")[0]
                src = directory / ("copy" if args.convolution else
                                   "values" if op == "threshold" else "mask")
                dest = directory / f"{backend}-{case}.out"
                cmd = command(backend, [case, str(args.size), src, dest], args.build.resolve())
                samples, wall, rss = run(cmd, directory / "log")
                digest = hashlib.sha256()
                with dest.open("rb") as actual, (directory / op).open("rb") as expected:
                    while True:
                        chunk = actual.read(1024 * 1024)
                        if chunk != expected.read(1024 * 1024):
                            raise ValueError(f"{backend} {case} failed exact output comparison")
                        if not chunk:
                            break
                        digest.update(chunk)
                dest.unlink()
                label = "threshold-ramp" if args.ramp else case
                csvout.writerow([backend, label, args.size, digest.hexdigest(),
                                 round(wall, 3), round(rss, 2) if rss else "", *samples])
                sys.stdout.flush()


if __name__ == "__main__":
    main()
