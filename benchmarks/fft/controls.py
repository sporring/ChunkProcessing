"""Opt-in M1 FFT controls. Private SciPy calls are diagnostic only."""

import csv
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter_ns

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "layout/study"))
from external_fft import fixture, verify_spectrum


def trial(name, n, path):
    x = np.fromfile(path / "input", "<f4").reshape((n,) * 3)
    x.flags.writeable = False
    shape = (n, n, n // 2 + 1)
    axes = (0, 1, 2)
    if name.startswith("cp"):
        import chunkprocessing as cp

        plan = cp.fft_plan(x.shape)
        consume = name == "cp-consume"
        work = np.empty(
            max(plan.workspace_len(), plan.workspace_len(True, consume=consume)), "f4"
        )
        inv = plan.inverse_consume if consume else plan.inverse_into
    else:
        from scipy import fft
        from scipy.fft._duccfft import pyduccfft as ducc
    if name != "scipy":
        f = np.empty(shape, "c8")
        b = np.empty_like(x)
    for i in range(5):
        xp = yp = zp = 0
        if name.startswith("cp"):
            start = perf_counter_ns()
            plan.forward_into(x, f, work)
            mid = perf_counter_ns()
            inv(f, b, work)
            end = perf_counter_ns()
        elif name == "scipy":
            start = perf_counter_ns()
            f = fft.rfftn(x, workers=1)
            mid = perf_counter_ns()
            b = fft.irfftn(f, s=x.shape, workers=1)
            end = perf_counter_ns()
        elif name == "ducc-out":
            start = perf_counter_ns()
            ducc.r2c(x, axes, True, 0, f, 1)
            mid = perf_counter_ns()
            ducc.c2r(f, axes, n, False, 2, b, 1)
            end = perf_counter_ns()
        else:
            start = perf_counter_ns()
            ducc.r2c(x, (2,), True, 0, f, 1)
            a = perf_counter_ns()
            ducc.c2c(f, (1,), True, 0, f, 1)
            c = perf_counter_ns()
            ducc.c2c(f, (0,), True, 0, f, 1)
            mid = perf_counter_ns()
            ducc.c2r(f, axes, n, False, 2, b, 1)
            end = perf_counter_ns()
            xp, yp, zp = a - start, c - a, mid - c
        assert f.dtype == np.complex64 and b.dtype == np.float32
        diff = norm = 0
        for line, actual in zip(x, b):
            expected = line.astype("f8")
            diff += np.sum((actual - expected) ** 2)
            norm += np.sum(expected**2)
        err = float(np.sqrt(diff / norm))
        assert err < 2e-5
        print(i, mid - start, end - mid, xp, yp, zp, err, sep=",")
        if i == 4:
            if name == "cp-consume":
                plan.forward_into(x, f, work)
            f.tofile(path / "output")
        if name == "scipy":
            del f, b


def power(out):
    source = subprocess.check_output(["pmset", "-g", "batt"], text=True)
    mode = subprocess.check_output(["pmset", "-g", "custom"], text=True)
    with (out / "power.jsonl").open("a") as log:
        print(json.dumps([source, mode]), file=log)
    assert "'AC Power'" in source and re.search(
        r"AC Power:[^:]*?lowpowermode\s+0", mode
    )


def main(out, native_only=False):
    if not native_only:
        import scipy

    out.mkdir()
    lib = Path(os.environ["CHUNKPROCESSING_LIB"])
    (out / "host.json").write_text(
        json.dumps(
            {
                "numpy": np.__version__,
                "scipy": None if native_only else scipy.__version__,
                "python": sys.version,
                "library": str(lib),
                "sha256": hashlib.sha256(lib.read_bytes()).hexdigest(),
                "dirty": bool(subprocess.check_output(["git", "status", "--short"])),
                "revision": subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], text=True
                ).strip(),
            }
        )
    )
    names = (
        ["cp", "cp-consume"]
        if native_only
        else ["cp", "scipy", "cp-consume", "ducc-out", "ducc-split"]
    )
    with (
        tempfile.TemporaryDirectory(dir=out) as tmp,
        (out / "calls.csv").open("x") as log,
    ):
        path = Path(tmp)
        rows = csv.writer(log)
        rows.writerow(
            [
                "side",
                "launch",
                "order",
                "method",
                "visit",
                "forward_ns",
                "inverse_ns",
                "x_ns",
                "y_ns",
                "z_ns",
                "inverse_l2",
                "forward_l2",
            ]
        )
        for n in (256, 512):
            power(out)
            fixture(path, n)
            for rep in range(3):
                order = (
                    names
                    if rep == 0
                    else names[::-1]
                    if rep == 1
                    else names[2:] + names[:2]
                )
                for j, name in enumerate(order):
                    power(out)
                    result = subprocess.check_output(
                        [sys.executable, "-B", __file__, name, str(n), path], text=True
                    )
                    err = verify_spectrum(path, n, "scipy")
                    (path / "output").unlink()
                    pairs = list(csv.reader(result.splitlines()))
                    assert len(pairs) == 5
                    for row in pairs:
                        rows.writerow([n, rep, j, name, *row, err])
                    log.flush()
                    power(out)
                    print(
                        n,
                        rep,
                        name,
                        *(
                            round(np.median([int(x[k]) for x in pairs[1:]]) / 1e6, 2)
                            for k in (1, 2)
                        ),
                        flush=True,
                    )


if __name__ == "__main__":
    if len(sys.argv) == 4:
        trial(sys.argv[1], int(sys.argv[2]), Path(sys.argv[3]))
    else:
        import argparse

        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--native-only", action="store_true")
        parser.add_argument("out", type=Path)
        args = parser.parse_args()
        main(args.out, args.native_only)
