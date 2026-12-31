"""One resident FFT per backend process. See external.md for timed regions."""

import math
import os
import sys
from pathlib import Path
from time import perf_counter_ns

HERE = Path(__file__).resolve().parent
LIMIT = 2e-5


def schedule(tools, smoke=False):
    names = sorted(tools & {"scipy", "matlab", "itk"})
    if tools & {"rust", "direct", "fft"}:
        names = ["rust", "prepared"] + names
    if not names:
        return
    if "scipy" in tools or "python" in tools:
        names.insert(0, "python")
    for n in [16] if smoke else [256, 512]:
        for rep in range(1 if smoke else 3):
            start = rep % len(names)
            for order, backend in enumerate(names[start:] + names[:start]):
                yield n, backend, rep, order


def fixture(path, n):
    import numpy as np

    # Match the C# plane index and within-plane index. No integer overflow.
    xy = np.arange(n * n, dtype=np.int32).reshape(n, n) * 137
    a = np.empty((n, n, n), dtype="<f4")
    for z in range(n):
        a[z] = ((71 * z + xy) % 503).astype("f4") / 503 - 0.5
    a.tofile(path / "input")
    np.fft.rfftn(a.astype(np.float64)).astype("<c16", copy=False).tofile(
        path / "reference"
    )


def verify_spectrum(path, n, backend):
    import numpy as np

    k = n // 2 + 1
    w = n if backend == "matlab" else k
    if (path / "output").stat().st_size != n * n * w * 8:
        raise ValueError(f"{backend} spectrum shape or type")
    ref = np.memmap(path / "reference", dtype="<c16", mode="r", shape=(n, n, k))
    neg_y = (-np.arange(n)) % n
    diff = norm = 0.0
    with (path / "output").open("rb") as f:
        for z in range(n):
            plane = np.fromfile(f, "<c8", n * w).reshape(n, w)
            target = ref[z]
            if w == n:
                # F(z,y,-x) = conj(F(-z,-y,x)). Do not repeat DC or Nyquist.
                negative = ref[-z, neg_y, n - k : 0 : -1].conj()
                target = np.concatenate((target, negative), axis=1)
            diff += np.sum(np.abs(plane - target) ** 2)
            norm += np.sum(np.abs(target) ** 2)
    error = math.sqrt(diff / norm)
    if not error < LIMIT:
        raise ValueError(f"{backend} forward relative L2 {error}")
    return error


def parse(text):
    pairs = []
    for line in text.splitlines():
        if line.startswith("pair "):
            _, i, forward, inverse, error = line.split()
            f, b, e = map(float, (forward, inverse, error))
            if int(i) != len(pairs) or not (
                0 < f < 1e6 and 0 < b < 1e6 and 0 <= e < LIMIT
            ):
                raise ValueError(f"Bad FFT measurement: {line}")
            pairs.append((f, b, e))
    if len(pairs) != 4:
        raise ValueError(f"Expected four FFT pairs, got {len(pairs)}")
    return pairs


def child(backend, n, path):
    import numpy as np

    a = np.fromfile(path / "input", "<f4").reshape((n,) * 3)
    a.flags.writeable = False
    shape = n, n, n // 2 + 1
    if backend == "python":
        import ctypes

        import chunkprocessing as cp

        plan = cp.fft_plan(a.shape, real=True)
        work = np.empty(
            max(plan.workspace_len(), plan.workspace_len(inverse=True)), np.float32
        )
        f = np.empty(shape, np.complex64)
        b = np.empty_like(a)
        print("binding", cp.__version__, "scratch_bytes", work.nbytes)
    else:
        from scipy import fft
    for i in range(4):
        t = perf_counter_ns()
        if backend == "python":
            plan.forward_into(a, f, work)
        else:
            f = fft.rfftn(a, workers=1)
        mid = perf_counter_ns()
        if backend == "python":
            plan.inverse_into(f, b, work)
        else:
            b = fft.irfftn(f, s=a.shape, workers=1)
        end = perf_counter_ns()
        if (
            f.dtype != np.complex64
            or f.shape != shape
            or b.dtype != np.float32
            or b.shape != a.shape
        ):
            raise ValueError("FFT representation")
        diff = norm = 0.0
        for x, y in zip(a, b):
            x = x.astype(np.float64)
            diff += np.sum((x - y) ** 2)
            norm += np.sum(x * x)
        print(
            "pair",
            i,
            (mid - t) / 1e6,
            (end - mid) / 1e6,
            math.sqrt(diff / norm),
            flush=True,
        )
        if i == 3:
            f.tofile(path / "output")
        if backend == "scipy":
            del f, b
    if backend == "python":
        plan.close()
        lib = ctypes.CDLL(None)
        lib._dyld_get_image_name.restype = ctypes.c_char_p
        loaded = [
            Path(lib._dyld_get_image_name(i).decode()).resolve()
            for i in range(lib._dyld_image_count())
            if b"libchunkprocessing_ffi" in lib._dyld_get_image_name(i)
        ]
        package = Path(os.environ["PYTHONPATH"]) / "chunkprocessing"
        if (
            loaded != [package / "libchunkprocessing_ffi.dylib"]
            or Path(cp.__file__) != package / "__init__.py"
        ):
            raise ValueError(f"Unmatched Python binding {cp.__file__} {loaded}")
        print("native", loaded[0])


def collect():
    import json
    from tempfile import TemporaryDirectory

    sys.path.insert(0, str(HERE.parent / "release"))
    import record

    tools = set(os.environ["CP_SELECTED"].split())
    record.RAW = record.RAW.parent / "fft"
    record.verify_source()
    record.ENV["PYTHONPATH"] = str(HERE.parent / "build/ac-repeat/bindings/python")
    os.environ["CP_SELECTED"] = "rust prepared python scipy matlab itk"
    record.ENV.update(ITK_FFTW_READ_WISDOM_CACHE="0", ITK_FFTW_WRITE_WISDOM_CACHE="0")

    # Use the same wait4 ledger as the primary study, in a distinct directory.
    def verify(text, side, tool, folder, digest):
        pairs = parse(text)
        if record.sha(folder / "input") != digest:
            raise ValueError("FFT input changed")
        err = verify_spectrum(folder, side, tool)
        checks = {
            "forward_l2": err,
            "inverse_l2": [x[2] for x in pairs],
            "input_sha256": digest,
        }
        samples = [
            {"warmup": int(i == 0), "call_ms": f, "inverse_ms": b, "calls": 1}
            for i, (f, b, _) in enumerate(pairs)
        ]
        return samples, (
            "Float64 DFT and original input",
            "relative L2 < 2e-5",
            side**3,
            record.sha(folder / "output"),
            json.dumps(checks),
        )

    with TemporaryDirectory(dir=record.OUT) as tmp:
        folder = Path(tmp)
        last = None
        for n, backend, rep, order in schedule(tools, bool(os.getenv("CP_SMOKE"))):
            if last != n:
                fixture(folder, n)
                digest = record.sha(folder / "input")
                last = n
            (folder / "output").unlink(missing_ok=True)
            if backend in ("rust", "prepared"):
                cmd = [record.OUT / "cp-direct", backend, str(n), folder]
            elif backend == "itk":
                cmd = [record.OUT / "itk-fft/resident-itk", str(n), folder]
            elif backend == "matlab":
                expr = f"addpath('{HERE}');resident_fft({n},'{folder}')"
                cmd = [os.environ["MATLAB"], "-singleCompThread", "-batch", expr]
            else:
                cmd = [sys.executable, "-B", __file__, backend, str(n), folder]
            record.launch(
                "XYZ",
                "real",
                backend,
                "resident",
                n,
                n,
                "",
                rep,
                order,
                cmd,
                verify,
                side=n,
                tool=backend,
                folder=folder,
                digest=digest,
            )
            if (record.RAW / "failures.csv").exists():
                raise RuntimeError(f"FFT failed, see {record.RAW}/failures.csv")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        collect()
    else:
        child(sys.argv[1], int(sys.argv[2]), Path(sys.argv[3]))
