"""Reproducible, isolated local I/O trials. Only requested workers run."""
import argparse
import csv
from math import prod
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from storage import Case, prepare, validate

HERE = Path(__file__).resolve().parent
BACKENDS = ("python", "zarrs", "rust", "buffered", "synced", "net", "net-small", "net-large", "libtiff")


def command(name):
    if name in ("rust", "buffered", "synced"):
        return [str(Path(os.environ["CP_RUST"]).resolve(strict=True))]
    if name in ("net", "net-small", "net-large"):
        return ["dotnet", str(Path(os.environ["CP_NET"]).resolve(strict=True))]
    return [sys.executable, "-B", str(HERE / "storage.py"), name]


def execute(root, case, count, backend):
    env = dict(os.environ, RAYON_NUM_THREADS="1", BLOSC_NTHREADS="1", OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", DOTNET_PROCESSOR_COUNT="1")
    env["CP_NET_BUFFER"] = {"net-small": "1", "net-large": "1048576"}.get(backend, "0")
    env.pop("CP_BUFFERED", None)
    if backend in ("buffered", "synced"):
        env["CP_BUFFERED"] = backend
    if backend == "libtiff":
        env["CP_LIBTIFF"] = str(Path(env["CP_LIBTIFF"]).resolve(strict=True))
    env.setdefault("DOTNET_TieredCompilation", "0")
    args = command(backend) + [str(root), case.fmt, case.codec,
                               *map(str, (*case.shape, *case.block, count))]
    with tempfile.TemporaryFile() as output:
        start = time.monotonic()
        with subprocess.Popen(args, cwd=root, env=env, stdout=output) as p:
            if hasattr(os, "wait4"):
                # Collect this child's high water mark even for sub-millisecond cases.
                while True:
                    pid, status, usage = os.wait4(p.pid, os.WNOHANG)
                    if pid:
                        p.returncode = os.waitstatus_to_exitcode(status)
                        peak = usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024)
                        break
                    if time.monotonic() - start > 300:
                        p.kill()
                        raise TimeoutError(backend)
                    time.sleep(.005)
            else:
                import psutil
                child = psutil.Process(p.pid)
                peak = 0
                while p.poll() is None:
                    try:
                        info = child.memory_info()
                        peak = max(peak, getattr(info, "peak_wset", info.rss))
                    except psutil.NoSuchProcess:
                        break
                    if time.monotonic() - start > 300:
                        p.kill()
                        raise TimeoutError(backend)
                    time.sleep(.002)
        output.seek(0)
        lines = output.read().decode().splitlines()
        if p.returncode:
            raise RuntimeError(f"{backend} exited {p.returncode}, stdout {lines[-3:]}")
    samples = {}
    for line in lines:
        op, trial, ns, allocated = line.split()
        key = (op, int(trial))
        if key in samples or int(ns) <= 0:
            raise ValueError(line)
        samples[key] = (int(ns), int(allocated))
    if set(samples) != {(op, i) for op in ("read", "write", "copy") for i in range(count)}:
        raise ValueError("Missing or unexpected measurements")
    return peak, samples


def cases(profile):
    layouts = {
        "smoke": [((4, 32, 48), (2, 16, 24))],
        "stream": [((64, 256, 256), b) for b in
                   [(4, 64, 64), (8, 128, 128), (8, 256, 256), (32, 256, 256)]],
        "main": [((16, 256, 256), (4, 64, 64)), ((64, 256, 256), (4, 64, 64)),
                 ((64, 256, 256), (8, 128, 128))],
    }
    seen = set()
    for shape, block in layouts[profile]:
        for codec in ("raw", "lz4", "zstd"):
            yield Case("zarr", codec, shape, block)
        if profile != "stream" and shape not in seen:
            for codec in ("raw", "deflate"):
                yield Case("tiff", codec, shape, (1, *shape[1:]))
            seen.add(shape)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="directory for scratch stores")
    parser.add_argument("--backends", nargs="+", choices=BACKENDS, default=["rust"])
    parser.add_argument("--profile", choices=["smoke", "main", "stream"], default="smoke")
    parser.add_argument("--trials", type=int, default=4)
    parser.add_argument("--format", choices=["zarr", "tiff"])
    parser.add_argument("--codecs", nargs="+", choices=["raw", "lz4", "zstd", "deflate"])
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    if args.trials < 1 or sys.byteorder != "little":
        parser.error("Use a little-endian host and at least one trial")
    args.out.mkdir(exist_ok=True, parents=True)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["format", "codec", "shape_zyx", "block_zyx", "backend", "operation",
                     "trial", "ns", "logical_bytes", "stored_bytes", "peak_rss_bytes",
                     "managed_allocated_bytes"])
    failed = 0
    requested = set(args.backends)
    for case in cases(args.profile):
        if args.codecs and case.codec not in args.codecs:
            continue
        if args.format and case.fmt != args.format:
            continue
        for backend in (reversed(args.backends) if args.reverse else args.backends):
            if backend == "libtiff" and case.fmt != "tiff":
                continue
            if backend in ("zarrs", "buffered", "synced", "net-small", "net-large") and case.fmt != "zarr":
                continue
            requested.discard(backend)
            print(case, backend, file=sys.stderr, flush=True)
            with tempfile.TemporaryDirectory(dir=args.out) as folder:
                root = Path(folder).resolve()
                prepare(root, case, args.trials)
                try:
                    rss, samples = execute(root, case, args.trials, backend)
                    sizes = validate(root, case, args.trials)
                except Exception as error:
                    print(f"REJECTED {case} {backend}: {error!r}", file=sys.stderr)
                    failed += 1
                    continue
                for (op, i), (ns, alloc) in samples.items():
                    size = sizes[0 if op == "read" else 1 + 2*i + int(op == "copy")]
                    writer.writerow([case.fmt, case.codec, "x".join(map(str, case.shape)),
                                     "x".join(map(str, case.block)), backend, op, i, ns,
                                     2*prod(case.shape), size, rss, alloc if alloc >= 0 else ""])
                sys.stdout.flush()
    if requested:
        parser.error(f"No compatible cases for {sorted(requested)}")
    if failed:
        raise SystemExit(f"{failed} rejected cases. See stderr.")


if __name__ == "__main__":
    main()
