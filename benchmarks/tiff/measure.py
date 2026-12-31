"""Run in separate processes with matched release libraries. See TIFF.md at 2bb1331."""

import argparse
import json
import statistics
import subprocess
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path

import chunkprocessing as kernels
import chunkprocessing_tiff as cp
import numpy as np
import tifffile as tf

clock = time.perf_counter_ns


def rss():
    import resource

    return round(
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        / (1024**2 if sys.platform == "darwin" else 1024),
        2,
    )


def run(folder, backend, depth, group, codec):
    raw = folder / "input.tif"
    target = folder / "output.tif"
    native = backend == "cp"
    buf = np.empty((group, 512, 512), "u2")
    mask = np.empty(buf.shape, bool)
    opts = {"compression": codec, "rows_per_strip": 64, "variant": "big"}

    def reader():
        return cp.TiffReader(raw) if native else tf.TiffFile(raw)

    def read(r, i, dst):
        if native:
            r.read_page_into(i, dst)
        else:
            r.pages[i].asarray(out=dst, maxworkers=1)

    def writer():
        return cp.TiffWriter(target, **opts) if native else tf.TiffWriter(target, bigtiff=True)

    def write(w, page):
        if native:
            w.write_page(page)
        else:
            w.write(
                page,
                compression=codec,
                rowsperstrip=64,
                photometric="minisblack",
                maxworkers=1,
                metadata=None,
            )

    def trial(mode):
        do_read = mode != "write"
        do_write = mode != "read"
        start = clock()
        if do_read:
            r = reader()
            if native:
                r.page_info(0)
            else:
                len(r.pages)
        if do_write:
            w = writer()
        active = clock()
        for first in range(0, depth, group):
            count = min(group, depth - first)
            pages = buf[:count]
            if do_read:
                for j in range(count):
                    read(r, first + j, pages[j])
            if mode == "threshold":
                kernels.threshold_into(pages, 32767, mask[:count])
                pages = mask[:count].view("u1")
            if do_write:
                for page in pages:
                    write(w, page)
        end = clock()
        if do_read:
            r.close()
        if do_write:
            if native:
                w.finish()
            else:
                w.close()
        done = clock()
        return np.array([active - start, end - active, done - end, done - start]) / 1e6

    def fill():
        for j in range(group):
            buf[j] = plane(j)

    def plane(i):
        return np.arange(512**2, dtype="u2").reshape(512, 512) + np.uint16(i * 17)

    def verify(mode):
        if mode == "read":
            with reader() as r:
                for i in range(depth):
                    read(r, i, buf[0])
                    assert np.array_equal(buf[0], plane(i))
        else:
            with tf.TiffFile(target) as f:
                assert len(f.pages) == depth
                for i, p in enumerate(f.pages):
                    expected = plane(i % group if mode == "write" else i)
                    if mode == "threshold":
                        expected = (expected > 32767).astype("u1")
                    assert p.dtype == expected.dtype and np.array_equal(
                        p.asarray(maxworkers=1), expected
                    )

    results = []
    for mode in ("read", "write", "copy", "threshold"):
        if mode == "write":
            fill()
        samples = []
        for i in range(5):
            samples.append(trial(mode))
            if i == 0:
                verify(mode)
            if i < 4 and mode != "read":
                target.unlink()
        verify(mode)
        if mode != "read":
            target.unlink()
        op, body, close, total = np.median(samples[2:], axis=0)
        results.append(
            {
                "backend": backend,
                "codec": codec,
                "depth": depth,
                "group": group,
                "mode": mode,
                "first_ms": samples[0][-1],
                "warm_ms": samples[1][-1],
                "open_ms": op,
                "body_ms": body,
                "close_ms": close,
                "total_ms": total,
                "MiB_s": depth * 500 / total,
                "rss_MiB": rss(),
            }
        )
    with reader() as r:
        read(r, 0, buf[0])
        tracemalloc.start()
        read(r, 1, buf[0])
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    for row in results:
        row["python_read_peak"] = peak
        print(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}))


def stack(directory):
    paths = sorted(directory.glob("*.tiff"))
    assert len(paths) == 1024
    buf = np.empty((7, 1024, 1024), "f4")
    for route in ("cp", "tifffile"):
        samples = []
        for _ in range(5):
            start = clock()
            for i, path in enumerate(paths):
                if route == "cp":
                    with cp.TiffReader(path) as r:
                        r.read_page_into(0, buf[i % 7])
                else:
                    tf.imread(path, out=buf[i % 7], maxworkers=1)
            samples.append((clock() - start) / 1e6)
        for path in paths:
            with cp.TiffReader(path) as r:
                r.read_page_into(0, buf[0])
            tf.imread(path, out=buf[1], maxworkers=1)
            assert np.array_equal(buf[0].view("u4"), buf[1].view("u4"))
        print(
            json.dumps(
                {
                    "backend": route,
                    "mode": "1024cube",
                    "ms": samples,
                    "median": statistics.median(samples[2:]),
                    "rss_MiB": rss(),
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", nargs=5)
    parser.add_argument("--stack", type=Path)
    args = parser.parse_args()
    if args.stack:
        stack(args.stack)
    elif args.case:
        folder, backend, d, g, codec = args.case
        run(Path(folder), backend, int(d), int(g), codec)
    else:
        for depth, codec in ((64, "none"), (256, "none"), (64, "deflate")):
            with tempfile.TemporaryDirectory() as tmp:
                with tf.TiffWriter(Path(tmp) / "input.tif", bigtiff=True) as f:
                    for i in range(depth):
                        page = np.arange(512**2, dtype="u2").reshape(512, 512) + np.uint16(i * 17)
                        f.write(
                            page,
                            compression=codec,
                            rowsperstrip=64,
                            photometric="minisblack",
                            maxworkers=1,
                            metadata=None,
                        )
                for g in (7, depth):
                    for backend in ("cp", "tifffile"):
                        subprocess.run(
                            [
                                sys.executable,
                                "-B",
                                __file__,
                                "--case",
                                tmp,
                                backend,
                                str(depth),
                                str(g),
                                codec,
                            ],
                            check=True,
                        )
