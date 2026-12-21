"""Compare two matching TIFF libraries against identical independent input."""

import csv
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import psutil
import tifffile as tf


def fixture(case):
    if case == "fly":
        return tf.imread("../qim3d/qim3d/examples/fly_150x256x256.tif", maxworkers=1)
    shape = (16, 512, 512)
    if case == "noise":
        return np.random.default_rng(42).integers(65536, size=shape, dtype="u2")
    z, y, x = np.ogrid[:16, :512, :512]
    return ((x * 3 + y * 5 + z * 11) % 509).astype("u2")


def work(label, case, kib, root):
    import chunkprocessing_tiff as cp

    a = fixture(case)
    out = np.empty_like(a)
    out.fill(0)
    rows = kib * 1024 // a[0, 0].nbytes
    report = csv.writer(sys.stdout, lineterminator="\n")
    process = psutil.Process()
    for level in (0, 1, 2, 3, 6):
        times = []
        for _ in range(5):
            out.fill(0)
            path = root / ("test.tif" if level else "reference.tif")
            t = time.perf_counter_ns()
            if level:
                cp.write_tiff(
                    path, a, compression=True, deflate_level=level, rows_per_strip=rows
                )
            else:
                with cp.TiffReader(path) as r:
                    for i, page in enumerate(out):
                        r.read_page_into(i, page)
            times.append((time.perf_counter_ns() - t) / 1e6)
            rss = process.memory_info().rss
            size = path.stat().st_size
            if level:
                with tf.TiffFile(path) as f:
                    assert len(f.pages) == len(out)
                    for i, page in enumerate(out):
                        f.pages[i].asarray(out=page, maxworkers=1)
                path.unlink()
            if not np.array_equal(out, a):
                raise AssertionError("incorrect pixels")
        report.writerow(
            [
                label,
                case,
                kib,
                "write" if level else "read",
                level or 6,
                a.nbytes,
                size,
                round(a.nbytes / size, 3),
                round(times[0], 3),
                round(times[1], 3),
                round(statistics.median(times[2:]), 3),
                round(rss / 2**20, 2),
            ]
        )


def compare(portable, native):
    print(
        "backend,case,strip_KiB,op,level,raw_bytes,file_bytes,ratio,first_ms,warmup_ms,median_ms,last_rss_MiB",
        flush=True,
    )
    with tempfile.TemporaryDirectory() as tmp:
        for i, (case, kib) in enumerate(
            [("fly", 64), ("ramp", 64), ("ramp", 256), ("noise", 256)]
        ):
            a = fixture(case)
            with tf.TiffWriter(Path(tmp) / "reference.tif") as f:
                for page in a:
                    f.write(
                        page,
                        photometric="minisblack",
                        compression="deflate",
                        compressionargs={"level": 6},
                        rowsperstrip=kib * 1024 // page[0].nbytes,
                        metadata=None,
                        maxworkers=1,
                    )
            libs = [("portable", portable), ("native", native)]
            for label, path in libs[::-1] if i % 2 else libs:
                subprocess.run(
                    [sys.executable, "-B", __file__, label, case, str(kib), tmp],
                    env=dict(
                        os.environ, CHUNKPROCESSING_TIFF_LIB=str(Path(path).resolve())
                    ),
                    check=True,
                )


if __name__ == "__main__":
    if len(sys.argv) == 3:
        compare(*sys.argv[1:])
    else:
        work(sys.argv[1], sys.argv[2], int(sys.argv[3]), Path(sys.argv[4]))
