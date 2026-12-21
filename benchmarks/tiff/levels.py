"""End-to-end Deflate level check with a real volume and independent decodes."""

import csv
import statistics
import sys
import tempfile
import time
from pathlib import Path

import chunkprocessing_tiff as cp
import numpy as np
import tifffile as tf


def main():
    report = csv.writer(sys.stdout, lineterminator="\n")
    report.writerow(
        [
            "fixture",
            "writer",
            "level",
            "bytes",
            "first_ms",
            "warm_ms",
            "median_ms",
            "read_cp_ms",
            "read_tf_ms",
        ]
    )
    fly = tf.imread("../qim3d/qim3d/examples/fly_150x256x256.tif", maxworkers=1)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "level.tif"
        dst = np.empty_like(fly)
        for level in (6, 2, 1, 3):
            for native in (True, False):
                times = []
                reads = [[], []]
                for _ in range(5):
                    t = time.perf_counter_ns()
                    if native:
                        cp.write_tiff(
                            path, fly, compression=True, deflate_level=level, rows_per_strip=256
                        )
                    else:
                        with tf.TiffWriter(path) as f:
                            for page in fly:
                                f.write(
                                    page,
                                    photometric="minisblack",
                                    compression="deflate",
                                    compressionargs={"level": level},
                                    metadata=None,
                                    rowsperstrip=256,
                                    maxworkers=1,
                                )
                    times.append((time.perf_counter_ns() - t) / 1e6)
                    size = path.stat().st_size
                    for i in range(2):
                        dst.fill(255)
                        t = time.perf_counter_ns()
                        if i == 0:
                            with cp.TiffReader(path) as r:
                                for j, out in enumerate(dst):
                                    r.read_page_into(j, out)
                        else:
                            with tf.TiffFile(path) as f:
                                for j, out in enumerate(dst):
                                    f.pages[j].asarray(out=out, maxworkers=1)
                        reads[i].append((time.perf_counter_ns() - t) / 1e6)
                        np.testing.assert_array_equal(dst, fly)
                    path.unlink()
                report.writerow(
                    [
                        "fly",
                        "cp" if native else "tifffile",
                        level,
                        size,
                        *(
                            round(t, 3)
                            for t in [
                                *times[:2],
                                statistics.median(times[2:]),
                                *(statistics.median(x[2:]) for x in reads),
                            ]
                        ),
                    ]
                )


if __name__ == "__main__":
    main()
