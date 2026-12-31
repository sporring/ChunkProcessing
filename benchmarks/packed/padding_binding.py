"""Time the same packed chain through two matching Python backends."""

import csv
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "bindings/python"))
import chunkprocessing as cp


def measure(width, builds, launch, writer):
    shape = (32, 257, width)
    src, opened, result, work = (cp.PackedMask.empty(shape) for _ in range(4))
    i = np.arange(257 * width).reshape(257, width)
    mask = np.empty(shape, bool)
    for z in range(32):
        v = (i % width + z) // 31 + (i // width + z) // 27 + z // 13
        mask[z] = ((v % 2) != 0) | ((i + z) % 257 == 0)
    builds[0].pack_mask_into(mask, src)
    src.words.flags.writeable = False

    def chain(lib):
        lib.packed_zonohedral_into(src, "open", 3, opened, scratch=work)
        lib.packed_zonohedral_into(opened, "close", 5, result, scratch=work)

    chain(builds[0])
    middle, expected = opened.words.copy(), result.words.copy()
    # Foreground counts from the byte-verified Rust benchmark.
    counts = {1023: 2767477, 1024: 2770608, 1025: 2773823}
    assert builds[0].packed_count(result) == counts[width]
    for visit in range(9):
        for pos in range(2):
            index = (launch + visit + pos) % 2
            for image in (opened, result, work):
                image.words.fill(np.iinfo(np.uint64).max)
            start = perf_counter_ns()
            chain(builds[index])
            ns = perf_counter_ns() - start
            np.testing.assert_array_equal(opened.words, middle)
            np.testing.assert_array_equal(result.words, expected)
            writer.writerow([launch, width, visit, pos, ("old", "new")[index], ns])


if __name__ == "__main__":
    old, new, n = sys.argv[1:]
    if Path(old).samefile(new):
        raise ValueError("Expected distinct builds")
    libs = [cp.open_backend(Path(p).resolve()) for p in (old, new)]
    writer = csv.writer(sys.stdout, lineterminator="\n")
    if n == "1":
        writer.writerow(["launch", "width", "visit", "position", "build", "ns"])
    for w in (1023, 1024, 1025):
        measure(w, libs, int(n), writer)
