"""Paired release builds on the same buffers. See WIDE_MORPHOLOGY.md at 2bb1331."""

import argparse
import csv
import random
import sys
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bindings/python"))
import chunkprocessing as cp


def cases():
    gap = np.array([1, 0, 3]).reshape(1, 3, 1)
    adjacent = np.array([1, 3, 0]).reshape(1, 3, 1)
    for w in (64, 65, 257, 1024, 4096):
        yield "gap", (2, 7, w), gap, "nearest", "opening", "u1", "wide"
    volume = (8, 64, 1024)
    for dtype, arithmetic in (("u2", "wide"), ("f4", "typed")):
        for name, h in (("gap", gap), ("adjacent", adjacent)):
            yield name, volume, h, "nearest", "opening", dtype, arithmetic
    cross = np.zeros((3, 3, 3), dtype=int)
    cross[1, 1, :], cross[1, :, 1], cross[:, 1, 1] = [1, 2, 3], [4, 2, -3], [-2, 2, 4]
    yield "cross", (16, 64, 257), cross, "reflect", "closing", "u2", "wide"
    rng = np.random.default_rng(42)
    for shape, support in (((64, 96, 128), (3, 3, 3)), ((512, 512), (5, 5))):
        h = rng.integers(-9, 10, support)
        for dtype, arithmetic in (("u1", "typed"), ("u2", "wide"), ("f4", "typed")):
            yield "dense", shape, h, "wrap", "opening", dtype, arithmetic
    for length in (3, 31):
        h = rng.integers(-9, 10, (3, length))
        yield "full", (2, 1024), h, "wrap", "opening", "u2", "wide"
    yield "full", (2, 1025), h, "wrap", "opening", "u2", "wide"
    yield "one-pass", volume, gap, "nearest", "erosion", "u2", "wide"


def volumes():
    gap = np.array([1, 0, 3]).reshape(1, 3, 1)
    adjacent = np.array([1, 3, 0]).reshape(1, 3, 1)
    dense = np.random.default_rng(42).integers(-9, 10, (3, 3, 3))
    # Radially decreasing heights with an active ball of radius two.
    coordinates = np.indices((5, 5, 5)) - 2
    ball = np.maximum(5 - (coordinates**2).sum(axis=0), 0)
    for dtype, arithmetic in (("u2", "wide"), ("f4", "typed")):
        for name, h in (("gap", gap), ("adjacent", adjacent), ("dense", dense)):
            yield name, (2, 512, 512), h, "reflect", "opening", dtype, arithmetic
        yield "ball", (16, 96, 257), ball, "reflect", "opening", dtype, arithmetic


def reference(src, h, mask, mode, op):
    # The input range keeps every pass exact without wrapping or clipping.
    def transform(a, sign):
        border = {"nearest": "edge", "wrap": "wrap", "reflect": "symmetric"}[mode]
        pad = np.pad(a, [(n // 2, n // 2) for n in h.shape], mode=border)
        out = None
        for p in zip(*np.nonzero(mask)):
            start = [n // 2 - sign * (i - n // 2) for n, i in zip(h.shape, p)]
            vote = (
                pad[tuple(slice(i, i + n) for i, n in zip(start, src.shape))]
                + sign * h[p]
            )
            if out is None:
                out = vote
            else:
                (np.maximum if sign > 0 else np.minimum)(out, vote, out=out)
        return out

    first = 1 if op == "closing" else -1
    v = transform(src.astype(np.int64), first)
    return (v if op == "erosion" else transform(v, -first)).astype(src.dtype)


def measure(case, libraries, launch, writer):
    name, shape, h, mode, op, dtype, arithmetic = case
    mask = np.ones_like(h, bool) if name in ("dense", "full") else h != 0
    src = np.random.default_rng(42).integers(40, 210, shape, dtype="u1").astype(dtype)
    src.flags.writeable = False
    expected = reference(src, h, mask, mode, op)
    plans = [
        lib.grey_plan(
            op, dtype, structure=h, footprint=mask, boundary="periodic" if mode == "wrap" else mode, arithmetic=arithmetic
        )
        for lib in libraries
    ]
    assert plans[0].workspace_bytes(shape) == plans[1].workspace_bytes(shape)
    work = np.empty(plans[0].workspace(shape), plans[0].workspace_dtype)
    dst = np.empty_like(src)
    samples = [[], []]
    for visit in range(7):
        first = (launch + visit) % 2
        for j in (first, 1 - first):
            dst.fill(0)
            start = perf_counter_ns()
            result = plans[j].apply_into(src, dst, work)
            elapsed = perf_counter_ns() - start
            assert result is dst
            np.testing.assert_array_equal(dst, expected)
            samples[j].append(elapsed)
    old, new = (median(t[1:]) for t in samples)

    def dims(x):
        return "x".join(map(str, x))

    writer.writerow(
        [
            launch,
            name,
            dims(shape),
            dims(h.shape),
            int(mask.sum()),
            mode,
            op,
            dtype,
            arithmetic,
            work.nbytes,
            old,
            new,
            old / new,
            *samples[0],
            *samples[1],
        ]
    )
    sys.stdout.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("launch", type=int)
    parser.add_argument("--volumes", action="store_true")
    args = parser.parse_args()
    if args.baseline.samefile(args.candidate):
        parser.error("Use two distinct libraries")
    libs = [cp.open_backend(p.resolve()) for p in (args.baseline, args.candidate)]
    writer = csv.writer(sys.stdout, lineterminator="\n")
    if args.launch == 1:
        writer.writerow(
            [
                "launch",
                "case",
                "shape",
                "support",
                "votes",
                "mode",
                "op",
                "dtype",
                "arithmetic",
                "scratch_bytes",
                "old_ns",
                "new_ns",
                "speedup",
                *(
                    f"{v}_{i}_ns"
                    for v in ("old", "new")
                    for i in ("warm", 1, 2, 3, 4, 5, 6)
                ),
            ]
        )
    order = list(volumes() if args.volumes else cases())
    random.Random(args.launch).shuffle(order)
    for case in order:
        measure(case, libs, args.launch, writer)


if __name__ == "__main__":
    main()
