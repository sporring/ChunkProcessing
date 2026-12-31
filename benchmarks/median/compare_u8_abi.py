"""Compare two native UInt8 radius-three plane kernels using identical inputs."""

import ctypes as c
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np


class Plane(c.Structure):
    _fields_ = [("data", c.c_void_p), ("length", c.c_uint64), ("z", c.c_uint64)]


paths = [Path(p).resolve() for p in sys.argv[1:3]]
side = int(sys.argv[3]) if len(sys.argv) > 3 else 1024
functions = []
for path in paths:
    lib = c.CDLL(str(path))
    fn = lib.cp_v1_median_u8
    fn.argtypes = [c.c_uint64] * 4 + [
        c.POINTER(Plane),
        c.c_uint64,
        c.c_uint32,
        c.c_void_p,
        c.c_uint64,
        c.c_void_p,
        c.c_uint64,
    ]
    fn.restype = c.c_int
    functions.append((lib, fn))

z, y, x = np.indices((7, side, side), dtype=np.uint32)
inputs = [
    (3 * x + 5 * y + 11 * z).astype(np.uint8),
    np.random.default_rng(42).integers(0, 256, (7, side, side), dtype=np.uint8),
]
rows = []
for name, image in zip(("ramp", "random"), inputs):
    planes = [np.ascontiguousarray(image[i]).copy() for i in range(7)]
    table = (Plane * 7)(
        *(Plane(p.ctypes.data, p.size, i) for i, p in enumerate(planes))
    )
    input_hashes = [hashlib.sha256(p).digest() for p in planes]
    dst = [np.empty((side, side), dtype=np.uint8) for _ in paths]
    work = [np.zeros(16384, dtype=np.uint8) for _ in paths]
    reference = None
    for pair in range(5):
        for i in [0, 1] if pair % 2 == 0 else [1, 0]:
            for visit in range(6):
                t = time.perf_counter_ns()
                rc = functions[i][1](
                    7,
                    side,
                    side,
                    3,
                    table,
                    7,
                    3,
                    dst[i].ctypes.data,
                    side * side,
                    work[i].ctypes.data,
                    work[i].size,
                )
                elapsed = time.perf_counter_ns() - t
                if rc:
                    raise RuntimeError(rc)
                digest = hashlib.sha256(dst[i]).hexdigest()
                if reference is None:
                    reference = digest
                if digest != reference:
                    raise ValueError("different output")
                rows.append(
                    {
                        "input": name,
                        "pair": pair,
                        "library": i,
                        "visit": visit,
                        "ns": elapsed,
                        "sha256": digest,
                    }
                )
    for yy, xx in (
        (0, 0),
        (0, side // 2),
        (side // 2, side // 2),
        (side - 1, side - 1),
    ):
        votes = sorted(
            int(p[yy + dy, xx + dx])
            if 0 <= yy + dy < side and 0 <= xx + dx < side
            else 0
            for p in planes
            for dy in range(-3, 4)
            for dx in range(-3, 4)
        )
        if int(dst[0][yy, xx]) != votes[len(votes) // 2]:
            raise ValueError("independent sort disagrees")
    if input_hashes != [hashlib.sha256(p).digest() for p in planes]:
        raise ValueError("input modified")
    times = [
        [
            statistics.median(
                r["ns"]
                for r in rows
                if r["input"] == name
                and r["library"] == i
                and r["pair"] == p
                and r["visit"]
            )
            for p in range(5)
        ]
        for i in range(2)
    ]
    print(
        name,
        "old/new ms",
        *(round(statistics.median(t) / 1e6, 3) for t in times),
        "paired ratio",
        round(statistics.median(b / a for a, b in zip(*times)), 4),
        flush=True,
    )
Path(sys.argv[4]).write_text(
    json.dumps(
        {
            "libraries": [
                {"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                for p in paths
            ],
            "side": side,
            "rows": rows,
        },
        indent=2,
    )
)
