"""One launch per route, independent allocation and checksum checks."""

import sys

from record import OUT, launch, rotated, verify_source


def verify(text, depth, width, group, kind):
    area_bytes = width**2 * 4
    calls = (depth + group - 1) // group
    pack = int(kind == "packed")
    capacity = (min(group, depth) + min(group + 2, depth) * (1 + pack)) * area_bytes
    peak = (
        max(
            (
                min(group, depth - i)
                + (min(depth, i + group + 1) - max(i - 1, 0)) * (1 + pack)
            )
            for i in range(0, depth, group)
        )
        * area_bytes
    )
    copies = (depth + 2 * (calls - 1)) * pack * area_bytes
    samples = []
    for i, line in enumerate(text.splitlines()):
        *fields, checksum = line.split(",")
        sweep, call, t, observed, live, cap, copy = map(int, fields)
        if (observed, live, cap, copy) != (
            calls,
            peak,
            capacity,
            copies,
        ) or not 0 < call <= call + t <= sweep:
            raise ValueError(f"accounting: {line}")
        samples.append(
            {
                "warmup": int(i == 0),
                "sweep_ms": sweep / 1e6,
                "call_ms": call / 1e6,
                "pack_ms": t / 1e6,
                "calls": calls,
                "live_pixel_bytes": live,
                "capacity_bytes": cap,
                "scratch_bytes": 0,
                "copied_bytes": copy,
                "checksum": checksum,
            }
        )
    if len(samples) != 4 or len({s["checksum"] for s in samples}) != 1:
        raise ValueError("sweep count or checksum")
    return samples, (
        "clipped first moments",
        "bitwise fifth sweep + ordered checksum",
        depth * width**2,
        checksum,
        "four timed sweeps, zero Rust heap requests",
    )


if __name__ == "__main__":
    verify_source()
    w = int(sys.argv[1])
    configs = [("volume", 0), ("list", 0)] + [
        (r, q) for q in (1, 2, 4, 8, 16, 32) for r in ("borrowed", "packed")
    ]
    for d in map(int, sys.argv[2:]):
        for rep in range(5):
            # Spread early and late positions by roughly a third of a round.
            start = (5 * rep) % len(configs)
            routes = configs[start:] + configs[:start]
            for order, (r, q) in enumerate(rotated(routes, rep)):
                launch(
                    "A",
                    "box",
                    "rust",
                    r,
                    w,
                    d,
                    q or "",
                    rep,
                    order,
                    [OUT / "sweep", r, str(d), str(q or d), str(w)],
                    verify,
                    depth=d,
                    width=w,
                    group=q or d,
                    kind=r,
                )
