"""Generate the matched-sweep preview using only the archived plot CSV."""

import math
import sys
from pathlib import Path

from analyze import read

INK = "#162e44"
COLORS = {"borrowed": "#007a75", "packed": "#bc4d12", "volume": INK, "list": "#7550a3"}


def draw(table):
    rows = read(table)
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="452" viewBox="0 0 1060 452">',
        "<title>Throughput and peak resident memory for a single-worker Float32 box convolution on Apple M1</title>",
        '<rect width="100%" height="100%" fill="white"/>',
        f'<g font-family="Helvetica,Arial,sans-serif" fill="{INK}" font-size="15">',
    ]
    emit = lines.append

    def label(x, y, name, align="middle", weight=400):
        emit(
            f'<text x="{x}" y="{y}" text-anchor="{align}" font-weight="{weight}">{name}</text>'
        )

    def mark(x, y, route):
        fill = COLORS[route]
        if route == "list" or route == "volume":
            # Tips at the true data points. Opposing directions keep the close pair visible.
            h = 10 if route == "list" else -10
            emit(f'<path fill="{fill}" d="M{x},{y}l-6,{h}h12Z"/>')
        elif route == "borrowed":
            emit(f'<circle cx="{x}" cy="{y}" r="4" fill="{fill}"/>')
        else:
            emit(f'<rect x="{x - 4}" y="{y - 4}" width="8" height="8" fill="{fill}"/>')

    for pos, (route, name) in enumerate(
        zip(
            COLORS,
            ("Borrowed window", "Packed window", "Resident volume", "Resident list"),
        )
    ):
        x = 160 + 206 * pos
        mark(x, 24 if route == "volume" else 15 if route == "list" else 20, route)
        label(x + 16, 25, name, "start")
    emit('<g transform="translate(22 215)rotate(-90)">')
    label(0, 0, "Sweep throughput (Mvox/s)")
    emit("</g>")

    def y(v):
        return 355 - (float(v) - 200) * 1.7

    for i, depth in enumerate(("512", "1024")):
        left = 80 + 496 * i

        def x(v, left=left):
            return round(left + 46 * math.log2(float(v) / 4), 4)

        label(left + 220, 61, depth + " × 512 × 512", "middle", 600)
        for t in (200, 240, 280, 320, 360):
            emit(f'<path d="M{left},{y(t)}h449" stroke="#d7dee5"/>')
            label(left - 9, y(t) + 5, t, "end")
        for t in (4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048):
            label(x(t), 377, t)
        for route, c in COLORS.items():
            group = sorted(
                (r for r in rows if r["z"] == depth and r["route"] == route),
                key=lambda r: float(r["rss_mib"]),
            )
            if len(group) != (6 if route in ("borrowed", "packed") else 1):
                raise ValueError((depth, route))
            for r in group:
                a = x(r["rss_mib"])
                lo, hi = y(r["mvox_s_lo"]), y(r["mvox_s_hi"])
                emit(
                    f'<path stroke="{c}" d="M{a},{lo}V{hi}M{a - 3},{lo}h6M{a - 3},{hi}h6"/>'
                )
            for r in group:
                mark(x(r["rss_mib"]), y(r["mvox_s"]), route)
    label(550, 408, "Peak process RSS (MiB, logarithmic scale)")
    label(
        550,
        437,
        "Medians and throughput ranges over five launches. Window groups from left to right contain 1, 2, 4, 8, 16 and 32 output planes.",
    )
    return "\n".join(lines + ["</g></svg>", ""])


if __name__ == "__main__":
    directory = (
        Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "summary"
    )
    (directory / "throughput-rss.svg").write_text(
        draw(directory / "throughput-rss.csv")
    )
