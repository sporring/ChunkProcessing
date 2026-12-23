"""Show both campaigns at identical scales. The time statistic uses whole sweeps."""

import csv
import math
from pathlib import Path

COLORS = {
    "borrowed": "#007a75",
    "packed": "#b64910",
    "volume": "#1d355a",
    "list": "#7750a6",
}


def draw(first, second):
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="542" viewBox="0 0 1160 542">',
        "<title>Float32 box convolution on Apple M1, matched trials before and after connecting power</title>",
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="Helvetica,Arial,sans-serif" fill="#162e44" font-size="16">',
    ]
    emit = out.append

    def label(x, y, name, align="middle", weight=400):
        emit(
            f'<text x="{x}" y="{y}" text-anchor="{align}" font-weight="{weight}">{name}</text>'
        )

    def mark(x, y, route):
        fill = COLORS[route]
        if route in ("list", "volume"):
            h = 10 if route == "list" else -10
            emit(f'<path fill="{fill}" d="M{x},{y}l-6,{h}h12Z"/>')
        elif route == "borrowed":
            emit(f'<circle cx="{x}" cy="{y}" r="4" fill="{fill}"/>')
        else:
            emit(f'<rect x="{x - 4}" y="{y - 4}" width="8" height="8" fill="{fill}"/>')

    def ypos(v):
        return round(441 - (float(v) - 200) * 0.9, 3)

    for i, (route, text) in enumerate(
        zip(
            COLORS,
            ("Borrowed window", "Packed window", "Resident volume", "Resident list"),
        )
    ):
        x = 175 + i * 228
        mark(x, 25 if route == "volume" else 15 if route == "list" else 20, route)
        label(x + 16, 26, text, "start")
    emit('<g transform="translate(22 261)rotate(-90)">')
    label(0, 0, "Sweep throughput (Mvox/s)")
    emit("</g>")
    for i, d in enumerate(("512", "1024")):
        start = 80 + 549 * i

        def xpos(v, start=start):
            return round(start + 52 * math.log2(float(v) / 4), 3)

        label(start + 235, 60, d + " × 512 × 512", "middle", 600)
        for t in (200, 300, 400, 500, 600):
            emit(f'<path d="M{start},{ypos(t)}h482" stroke="#d7dee5"/>')
            label(start - 8, ypos(t) + 5, t, "end")
        for t in (4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048):
            label(xpos(t), 463, t)
        for title, table, anchor in [
            ("AC power", second, 529),
            ("Earlier", first, 328),
        ]:
            label(start + 351, ypos(anchor), title, "middle", 600)
            with table.open() as f:
                rows = [r for r in csv.DictReader(f) if r["z"] == d]
            if len(rows) != 14:
                raise ValueError(f"{table} incomplete")
            for r in rows:
                x = xpos(r["rss_mib"])
                lo, hi = ypos(r["mvox_s_lo"]), ypos(r["mvox_s_hi"])
                if not 81 <= hi <= lo <= 441:
                    raise ValueError(r)
                emit(
                    f'<path stroke="{COLORS[r["route"]]}" d="M{x},{lo}V{hi}M{x - 3},{lo}h6M{x - 3},{hi}h6"/>'
                )
            for r in rows:
                mark(xpos(r["rss_mib"]), ypos(r["mvox_s"]), r["route"])
    label(592, 494, "Peak process RSS (MiB, logarithmic scale)")
    label(
        592,
        525,
        "Medians and ranges across five launches. Window groups increase from 1 to 32 output planes in powers of two.",
    )
    return "\n".join(out + ["</g></svg>", ""])


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    target = here / "summary"
    (target / "throughput-rss.svg").write_text(
        draw(
            here.parent / "release/summary/throughput-rss.csv",
            target / "throughput-rss.csv",
        )
    )
