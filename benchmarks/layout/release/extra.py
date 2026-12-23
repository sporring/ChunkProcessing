"""Extra cases. Oracle generation and verification take place outside measured children."""

import os
import subprocess
import sys

import numpy as np
from record import HERE, OUT, RAW, launch, rotated, sha, verify_source


def prepare(n, kind):
    folder = OUT / f"pilot-{n}-{kind}"
    folder.mkdir(exist_ok=True)
    shape = (n,) * 3
    if kind == "ramp":
        z, y, x = np.ogrid[:n, :n, :n]
        a = ((3 * x + 5 * y + 11 * z) % 256).astype("<f4")
    else:
        a = np.random.default_rng(42).uniform(-1, 1, shape).astype("<f4")
    a[[0, -1]] = 0
    a[:, [0, -1]] = 0
    a[:, :, [0, -1]] = 0
    a.tofile(folder / "values")
    (a > (127 if kind == "ramp" else 0.125)).tofile(folder / "mask")
    subprocess.run(
        [OUT / "extra", "flood", str(n), folder / "mask", folder / "labels", "0"],
        check=True,
    )
    if n <= 256:
        windows = np.lib.stride_tricks.sliding_window_view(np.pad(a, 2), (5, 5, 5))
        with (folder / "median").open("wb") as f:
            for plane in windows:
                np.sort(plane.reshape(n, n, 125), axis=-1)[..., 62].tofile(f)
    (RAW / (folder.name + ".sha256")).write_text(
        "".join(f"{sha(p)}  {p.name}\n" for p in sorted(folder.iterdir()))
    )


def verify(text, folder, op, tool, dest, side, rounds):
    times = [float(l.split()[1]) for l in text.splitlines() if l.startswith("ms ")]
    if len(times) != rounds or not all(0 < t < 1e6 for t in times):
        raise ValueError("timings")
    if tool == "itk" and "work_units 1" not in text:
        raise ValueError("work units")
    digest = sha(dest)
    count = side**3
    if op == "labels":
        dtype = {"matlab": "<f8", "rust": "<u4"}.get(tool, "<i4")
        labels = np.memmap(dest, dtype=dtype, mode="r")
        ref = np.memmap(folder / "labels", dtype="<u4", mode="r")
        if (
            len(labels) != count
            or not np.isfinite(labels).all()
            or labels.min() < 0
            or labels.max() > count
        ):
            raise ValueError("label size, range or class")
        # A two-way mapping must agree at every coordinate. Reject fractional labels.
        forward = np.zeros(int(ref.max()) + 1, np.uint32)
        reverse = np.zeros(int(labels.max()) + 1, np.uint32)
        for i in range(0, count, 2**20):
            a = ref[i : i + 2**20]
            b = labels[i : i + 2**20].astype(np.uint32)
            if not np.array_equal(b, labels[i : i + 2**20]) or not np.array_equal(
                a == 0, b == 0
            ):
                raise ValueError("background or label mismatch")
            forward[a] = b
            reverse[b] = a
        for i in range(0, count, 2**20):
            a = ref[i : i + 2**20]
            b = labels[i : i + 2**20].astype(np.uint32)
            if not np.array_equal(forward[a], b) or not np.array_equal(reverse[b], a):
                raise ValueError("partition mismatch")
        check = (
            "six-face flood fill",
            "zero background and bijection",
            count,
            digest,
            f"{dtype}, {len(forward) - 1} objects",
        )
        scratch = 4 * (count // 2 + 1) if tool == "rust" else ""
    else:
        if digest != sha(folder / "median"):
            raise ValueError("full sorting mismatch")
        check = (
            "full sorting, 125 votes",
            "exact Float32 SHA256",
            count,
            digest,
            "zero faces and zero exterior",
        )
        scratch = 500 if tool == "rust" else ""
    dest.unlink()
    return [
        {"warmup": int(i == 0), "call_ms": t, "calls": 1, "scratch_bytes": scratch}
        for i, t in enumerate(times)
    ], check


def run(n, op, kind, tools):
    folder = OUT / f"pilot-{n}-{kind}"
    for line in (RAW / (folder.name + ".sha256")).read_text().splitlines():
        digest, name = line.split("  ")
        if sha(folder / name) != digest:
            raise ValueError(name)
    src = folder / ("values" if op == "median" else "mask")
    dest = OUT / "pilot.raw"
    for rep in range(3):
        for j, tool in enumerate(rotated(tools, rep)):
            dest.unlink(missing_ok=True)
            rounds = 7
            args = [op, str(n), src, dest, str(rounds)]
            if tool == "matlab":
                expr = f"addpath('{HERE}');extra_matlab('{op}',{n},'{src}','{dest}',{rounds})"
                cmd = [
                    os.environ.get("MATLAB", "matlab"),
                    "-singleCompThread",
                    "-batch",
                    expr,
                ]
            elif tool == "scipy":
                cmd = [sys.executable, "-B", HERE / "extra_arrays.py", *args]
            else:
                cmd = [
                    OUT / ("extra" if tool == "rust" else "extra-itk/extra-itk"),
                    *args,
                ]
            launch(
                "pilot",
                op + "-" + kind,
                tool,
                "resident",
                n,
                n,
                "",
                rep,
                j,
                cmd,
                verify,
                folder=folder,
                op=op,
                tool=tool,
                dest=dest,
                side=n,
                rounds=rounds,
            )


if __name__ == "__main__":
    verify_source()
    size = int(sys.argv[1])
    for op in sys.argv[2:]:
        for kind in ("ramp", "uniform"):
            if op == "prepare":
                prepare(size, kind)
            else:
                run(
                    size,
                    op,
                    kind,
                    os.environ.get("CP_TOOLS", "rust itk scipy matlab").split(),
                )
