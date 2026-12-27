"""B and matching morphology controls from C. Use the original release generators."""

import hashlib
import sys

from record import BENCH, OUT, RAW, launch, rotated, sha, verify_source

sys.path.insert(0, str(BENCH))
import run


def verify(text, dst, expected, n_side):
    samples = [float(l.split()[1]) for l in text.splitlines() if l.startswith("ms ")]
    if len(samples) != 10 or not all(0 < t < 1e6 for t in samples):
        raise ValueError("invalid timings")
    ring = [int(l.split()[1]) for l in text.splitlines() if l.startswith("ring_bytes ")]
    digest = hashlib.sha256()
    with dst.open("rb") as a, expected.open("rb") as b:
        while True:
            block = a.read(1 << 20)
            if block != b.read(1 << 20):
                raise ValueError(f"byte mismatch at block ending at {a.tell()}")
            if not block:
                break
            digest.update(block)
    dst.unlink()
    return [
        {"warmup": int(i < 3), "call_ms": t, "calls": 1, "scratch_bytes": ring[0] if ring else ""} for i, t in enumerate(samples)
    ], (
        "run.py/" + expected.name,
        "exact output bytes",
        n_side**3,
        digest.hexdigest(),
        "final destination of 10 calls",
    )


def fixtures(n):
    path = OUT / str(n)
    path.mkdir(exist_ok=True)
    marker = RAW / f"inputs-{n}.sha256"
    if not marker.exists() or not (path / "convolve").exists():
        sub = path / "ramp"
        sub.mkdir(exist_ok=True)
        run.generate(n, path, False)
        run.generate(n, sub, True)
        run.generate_convolution(n, path)
        marker.write_text(
            "".join(
                f"{sha(f)}  {f.relative_to(path)}\n"
                for f in sorted(path.rglob("*"))
                if f.is_file()
            )
        )
    for line in marker.read_text().splitlines():
        digest, name = line.split("  ")
        if sha(path / name) != digest:
            raise ValueError(name)
    return path


if __name__ == "__main__":
    verify_source()
    mode = sys.argv[1]
    for n in map(int, sys.argv[2:]):
        path = fixtures(n)
        if mode == "prepare":
            continue
        cases = [
            "threshold",
            "threshold-ramp",
            "dilate",
            "erode",
            "convolve",
            "dilate3",
        ]
        for rep in range(5 if n == 256 else 3):
            for case in rotated(cases, rep):
                op = case.split("-")[0]
                data = path / "ramp" if case.endswith("ramp") else path
                src = data / (
                    "values"
                    if op == "threshold"
                    else "copy"
                    if op == "convolve"
                    else "mask"
                )
                tools = ["rust", "itk", "scipy", "matlab"]
                if op == "threshold":
                    tools += ["numpy-bool"]
                if op == "dilate3":
                    tools = ["rust"]
                if op in ("dilate", "erode", "dilate3"):
                    tools += ["rust-full"]
                for j, tool in enumerate(rotated(tools, rep)):
                    if (
                        mode == "matlab"
                        and tool != "matlab"
                        or mode == "cpu"
                        and tool == "matlab"
                    ):
                        continue
                    if rep >= 3 and (
                        tool == "matlab"
                        or tool in ("itk", "scipy")
                        and op != "threshold"
                    ):
                        continue
                    backend = tool.split("-")[0] if tool == "rust-full" else tool
                    name = (
                        "numpy-u8" if tool == "scipy" and op == "threshold" else backend
                    )
                    route = (
                        ("full" if tool == "rust-full" else "ring")
                        if op in ("dilate", "erode", "dilate3") and backend == "rust"
                        else "resident"
                    )
                    dest = OUT / "output.raw"
                    dest.unlink(missing_ok=True)
                    cmd = run.command(
                        backend,
                        [op + ("-full" if route == "full" else ""), str(n), src, dest],
                        OUT,
                    )
                    study = "C" if op == "dilate3" or route == "full" else "B"
                    launch(
                        study,
                        case,
                        name,
                        route,
                        n,
                        n,
                        "",
                        rep,
                        j,
                        cmd,
                        verify,
                        dst=dest,
                        expected=data / op,
                        n_side=n,
                    )
