"""Render benchmark CSV files as Markdown without running any clients."""
import csv
from math import prod
from pathlib import Path
from statistics import median
import sys


NAMES = {
    "rust": "ChunkProcessing",
    "rust-window": "Rust window",
    "dotnet-abi": "F# / P/Invoke",
    "python-abi": "NumPy / ctypes",
    "stack": "StackProcessing",
    "matlab": "MATLAB",
    "itk": "ITK C++",
    "numpy-bool": "NumPy bool out",
    "qim3d": "qim3d",
    "scipy": "SciPy",
}


def summarize(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    sweep = bool(rows and "kernel" in rows[0])
    label = "ZYX · kernel · case" if sweep else "Case"
    print(f"| {label} | Backend | First ms | Warm-up ms | Median ms | Range ms | Mvox/s | Peak MiB | Wall s |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    hashes = {}
    for row in rows:
        case = row["case"]
        if sweep:
            shape = tuple(row[axis] for axis in ("depth", "height", "width"))
            count = prod(map(int, shape))
            key = (shape, row["kernel"])
            inputs = row["input_sha256"], row["kernel_sha256"]
            if hashes.setdefault(key, inputs) != inputs:
                raise ValueError(f"Inconsistent input or weights for {key}")
            # Floating-point results may differ across clients. Within one client
            # a change of buffering must preserve the exact output.
            key += ("rust" if row["backend"] in ("dotnet-abi", "python-abi", "rust-window")
                    else row["backend"],)
            case = f"{'×'.join(shape)} · {row['kernel']}³ · {case}"
        else:
            side = int(row["side"])
            count = side**3
            key = (side, case.removesuffix("-planes").removesuffix("-full")
                   .removesuffix("-staged").removesuffix("-io"))
        digest = row["output_sha256"]
        if hashes.setdefault(key, digest) != digest:
            raise ValueError(f"Inconsistent outputs for {key}")
        name = NAMES[row["backend"]]
        if name == "SciPy" and case.startswith("threshold"):
            name = "NumPy u8 out"
        first = float(row["first_ms"])
        warm = float(row["warm1_ms"]) + float(row["warm2_ms"])
        samples = [float(row[f"run{i}_ms"]) for i in range(1, 8)]
        ms = median(samples)
        rate = count / (ms * 1000)
        rss = row["peak_mib"] or "—"
        wall = float(row["wall_ms"]) / 1000
        print(f"| {case} | {name} | {first:.2f} | {warm:.2f} | {ms:.3f} | "
              f"{min(samples):.2f}–{max(samples):.2f} | {rate:.1f} | {rss} | {wall:.3f} |")


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        summarize(Path(arg))
        print()
