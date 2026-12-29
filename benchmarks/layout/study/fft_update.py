"""Verify the standalone binding FFT supplement and update only its captured table rows."""

import json
import sys

from evidence import L, read, write
from external_summary import fft_rows, fft_summary


def replace(lines, prefix, values, places):
    (idx,) = [i for i, line in enumerate(lines) if line.startswith(prefix + " & ")]
    lines[idx] = (
        " & ".join([prefix, *(f"{float(v):.{places}f}" for v in values)]) + r" \\"
    )


def resident_line(lines, row):
    side = str(row["side"])
    python = side + r" & \cp{} (Python)"
    if row["backend"] == "prepared":
        return  # Diagnostic only. The table charges planning to both directions.
    label = {
        "python": python,
        "itk": side + " & ITK",
        "rust": side + r" & \cp{} (Rust)",
        "scipy": side + " & SciPy",
        "matlab": side + " & MATLAB",
    }[row["backend"]]
    if row["backend"] == "rust" and not any(s.startswith(label + " & ") for s in lines):
        (i,) = [i for i, s in enumerate(lines) if s.startswith(python + " & ")]
        lines.insert(i, label + " & ")
    if row["backend"] == "itk" and not any(s.startswith(label + " & ") for s in lines):
        (i,) = [i for i, s in enumerate(lines) if s.startswith(python + " & ")]
        lines.insert(i + 1, label + " & ")
    replace(
        lines,
        label,
        [row[k] for k in ("forward_ms", "inverse_ms", "spectrum_mib", "peak_mib")],
        1,
    )


def assemble(out):
    meta = json.loads((out / "run.json").read_text())
    smoke = meta["mode"] == "smoke"
    side = 16 if smoke else 512
    raw = out / "raw"
    runs = read(raw / "runs.csv")
    expected = [
        f"FFT-{side}-{side}-roundtrip-dotnet-{route}--{rep + 1}.1"
        for rep in range(3)
        for route in ("planes", "batch")[:: (-1) ** rep]
    ]
    if [r["run_id"] for r in runs] != expected or any(
        r["threads"] != "1"
        or r["status"] != "ok"
        or int(r["peak_rss_bytes"]) <= 0
        or int(r["order"]) != 1 + i % 2
        for i, r in enumerate(runs)
    ):
        raise ValueError("Incomplete or reordered .NET FFT launches")
    if len((raw / "fft-images.txt").read_text().splitlines()) != 6:
        raise ValueError("Missing .NET image verification")
    binaries = json.loads((out / "binaries.json").read_text())
    hashes = [
        v for k, v in binaries.items() if k.endswith("/libchunkprocessing_ffi.dylib")
    ]
    if len(hashes) != 3 or len(set(hashes)) != 1:
        raise ValueError("Python and .NET must load the same native binary")
    summary = out / "analysis/summary"
    sys.path.insert(0, str(L / "release"))
    from analyze import analyze

    analyze(raw, summary)
    storage = {r["route"]: r for r in read(summary / "matrix.csv")}
    processes = fft_rows(out / "fft", set(meta["tools"]), smoke)
    resident = fft_summary(processes)
    write(summary / "fft-processes.csv", processes)
    write(summary / "fft-resident.csv", resident)
    if smoke:
        return
    results = out / "results"
    results.mkdir(exist_ok=True)
    for name in ("storage.tex", "fft-resident.tex"):
        lines = (out / "paper/results" / name).read_text().splitlines()
        if name == "storage.tex":
            for label, field in [("Forward", "call_ms"), ("Inverse", "inverse_ms")]:
                replace(
                    lines,
                    f"512 & {label} FFT",
                    [
                        storage[route][k]
                        for k in (field, "rss_mib")
                        for route in ("batch", "planes")
                    ],
                    2,
                )
        else:
            for r in resident:
                resident_line(lines, r)
        (results / name).write_text("\n".join(lines) + "\n")
    (results / "README.md").write_text(
        (
            "Direct Rust, Python, .NET and ITK FFT rows were measured. "
            if "itk" in meta["tools"]
            else "Direct Rust, Python and .NET FFT rows were measured. "
        )
        + "Rust includes new planning and temporary storage per direction. Python reuses a plan. "
        + "All SciPy, MATLAB and morphology rows retain the earlier manuscript measurements. "
        "Use run.json for the new development snapshot and paper/results for the preceding tables.\n"
    )


if __name__ == "__main__":
    assemble(L.parents[2])
