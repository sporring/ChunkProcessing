"""Prose diagnostics derived from the same paired medians as the manuscript."""

import json
from statistics import median

from evidence import excluded_erosions, read, write

# Paths relative to analysis/. Each manuscript locator in ../index.csv
# points to one or more of these evidence groups.
MAP = {
    "platform": "../host.json ../run.json ../pmset.jsonl repeat/raw/power.csv ../source/benchmarks/layout/ac/host.txt",
    "checks": "checks.json raw/checks.csv repeat/summary/checks.csv raw/lookup-counts.csv",
    "sweeps": "summary/throughput-rss.csv summary/volume-list.csv summary/budgets.csv allocations.csv",
    "resident": "repeat/summary/layout.csv repeat/summary/layout-launches.csv repeat/summary/deviations.csv repeat/summary/slabs.csv repeat/summary/outliers.csv",
    "selection": "repeat/summary/median.csv repeat/summary/median-launches.csv",
    "emd": "summary/matrix.csv (D3) raw/acquisition.csv raw/pivots.csv summary/pivots.csv",
    "traversal": "summary/traversal.csv raw/lookup-counts.csv raw/traversal.csv",
    "depth": "repeat/summary/depth.csv repeat/raw/depth.csv",
    "storage": "summary/morphology.csv summary/matrix.csv (FFT) raw/checks.csv",
    "external": "summary/reductions.csv summary/matrix.csv (B)",
    "additional": "summary/matrix.csv (pilot) raw/checks.csv (objects in notes)",
    "public": "repeat/summary/bindings.csv repeat/summary/private-abi.csv repeat/raw/images.txt repeat/raw/fixtures.sha256",
    "plot-512": "summary/throughput-rss.csv (z=512)",
    "plot-1024": "summary/throughput-rss.csv (z=1024)",
    "literature": "Literature review, no timing data",
    "model": "Illustrative support geometry, no timing data",
    "api": "Source snapshot under ../source/crates and ../source/bindings, manual scope review",
    "algorithm": "../source/crates/chunkprocessing/src/median, manual review of ring and scratch formulas",
}


def fresh_repeats(provenance):
    # MATLAB records the process as matlab-N-log and verifies matlab-N.csv.
    return {
        r["key"].removesuffix("-log")
        for r in provenance
        if r["series"] == "repeat" and r["origin"] == "new"
    }


def summarize(dest, tools):
    mapping = MAP.copy()
    mapping["resident-fft"] = "Not selected. Captured table in ../paper/results/fft-resident.tex"
    if tools & {"matlab", "scipy"}:
        mapping["external"] += " summary/external.csv summary/comparison-origins.csv"
        mapping["additional"] += (
            " summary/external.csv summary/median-512-estimates.csv"
        )
        mapping["public"] += " summary/binding-peaks.csv (shared process peaks)"
        mapping["resident-fft"] = (
            "summary/fft-resident.csv summary/fft-processes.csv ../fft/"
        )
    if "rust" in tools:
        mapping["public"] += " summary/direct-volume.csv summary/direct-processes.csv ../direct/"
        mapping["resident-fft"] = "summary/fft-resident.csv summary/fft-processes.csv ../fft/"
    write(dest / "mapping.csv", [{"group": k, "files": v} for k, v in mapping.items()])
    matrix = read(dest / "summary/matrix.csv")
    runs = read(dest / "raw/runs.csv")
    samples = read(dest / "raw/samples.csv")
    repeat = dest / "repeat/summary"
    checked = read(repeat / "checks.csv")
    provenance = read(dest / "provenance.csv")
    current = {r["key"] for r in provenance if r["origin"] == "new"}
    fresh = fresh_repeats(provenance)
    checks = {
        "primary": len(runs),
        "new_primary": sum(r["run_id"] in current for r in runs),
        "settings": len(matrix),
        "observations": len(samples),
        "warmups": sum(int(r["warmup"]) for r in samples),
        "repeat": len(checked),
        "new_repeat": sum(r["run"] in fresh for r in checked),
        "repeat_power": len(read(dest / "repeat/raw/power.csv")),
        "traversal": len(read(dest / "raw/traversal.csv")),
        "instrumented": len(read(dest / "raw/lookup-counts.csv")),
        "repeat_outputs": sum(int(r["checked_destinations"]) for r in checked),
        "swapouts": sum(int(r["Swapouts"]) for r in runs if r["run_id"] in current),
    }
    for k in ("layout", "slabs", "median"):
        checks[k] = sum(
            int(r["checked_destinations"]) for r in checked if r["run"].startswith(k)
        )
    (dest / "checks.json").write_text(json.dumps(checks, indent=2))
    write(
        dest / "allocations.csv",
        [
            {
                "run_id": r["run_id"],
                "heap_requests": 0,
                "evidence": "sweep.rs assertion on all four timed sweeps and verification sweep",
            }
            for r in runs
            if r["study"] == "A"
        ],
    )
    rows = []

    def record(group, key, **metrics):
        for name, value in metrics.items():
            rows.append({"group": group, "case": key, "metric": name, "value": value})

    def overlap(group, k):
        return max(float(r[k + "_lo"]) for r in group) <= min(
            float(r[k + "_hi"]) for r in group
        )

    for depth in ("512", "1024"):
        v = {
            r["route"] + r["q"]: r
            for r in matrix
            if r["study"] == "A" and r["z"] == depth
        }
        choices = [k for k in v if v[k]["q"]]
        record(
            "sweeps",
            depth,
            list_pct=100
            * (float(v["list"]["sweep_ms"]) / float(v["volume"]["sweep_ms"]) - 1),
            ranges_overlap=overlap(
                [v[k] for k in ["volume", "list", "borrowed1"]], "sweep_ms"
            ),
            fastest_window=max(choices, key=lambda k: float(v[k]["mvox_s"])),
            under_8_MiB=" ".join(k for k in choices if float(v[k]["rss_mib_hi"]) <= 8),
        )
    cases = read(repeat / "layout.csv")
    launches = read(repeat / "layout-launches.csv")
    slabs = [r for r in read(repeat / "slabs.csv") if r["count"] == "32"]
    record(
        "resident",
        "all",
        slab32_min=min(float(r["over_one"]) for r in slabs),
        slab32_max=max(float(r["over_one"]) for r in slabs),
        clipped_ratio=median(float(r["clipped_over_volume"]) for r in cases),
        packed_pct=100 * (median(float(r["packed_over_clipped"]) for r in cases) - 1),
        packed_slower=sum(float(r["packed_over_clipped"]) > 1 for r in cases),
    )
    for row in cases:
        key = [row[f] for f in ("op", "depth", "width")]
        diff = [
            float(r["list_ms"]) - float(r["volume_ms"])
            for r in launches
            if [r[f] for f in ("op", "depth", "width")] == key
        ]
        record(
            "resident",
            " ".join(key),
            paired_diff_us=1000 * median(diff),
            list_pct=100 * (float(row["list_over_volume"]) - 1),
        )
    for r in read(repeat / "median.csv"):
        record(
            "selection",
            " ".join(r[k] for k in ["width", "image", "method"]),
            saved_pct=100 * (1 - 1 / float(r["baseline_over_method"])),
        )
    fft = {r["route"]: r for r in matrix if r["study"] == "FFT"}
    for k in ("call_ms", "inverse_ms", "rss_mib"):
        a, b = [float(fft[x][k]) for x in ("batch", "planes")]
        record("storage", k, saved=a - b, saved_pct=100 * (1 - b / a))
    for size in ("256", "512"):
        for case in ("threshold", "threshold-ramp"):
            v = {
                r["backend"]: r for r in matrix if r["z"] == size and r["case"] == case
            }
            record(
                "external",
                size + " " + case,
                overlap=overlap([v["rust"], v["numpy-bool"]], "call_ms"),
                difference_ms=float(v["rust"]["call_ms"])
                - float(v["numpy-bool"]["call_ms"]),
            )
        for case in sorted(
            {r["case"] for r in matrix if r["study"] == "pilot" and r["z"] == size}
        ):
            v = {
                r["backend"]: float(r["call_ms"])
                for r in matrix
                if r["z"] == size and r["case"] == case
            }
            record(
                "additional",
                size + " " + case,
                fastest=min(v, key=v.get),
                itk_over_rust=v["itk"] / v["rust"],
            )
    api = read(repeat / "bindings.csv")
    for image in ("ramp", "uniform"):
        v = [
            float(r["ms"])
            for r in api
            if r["operation"] == "median"
            and r["input"] == image
            and r["method"] in {"NetPlanes", "NetVolume", "Python"}
        ]
        record("public", image, median_spread_pct=100 * (max(v) / min(v) - 1))
    write(dest / "claims.csv", rows)
    notes = []
    if excluded_erosions(tools):
        notes.append(
            "Erosion support changed. Archived erosion observations have been "
            "excluded. Use --tool all for a matched external comparison."
        )
    if checks["swapouts"]:
        notes.append(
            "Swapouts recorded during new measurements. Review memory pressure."
        )
    if any(
        float(r["mvox_s_lo"]) <= 370 or float(r["mvox_s_hi"]) >= 570
        for r in matrix
        if r["study"] == "A" and r["z"] in ("512", "1024")
    ):
        notes.append(
            "Some error bars exceed the manuscript plot limits. Adjust axes before typesetting."
        )
    if any(
        r["lowest_rss"] != "itk"
        for r in read(dest / "summary/reductions.csv")
        if r["case"] != "median"
    ):
        notes.append("Lowest competing RSS changed. Revise the table caption.")
    (dest / "review.json").write_text(json.dumps(notes, indent=2))
