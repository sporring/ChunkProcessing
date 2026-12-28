"""Independent Cargo builds and same-buffer measurements for probe.py."""

import csv
import hashlib
import io
import os
import subprocess
import sys
from pathlib import Path
from statistics import median

import probe
from probe import CANDIDATES

PROFILES = ("shipping", *CANDIDATES)


def order(launch):
    # Balanced positions and all 12 ordered pairs of consecutive builds.
    return [PROFILES[(i + launch - 1) % 4] for i in (0, 1, 3, 2)]


def supported(profile, triple):
    return triple.startswith("x86_64-") and all(
        profile["features"].get(feature, {}).get("detected")
        for feature in ("avx", "avx2", "popcnt", "fma")
    )


def configure(info, cpu):
    if sys.platform == "linux":
        allowed = sorted(os.sched_getaffinity(0))
        if cpu is not None and cpu not in allowed:
            raise ValueError(f"CPU {cpu} unavailable. Allowed CPUs are {allowed}")
        info.update(allowed_cpus=allowed, timed_cpu=allowed[0] if cpu is None else cpu)


def pin(info):
    if "timed_cpu" in info:
        cpu = info["timed_cpu"]
        os.sched_setaffinity(0, {cpu})
        if os.sched_getaffinity(0) != {cpu}:
            raise RuntimeError("Failed to restrict affinity")
        print(f"Timed child processes inherit CPU {cpu}")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def link(artifacts, info):
    # Separate Cargo builds prevent Cargo feature unification. Only the
    # outer library differs. Resolve its shared dependencies once.
    flags = ["--edition=2021", "-O", "--target", info["triple"]]
    builds = {}
    for name in PROFILES:
        for record in artifacts[name]:
            for file in record.get("filenames", []):
                if not file.endswith(".rlib"):
                    continue
                path = Path(file)
                if record["target"]["name"] != "chunkprocessing":
                    if name == "shipping":
                        flags.extend(["-L", "dependency=" + str(path.parent)])
                    continue
                features = set(record["features"])
                expected = {"cpu-dispatch", "fft"}
                if name != "shipping":
                    expected.add(probe.isolated_feature(name))
                if features != expected or name in builds:
                    raise ValueError(f"Unexpected {name} features {features}")
                builds[name] = {"features": sorted(features), "sha256": digest(path)}
                flags.extend(["--extern", f"{name}={path}"])
    if set(builds) != set(PROFILES):
        raise ValueError(f"Incomplete Cargo build set {list(builds)}")
    exe = probe.TARGET / ("fixed.exe" if os.name == "nt" else "fixed")
    subprocess.run(
        ["rustc", *flags, "benchmarks/cpu/fixed.rs", "-o", exe],
        cwd=probe.ROOT,
        check=True,
    )
    info["fixed"] = {"libraries": builds, "binary_sha256": digest(exe), "runs": []}
    return exe


def run(exe, info, quick):
    rows = []
    for launch in range(1, info["launches"] + 1):
        print(f"Shared buffers {launch}/{info['launches']}", flush=True)
        args = [exe, str(launch)]
        if quick:
            args.append("--quick")
        if info["sweep"]:
            args.append("--sweep")
        start = probe.now().isoformat()
        raw = subprocess.check_output(args, cwd=probe.ROOT, text=True)
        info["fixed"]["runs"].append(
            {"launch": launch, "start": start, "end": probe.now().isoformat()}
        )
        for row in csv.DictReader(io.StringIO(raw)):
            for field in row.keys() - {
                "case",
                "profile",
                "candidate",
                "phase",
                "layout",
                "fingerprint",
            }:
                row[field] = int(row[field])
            rows.append(dict(launch=launch, **row))
    return rows


def fixed_cases(quick, sweep):
    images = [(32, 257)] if quick else [(32, 257), (256, 512)]
    masks = [(32, 257)] if quick else [(32, 257), (512, 1024), (2048, 4096)]
    cases = set()
    for offset in (0, 1):
        for h, w in images:
            for mode in ("dense", "planes"):
                cases.add(("maximum", "maximum_" + mode, 5, h, w, offset))
            cases.add(("axis", "axis_fma_f32", 1, h, w, offset))
        for h, w in masks:
            for op in ("packed_count", "packed_threshold_count"):
                cases.add(("count", op, 1, h, w, offset))
    for width in [2047, 2048, 4099] if sweep and not quick else [4099]:
        for name in CANDIDATES:
            for direction in ("forward", "inverse"):
                cases.add(
                    (
                        name,
                        "fft_z_dense_" + direction,
                        256 if quick else 512,
                        1,
                        width,
                        0,
                    )
                )
    return cases


def summarize_fixed(rows, reference, quick, sweep):
    keys = ("candidate", *probe.KEY, "offset")
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in keys)
        groups.setdefault(key, {}).setdefault(row["launch"], []).append(row)
    expected = fixed_cases(quick, sweep)
    if set(groups) != expected:
        raise ValueError(f"Wrong fixed-buffer coverage {set(groups) ^ expected}")
    result = []
    launches, samples = (1, 3) if quick else (4, 7)
    for key, runs in sorted(groups.items()):
        ref = reference[key[1:-1]]
        if set(runs) != set(range(1, launches + 1)):
            raise ValueError(f"Incomplete pairs for {key}")
        times = []
        ratios = []
        for launch, group in runs.items():
            phases = ["first", "warmup"] + ["sample"] * samples
            if len(group) != 2 * len(phases):
                raise ValueError(f"Wrong visit count for {key}")
            pair = [[], []]
            for i, row in enumerate(group):
                visit, pos = divmod(i, 2)
                side = (launch - 1 + visit + pos) % 2
                if (
                    row["visit"] != visit
                    or row["position"] != pos
                    or row["profile"] != ("shipping", key[0])[side]
                    or row["phase"] != phases[visit]
                    or not row["layout"]
                    or row["layout"] != group[0]["layout"]
                    or row["calls"] <= 0
                    or row["calls"] != group[i - pos]["calls"]
                    or row["elapsed_ns"] <= 0
                    or row["allocations"]
                    or row["fingerprint"] != ref["shipping_fingerprint"]
                    or row["scratch_bytes"] != ref["shipping_scratch_bytes"]
                ):
                    raise ValueError(
                        f"Invalid visit for {key}, launch {launch}, visit {visit}"
                    )
                if visit >= 2:
                    pair[side].append(row["elapsed_ns"] / row["calls"])
            a, b = map(median, pair)
            times.append((a, b))
            ratios.append(a / b)
        baseline, trial = map(median, zip(*times))
        result.append(
            dict(
                zip(keys, key),
                shipping_ns=baseline,
                trial_ns=trial,
                speedup=median(ratios),
                min_ratio=min(ratios),
                max_ratio=max(ratios),
            )
        )
    return result


def finish(out, summary, fixed_rows, quick, sweep, control_only):
    reference = {tuple(r[k] for k in probe.KEY): r for r in summary}
    sizes = {True: (25, 30), False: (58, 162)}
    expected = sizes[quick][int(sweep)]
    if len(reference) != expected:
        raise ValueError(f"Expected {expected} independent cases, got {len(reference)}")
    missing = probe.axis_cases(quick, sweep) - reference.keys()
    if missing:
        raise ValueError(f"Missing convolution controls {missing}")
    fixed = summarize_fixed(fixed_rows, reference, quick, sweep)
    probe.write_rows(out / "summary.csv", summary)
    probe.write_rows(out / "fixed-summary.csv", fixed)
    print(
        f"{len(summary)} independent cases and {len(fixed)} shared-buffer comparisons verified"
    )
    if control_only:
        print("Protocol check only. No native x86 measurements.")
        return
    for candidate in CANDIDATES:
        for label, select in (
            ("five-tap X", lambda r: r["case"] == "axis_fma_f32"),
            (
                "dense 512 Z FFT",
                lambda r: r["case"].startswith("fft_z_dense") and r["depth"] == 512,
            ),
        ):
            ratios = [r[candidate + "_speedup"] for r in summary if select(r)]
            if ratios:
                print(
                    f"{candidate:8} {label:16} {median(ratios):.3f}x independent processes"
                )
    for r in fixed:
        if not r["offset"] and not r["case"].startswith("fft"):
            print(
                f"{r['case']:24} {r['height']}x{r['width']}  {r['speedup']:.3f}x shared buffers"
            )
