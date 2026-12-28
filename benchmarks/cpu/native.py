"""Paired direct calls to the native libraries used by the bindings."""

import csv
import io
import itertools
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from statistics import median

import inspect_fma
import isolate
import probe

PROFILES = ("control", "shipping", "maximum", "grouped")
FEATURES = ("x86-packed-count", "x86-maximum-trial", "x86-axis-trial")
KEY = ("case", "height", "width", "offset")


def expected(name):
    return {"cpu-dispatch", "fft", *FEATURES[: PROFILES.index(name)]}


def flags(name):
    if name == "control":
        return ["--no-default-features"]
    extras = FEATURES[1 : PROFILES.index(name)]
    return (
        ["--features", ",".join("chunkprocessing/" + f for f in extras)]
        if extras
        else []
    )


def order(launch, visit):
    return [PROFILES[(launch - 1 + visit + step) % 4] for step in (0, 1, 3, 2)]


def inspect_library(path):
    def run(*cmd):
        return subprocess.check_output([*cmd, path], text=True, timeout=30)

    symbols = [
        s.split()[-1] for s in run("nm").splitlines() if inspect_fma.axis_symbol(s)
    ]
    option = "--disassemble-symbols=" if sys.platform == "darwin" else "--disassemble="
    loops = {}
    for symbol in symbols:
        asm = run("objdump", "-d", option + symbol)
        widths = list(inspect_fma.vector_loops(asm.splitlines()))
        if sorted(taps for taps, _ in widths) != [3, 5]:
            raise ValueError(f"Unrecognized axis loops {widths}")
        loops[symbol] = dict(widths)
    if not loops:
        raise ValueError("No individually inspectable axis symbols")
    return loops


def build(name, info, target):
    cmd = [
        "cargo",
        "build",
        "--release",
        "--locked",
        "-p",
        "chunkprocessing-ffi",
        "--target",
        info["triple"],
        "--target-dir",
        target,
        "--message-format=json-render-diagnostics",
        *flags(name),
    ]
    records = subprocess.check_output(
        cmd,
        cwd=probe.ROOT,
        text=True,
        env=dict(
            os.environ, CARGO_ENCODED_RUSTFLAGS="", CARGO_PROFILE_RELEASE_STRIP="none"
        ),
    )
    artifacts = [json.loads(line) for line in records.splitlines()]
    (features,) = [
        a["features"]
        for a in artifacts
        if a.get("target", {}).get("name") == "chunkprocessing"
    ]
    if set(features) != expected(name):
        raise ValueError(f"Unexpected core features {name} {features}")
    (lib,) = [
        Path(p)
        for a in artifacts
        if a.get("target", {}).get("name") == "chunkprocessing_ffi"
        for p in a["filenames"]
        if Path(p).suffix in (".dll", ".so", ".dylib")
    ]
    path = target / (name + lib.suffix)
    shutil.copyfile(lib, path)
    profile = {
        "features": features,
        "cargo_flags": flags(name),
        "binary_sha256": isolate.digest(path),
    }
    if not info["control_only"]:
        try:
            profile["axis_pixels_per_iteration"] = inspect_library(path)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            profile["axis_inspection_error"] = str(error)
            print(f"{name} axis inspection inconclusive. {error}", file=sys.stderr)
    info["profiles"][name] = profile
    return path


def shapes(quick):
    masks = [(32, 257)]
    images = [(32, 257)]
    if not quick:
        masks += [(512, 1024), (2048, 4096)]
        images += [(256, 128), (256, 512), (256, 1024)]
    return {"mask": masks, "image": images}


def cases(quick):
    names = {
        "mask": ["packed_count"],
        "image": ["maximum_dense", "maximum_plane", "axis3_fma_f32", "axis_fma_f32"],
    }
    return {
        (case, h, w, offset)
        for kind, sizes in shapes(quick).items()
        for h, w in sizes
        for case in names[kind]
        for offset in range(2)
    }


def summarize(rows, launches, samples, required):
    groups = {}
    hashes = {}
    for row in rows:
        key = tuple(row[k] for k in KEY)
        groups.setdefault((key, row["launch"]), []).append(row)
        if hashes.setdefault(key, row["fingerprint"]) != row["fingerprint"]:
            raise ValueError(f"Output mismatch {key}")
    if set(groups) != {(k, i) for k in required for i in range(1, launches + 1)}:
        raise ValueError("Missing or unexpected native comparisons")
    summary = []
    for key in sorted(required):
        timings = {name: [] for name in PROFILES}
        for launch in range(1, launches + 1):
            batch = groups[key, launch]
            if len(batch) != (samples + 2) * 4:
                raise ValueError(f"Wrong visit count {key}")
            measured = {name: [] for name in PROFILES}
            for i, row in enumerate(batch):
                visit, position = divmod(i, 4)
                name = order(launch, visit)[position]
                phase = ["first", "warmup", "sample"][min(visit, 2)]
                if (
                    row["visit"] != visit
                    or row["position"] != position
                    or row["profile"] != name
                    or row["phase"] != phase
                    or row["elapsed_ns"] <= 0
                    or row["calls"] <= 0
                    or row["addresses"] != batch[0]["addresses"]
                    or row["calls"] != batch[visit * 4]["calls"]
                ):
                    raise ValueError(f"Invalid visit {key} {launch} {i}")
                if phase == "sample":
                    measured[name].append(row["elapsed_ns"] / row["calls"])
            for name in PROFILES:
                timings[name].append(median(measured[name]))
        for base, trial in itertools.pairwise(PROFILES):
            ratios = [a / b for a, b in zip(timings[base], timings[trial])]
            summary.append(
                dict(
                    zip(KEY, key),
                    baseline=base,
                    candidate=trial,
                    baseline_ns=median(timings[base]),
                    candidate_ns=median(timings[trial]),
                    median_speedup=median(ratios),
                    min_speedup=min(ratios),
                    max_speedup=max(ratios),
                    wins=sum(r > 1 for r in ratios),
                    launches=launches,
                    fingerprint=hashes[key],
                )
            )
    return summary


def run(info, out, quick, cpu, axis_placement=False):
    isolate.configure(info, cpu)
    target = probe.TARGET / "native-bindings"
    target.mkdir(exist_ok=True, parents=True)
    driver = "placement-driver" if axis_placement else "driver"
    exe = target / (driver + (".exe" if os.name == "nt" else ""))
    subprocess.run(
        [
            "rustc",
            "--edition=2021",
            "-O",
            "--target",
            info["triple"],
            "benchmarks/cpu/native.rs",
            "-o",
            exe,
        ],
        cwd=probe.ROOT,
        check=True,
    )
    features = dict(
        zip(
            ("avx", "avx2", "fma", "popcnt"),
            (v == "true" for v in probe.command(exe, "--features").split()),
            strict=True,
        )
    )
    info.update(
        native_bindings=True,
        control_only=not all(features.values()),
        detected=features,
        driver_sha256=isolate.digest(exe),
        quick=quick,
    )
    if info["control_only"]:
        if not quick:
            raise ValueError(
                "Native comparison requires x86-64 AVX2, FMA and POPCNT. Use --quick for protocol checks."
            )
        print("Control only. No x86 performance evidence.")
    if axis_placement:
        import placement

        info["launches"] = 4 if quick else 16
        libraries = placement.libraries(info, target)
        if not info["control_only"]:
            placement.inspect_builds(libraries, info)
    else:
        libraries = [build(name, info, target) for name in PROFILES]

    def verify():
        if any(
            isolate.digest(path) != info["profiles"][name]["binary_sha256"]
            for name, path in zip(PROFILES, libraries)
        ):
            raise ValueError("Native library changed during comparison")

    verify()
    isolate.pin(info)
    rows = []
    sizes = [
        f"{kind}x{h}x{w}" for kind, group in shapes(quick).items() for h, w in group
    ]
    required = cases(quick)
    if axis_placement:
        required = placement.cases(quick)
        sizes = sorted({f"imagex{h}x{w}" for _, h, w, _ in required})
    info["shapes"] = sizes
    for launch in range(1, info["launches"] + 1):
        print(f"Native {launch}/{info['launches']}", flush=True)
        started = probe.now().isoformat()
        options = []
        if axis_placement:
            order_code = "".join(
                str(PROFILES.index(p)) for p in placement.load_order(launch)
            )
            options.append("--load=" + order_code)
        raw = subprocess.check_output(
            [exe, str(launch), str(info["samples"]), *libraries, *options, *sizes],
            cwd=probe.ROOT,
            text=True,
        )
        info["runs"].append(
            {"launch": launch, "started": started, "finished": probe.now().isoformat()}
        )
        stream = io.StringIO(raw)
        if axis_placement:
            info["runs"][-1].update(
                placement.read_loads(stream, launch, info["placement"].get("loops", {}))
            )
        for row in csv.DictReader(stream):
            for field in (
                "height",
                "width",
                "offset",
                "visit",
                "position",
                "elapsed_ns",
                "calls",
            ):
                row[field] = int(row[field])
            row.update(profile=PROFILES[int(row["profile"])], launch=launch)
            rows.append(row)
        probe.write_rows(out / "raw.csv", rows)
    verify()
    summary = summarize(rows, info["launches"], info["samples"], required)
    if axis_placement:
        placement.check_reference(info, summary)
        # One launch per order in a quick run. Keep its actual timing rotation.
        if not quick:
            probe.write_rows(
                out / "by-order.csv",
                list(
                    placement.by_order(
                        rows, info["launches"], info["samples"], required
                    )
                ),
            )
    probe.write_rows(out / "summary.csv", summary)
    info.update(end=probe.now().isoformat(), verified_cases=len(required))
    (out / "host.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {len(rows)} visits in {len(required)} cases")
