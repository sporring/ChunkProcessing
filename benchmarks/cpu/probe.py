"""Build and compare baseline, shipping and host-specific single-threaded CPU probes."""

import argparse
import csv
import datetime as dt
import hashlib
import io
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "target" / "cpu-probe"
KEY = ("case", "depth", "height", "width")
CANDIDATES = ("maximum", "count", "axis")


def axis_cases(quick, sweep):
    shapes = [(32, 257)] if quick else [(32, 257), (256, 512)]
    cases = {
        (name, 1, h, w) for name in ("axis_fma_f32", "axis3_fma_f32") for h, w in shapes
    }
    if sweep:
        heights = (
            [32]
            if quick
            else [
                2,
                4,
                8,
                16,
                32,
                48,
                64,
                96,
                128,
                256,
                384,
                512,
                768,
                1024,
                1536,
                2048,
                4096,
            ]
        )
        cases.update(("axis_fma_f32", 1, h, 1024) for h in heights)
        if not quick:
            for base in (128, 256, 512, 1024):
                for w in (base - 1, base, base + 1, base + 4):
                    cases.add(("axis_fma_f32", 1, 32768 // w, w))
    return cases


def fft_cases(quick, sweep):
    """Require the full FFT matrix even if all binaries omit the same case."""
    cases = []
    z = []
    for n in [256] if quick else [256, 512]:
        cases.extend([("x", 1, 64, n), ("y", 1, n, n // 2 + 1), ("xyz", n, n, 16)])
        z.append((n, 4099))
    if sweep:
        z.append((65, 257))
        if not quick:
            z.extend((n, 4099) for n in (64, 128, 1024))
            z.extend((512, w) for w in (1023, 1024, 1025, 2047, 2048, 2049))
    cases.extend((mode, n, 1, w) for n, w in z for mode in ("z_dense", "z_planes"))
    return {
        (f"fft_{case}_{direction}", d, h, w)
        for case, d, h, w in cases
        for direction in ("forward", "inverse")
    }


def summarize(rows, launches, samples, profiles):
    """Match complete batches first. Each process contributes one median."""
    cases = {}
    expected = {(p, i) for p in profiles for i in range(1, launches + 1)}
    for row in rows:
        key = tuple(row[k] for k in KEY)
        if row["allocations"] or row["elapsed_ns"] <= 0 or row["calls"] <= 0:
            raise ValueError(f"Allocation or invalid timing for {key}")
        cases.setdefault(key, {}).setdefault(
            (row["profile"], row["launch"]), []
        ).append(row)
    if not cases:
        raise ValueError("No measurements")
    result = []
    counts = {}
    for key, groups in cases.items():
        if set(groups) != expected:
            raise ValueError(f"Missing or extra process for {key}")
        fft = key[0].startswith("fft_")
        summary = dict(zip(KEY, key))
        for field in ("scratch_bytes", "fingerprint"):
            values = {r[field] for group in groups.values() for r in group}
            if len(values) != 1 and not fft:
                raise ValueError(f"{field} mismatch for {key}")
            summary[field] = next(iter(values)) if len(values) == 1 else ""
        if fft:
            other = (
                key[0].replace("_z_dense_", "_z_planes_")
                if "_z_dense_" in key[0]
                else key[0].replace("_z_planes_", "_z_dense_")
            )
            if other != key[0]:
                paired = cases.get((other, *key[1:]), {})
                for run, group in groups.items():
                    if [r["fingerprint"] for r in group] != [
                        r["fingerprint"] for r in paired.get(run, [])
                    ]:
                        raise ValueError(f"Z layout mismatch for {key} {run}")
        times = {}
        for profile in profiles:
            visits = [
                r for (p, _), group in groups.items() if p == profile for r in group
            ]
            for field in ("scratch_bytes", "fingerprint"):
                unique = {r[field] for r in visits}
                if len(unique) != 1:
                    raise ValueError(f"Unstable {field} for {key} {profile}")
                summary[profile + "_" + field] = unique.pop()
            summary[profile + "_max_relative_l2"] = ""
            if fft:
                errors = [r.get("relative_l2") for r in visits]
                if not all(e is not None and 0 <= e < 2e-5 for e in errors):
                    raise ValueError(f"Unverified FFT data for {key} {profile}")
                summary[profile + "_max_relative_l2"] = max(errors)
            values = []
            for i in range(1, launches + 1):
                group = groups[profile, i]
                if [r["phase"] for r in group] != ["first", "warmup"] + [
                    "sample"
                ] * samples:
                    raise ValueError(f"Incomplete timings for {key}")
                values.append(median(r["elapsed_ns"] / r["calls"] for r in group[2:]))
            times[profile] = values
            summary[profile + "_ns"] = median(values)
            summary[profile + "_min_ns"] = min(values)
            summary[profile + "_max_ns"] = max(values)
            pixels = summary["depth"] * summary["height"] * summary["width"]
            summary[profile + "_mpix_s"] = 1000 * pixels / median(values)
        for name in ("image_trial", *CANDIDATES):
            if name not in profiles:
                continue
            for field in ("scratch_bytes", "fingerprint"):
                if summary[name + "_" + field] != summary["shipping_" + field]:
                    raise ValueError(f"Image trial changed {field} for {key} ({name})")
        if "image_trial" in profiles:
            if key[0] in ("packed_count", "packed_count4"):
                counts[key] = (times["shipping"], summary["fingerprint"])
            summary.update(count4_speedup="", count4_min_ratio="", count4_max_ratio="")
        for label, left, right in (
            ("speedup", "portable", "native"),
            ("shipping_speedup", "portable", "shipping"),
            ("shipping_over_native", "shipping", "native"),
            ("fma_speedup", "avx2", "avx2_fma"),
            ("image_speedup", "shipping", "image_trial"),
            *((name + "_speedup", "shipping", name) for name in CANDIDATES),
        ):
            if left in times and right in times:
                ratios = [a / b for a, b in zip(times[left], times[right])]
                summary[label] = median(ratios)
                if right in ("image_trial", *CANDIDATES):
                    prefix = label.removesuffix("speedup")
                    summary[prefix + "min_ratio"] = min(ratios)
                    summary[prefix + "max_ratio"] = max(ratios)
        result.append(summary)
    for row in result:
        if not counts or row["case"] != "packed_count":
            continue
        key = tuple(row[k] for k in KEY)
        current, fingerprint = counts[key]
        control, check = counts.get(("packed_count4", *key[1:]), (None, None))
        if control is None or check != fingerprint:
            raise ValueError(f"Packed control missing or inconsistent for {key}")
        ratios = [a / b for a, b in zip(current, control)]
        row.update(
            count4_speedup=median(ratios),
            count4_min_ratio=min(ratios),
            count4_max_ratio=max(ratios),
        )
    return result


def command(*args, optional=False):
    try:
        return subprocess.check_output(
            args,
            cwd=ROOT,
            text=True,
            errors="replace",
            timeout=15,
            stderr=subprocess.DEVNULL if optional else None,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        if optional:
            return None
        raise


def facts(*args):
    return command(*args, optional=True)


def host():
    status = facts(
        "git",
        "status",
        "--porcelain",
        "--",
        "crates",
        "Cargo.toml",
        "Cargo.lock",
        "benchmarks",
        "tests/support/fft_reference.rs",
        ":(exclude)benchmarks/results",
    )
    info = {
        "os": platform.system(),
        "release": platform.release(),
        "arch": platform.machine(),
        "logical_cpus": os.cpu_count(),
        "rustc": command("rustc", "-vV"),
        "cargo": command("cargo", "--version"),
        "python": platform.python_version(),
        "revision": facts("git", "rev-parse", "HEAD"),
        "branch": facts("git", "symbolic-ref", "--short", "-q", "HEAD"),
        "dirty": bool(status) if status is not None else None,
    }
    if sys.platform == "darwin":
        info.update(
            model=facts("sysctl", "-n", "machdep.cpu.brand_string"),
            hardware=facts("sysctl", "-n", "hw.model"),
            low_power=facts("pmset", "-g", "custom"),
            macos=platform.mac_ver()[0],
            memory_bytes=facts("sysctl", "-n", "hw.memsize"),
            translated=facts("sysctl", "-n", "sysctl.proc_translated"),
            power=(facts("pmset", "-g", "batt") or "").partition("\n")[0] or None,
        )
        if not info["model"]:
            details = facts("system_profiler", "SPHardwareDataType") or ""
            for field, key in [("Chip", "model"), ("Model Identifier", "hardware")]:
                match = re.search(rf"(?m)^\s*{field}:[ \t]*(.+)$", details)
                if match:
                    info[key] = match[1].strip()
    elif sys.platform == "win32":
        info.update(
            model=facts(
                "powershell.exe",
                "-NoProfile",
                "-Command",
                "Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors | ConvertTo-Json -Compress",
            )
            or os.environ.get("PROCESSOR_IDENTIFIER"),
            memory_bytes=facts(
                "powershell.exe",
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory",
            ),
            power=facts("powercfg", "/getactivescheme"),
        )
    else:
        info.update(
            model=facts("lscpu") or platform.processor(),
            governor=facts(
                "cat", "/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"
            ),
            memory=facts("grep", "^MemTotal", "/proc/meminfo"),
        )
    return info


def supports_fma_control(features):
    return all(
        features.get(f, {}).get("detected", False) for f in ("avx", "avx2", "fma")
    )


def isolated_feature(name):
    return "x86-packed-count" if name == "count" else f"x86-{name}-trial"


def cargo_flags(name, isolated=False):
    if isolated:
        # Keep the pre-promotion baseline for the one-feature experiments.
        flags = ["--no-default-features", "--features", "cpu-dispatch,fft"]
        if name in CANDIDATES:
            flags.extend(["--features", f"chunkprocessing/{isolated_feature(name)}"])
        return flags

    flags = [] if name in ("shipping", "image_trial") else ["--no-default-features"]
    flags.extend(["--features", "fft"])
    if name == "image_trial":
        flags.extend(["--features", "chunkprocessing/x86-image-trials"])
    return flags


def build(name, triple, artifacts=None):
    tuning = {
        "portable": [],
        "shipping": [],
        "image_trial": [],
        **{key: [] for key in CANDIDATES},
        "native": ["-Ctarget-cpu=native"],
        "avx2": ["-Ctarget-feature=+avx2,-fma"],
        "avx2_fma": ["-Ctarget-feature=+avx2,+fma"],
    }[name]
    flags = cargo_flags(name, isolated=artifacts is not None)
    env = dict(
        os.environ,
        CARGO_PROFILE_RELEASE_STRIP="none",
        CARGO_ENCODED_RUSTFLAGS="\x1f".join(tuning),
    )
    target = TARGET / name
    cmd = [
        "cargo",
        "build",
        "--manifest-path",
        "benchmarks/Cargo.toml",
        "--release",
        "--bin",
        "cp-cpu",
        "--locked",
        *flags,
        "--target",
        triple,
        "--target-dir",
        str(target),
    ]
    if artifacts is None:
        subprocess.run(cmd, cwd=ROOT, env=env, check=True)
    else:
        data = subprocess.check_output(
            [*cmd, "--message-format=json-render-diagnostics"],
            cwd=ROOT,
            env=env,
            text=True,
        )
        artifacts[name] = [json.loads(line) for line in data.splitlines()]
    exe = target / triple / "release" / ("cp-cpu.exe" if os.name == "nt" else "cp-cpu")
    features = {}
    for line in command(exe, "--features").splitlines():
        key, enabled, detected = line.split()
        features[key] = {"compiled": enabled == "true", "detected": detected == "true"}
    return exe, {
        "flags": tuning,
        "cargo_flags": flags,
        "binary_sha256": hashlib.sha256(exe.read_bytes()).hexdigest(),
        "features": features,
        "cfg": command(
            "rustc", "--print", "cfg", "--target", triple, *tuning
        ).splitlines(),
    }


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def now():
    return dt.datetime.now(dt.timezone.utc)  # noqa: UP017 - support Python 3.10


def stored_path(label, info, stamp):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9-]*", label):
        raise ValueError("Use a short CPU label with letters, digits and hyphens")
    if not info["revision"]:
        raise ValueError(
            "--store requires a Git checkout with a commit. Use --out elsewhere."
        )
    system = "macos" if info["os"] == "Darwin" else info["os"].lower()
    name = f"{system}-{label.lower()}-{info['revision'][:7]}"
    return ROOT / "benchmarks/results/cpu" / name / stamp


def sharing_instructions(out, info):
    path = out.relative_to(ROOT).as_posix()
    print(f"Verified files in {path}")
    if not info["branch"] or not info["revision"]:
        print("No checked-out branch. Saved results locally.")
    elif info["dirty"] is not False:
        print(
            "Source changes or unknown Git status. Repeat on a clean checkout before sharing."
        )
    else:
        print("Optional commands from the repository root after reviewing host.json:")
        print("git status --short --branch")
        if out.parent == TARGET / "results":
            model = re.search(
                r"\b(i[3579]-\d+[a-z]*|M\d+)\b", info.get("model") or "", re.IGNORECASE
            )
            label = (
                model.group()
                if model
                else ("arm64" if info["arch"] == "arm64" else "intel")
            )
            out = stored_path(label, info, out.name)
            names = ["host.json", "raw.csv", "summary.csv"]
            if "placement" in info and not info["quick"]:
                names.append("by-order.csv")
            if "fixed" in info:
                names.extend(["fixed-raw.csv", "fixed-summary.csv"])
            files = " ".join(f"{path}/{name}" for name in names)
            path = out.relative_to(ROOT).as_posix()
            print(f"mkdir -p {path}")
            print(f"cp -n {files} {path}/")
        print(f"git add -- {path}")
        print(f"git diff --cached --stat -- {path}")
        print(
            f'git commit --only -m "Record CPU probe for {out.parent.name}" -- {path}'
        )
        print("git push origin HEAD")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    destination = parser.add_mutually_exclusive_group()
    destination.add_argument("--out", type=Path, help="new results directory")
    destination.add_argument(
        "--store",
        metavar="CPU",
        help="save a timestamped probe in benchmarks/results/cpu",
    )
    parser.add_argument("--fft-only", action="store_true", help="run only FFT cases")
    parser.add_argument(
        "--image-trials",
        action="store_true",
        help="compare x86-64 grouped five-tap FMA and AVX2 maximum",
    )
    parser.add_argument(
        "--isolate-images",
        action="store_true",
        help="compare individual x86 image features in separate processes and shared buffers",
    )
    native_modes = parser.add_mutually_exclusive_group()
    native_modes.add_argument(
        "--axis-placement",
        action="store_true",
        help="repeat native convolution calls with balanced library load orders",
    )
    native_modes.add_argument(
        "--native-bindings",
        action="store_true",
        help="compare binding libraries with identical buffers",
    )
    parser.add_argument(
        "--cpu", type=int, help="Linux CPU for timed isolated or native comparisons"
    )
    parser.add_argument("--quick", action="store_true", help="smoke test only")
    parser.add_argument(
        "--portable-only", action="store_true", help="skip local CPU tuning"
    )
    parser.add_argument(
        "--fma-control",
        action="store_true",
        help="also hold AVX2 fixed and vary FMA on capable x86-64 hosts",
    )
    parser.add_argument(
        "--sweep",
        action="store_true",
        help="add FFT length and batch controls, plus image width and working set sweeps",
    )
    args = parser.parse_args()
    native_run = args.native_bindings or args.axis_placement
    if args.cpu is not None and (
        not (args.isolate_images or native_run) or sys.platform != "linux"
    ):
        parser.error("--cpu requires an isolated or native comparison on Linux")
    if native_run and (
        args.isolate_images
        or args.image_trials
        or args.fft_only
        or args.portable_only
        or args.fma_control
        or args.sweep
    ):
        parser.error("Native comparisons require a standalone run")
    if args.isolate_images and (
        args.image_trials or args.fft_only or args.portable_only or args.fma_control
    ):
        parser.error("--isolate-images is a standalone comparison")
    if args.image_trials and (args.fft_only or args.portable_only):
        parser.error("--image-trials requires images and shipping dispatch")
    if args.portable_only and args.fma_control:
        parser.error("--fma-control requires locally tuned profiles")
    if sys.version_info < (3, 10):  # noqa: UP036 - standalone script outside the package
        parser.error("Use Python 3.10 or later")
    for tool in ("cargo", "rustc"):
        if not shutil.which(tool):
            parser.error(f"Install the stable Rust toolchain and put {tool} on PATH")
    start = now()
    stamp = start.strftime("%Y%m%dT%H%M%S%fZ")
    info = host()
    out = args.out or TARGET / "results" / stamp
    if args.store is not None:
        try:
            out = stored_path(args.store, info, stamp)
        except ValueError as error:
            parser.error(str(error))
    if out.exists():
        parser.error(f"Choose a new directory to preserve existing results in {out}")
    out.mkdir(parents=True, exist_ok=False)
    print(f"Results in {out.resolve()}", flush=True)
    if not info.get("model"):
        print(
            "CPU name unavailable. Include the model when sharing results.",
            file=sys.stderr,
        )
    triple = next(
        s.split()[1] for s in info["rustc"].splitlines() if s.startswith("host:")
    )
    profiles = (
        ["portable"] if args.portable_only else ["portable", "shipping", "native"]
    )
    artifacts = None
    if args.isolate_images:
        import isolate

        info["isolation_baseline"] = "cpu-dispatch,fft without x86-packed-count"
        profiles = list(isolate.PROFILES)
        artifacts = {}
        try:
            isolate.configure(info, args.cpu)
        except ValueError as error:
            parser.error(str(error))
    if args.fma_control:
        profiles.extend(["avx2", "avx2_fma"])
    if args.image_trials:
        profiles.append("image_trial")
    launches, samples = (1, 3) if args.quick else (4, 7)
    info.update(
        start=start.isoformat(),
        triple=triple,
        launches=launches,
        samples=samples,
        sweep=args.sweep,
        fft_only=args.fft_only,
        image_trials=args.image_trials,
        isolate_images=args.isolate_images,
        profiles={},
        runs=[],
    )
    if native_run:
        import native

        try:
            native.run(info, out, args.quick, args.cpu, args.axis_placement)
        except ValueError as error:
            parser.error(str(error))
        if args.store or (args.out is None and info["os"] == "Darwin"):
            sharing_instructions(out, info)
        return
    executables = {}
    for name in profiles:
        executable, profile = (
            build(name, triple, artifacts)
            if args.isolate_images
            else build(name, triple)
        )
        if args.isolate_images and name == "shipping":
            info["isolation_control_only"] = not isolate.supported(profile, triple)
            if info["isolation_control_only"]:
                if not args.quick:
                    parser.error(
                        "--isolate-images requires native x86-64 AVX2, FMA and POPCNT. Use --quick for protocol checks."
                    )
                print("Protocol check only. No x86 performance inference on this host.")
        executables[name], info["profiles"][name] = executable, profile
        if (
            name == "portable"
            and args.image_trials
            and not all(
                profile["features"].get(f, {}).get("detected")
                for f in ("avx", "avx2", "fma", "popcnt")
            )
        ):
            parser.error("--image-trials requires detected AVX, AVX2, FMA and POPCNT")
        if (
            name == "portable"
            and args.fma_control
            and not supports_fma_control(profile["features"])
        ):
            parser.error("--fma-control requires detected AVX, AVX2 and FMA")
        if name.startswith("avx2"):
            features = profile["features"]
            if not features["avx2"]["compiled"] or features["fma"]["compiled"] != (
                name == "avx2_fma"
            ):
                raise RuntimeError(f"Compiler did not honor {name} control")
    if args.isolate_images:
        fixed = isolate.link(artifacts, info)
    if args.image_trials or args.isolate_images:
        from inspect_fma import inspect_binary

        # Inspect the exact executables before timing. A stripped binary or
        # missing disassembler should not prevent a native timing comparison.
        for name in profiles if args.isolate_images else ("shipping", "image_trial"):
            if info.get("isolation_control_only"):
                break
            profile = info["profiles"][name]
            try:
                loops = inspect_binary(executables[name], profile["binary_sha256"])
            except (OSError, ValueError, subprocess.CalledProcessError) as error:
                profile["axis_inspection_error"] = str(error)
                print(f"{name} axis inspection inconclusive. {error}", file=sys.stderr)
            else:
                profile["axis_pixels_per_iteration"] = loops
                print(
                    f"{name} pixels per iteration, three taps {loops[3]}, five taps {loops[5]}"
                )

        # Exercise tails and invalid buffers on the actual dispatch target.
        tests = [
            "cargo",
            "test",
            "--release",
            "--locked",
            "-p",
            "chunkprocessing",
            "--features",
            "fft,x86-image-trials",
            "--target",
            triple,
            "--lib",
        ]
        for suite in (
            "axis",
            "cpu_operators",
            "binary_images",
            "fft",
            "window_allocations",
        ):
            tests.extend(["--test", suite])
        info["trial_tests"] = tests
        subprocess.run(
            tests,
            cwd=ROOT,
            check=True,
            env=dict(
                os.environ,
                CARGO_ENCODED_RUSTFLAGS="",
                CARGO_PROFILE_RELEASE_STRIP="none",
            ),
        )
    if args.isolate_images:
        isolate.pin(info)
    rows = []
    for i in range(1, launches + 1):
        # Mirror every pair and vary the middle position between pairs.
        offset = ((i - 1) // 2) % len(profiles)
        order = profiles[offset:] + profiles[:offset]
        sequence = order if i % 2 else reversed(order)
        if args.isolate_images:
            sequence = isolate.order(i)
        for name in sequence:
            print(f"Running {name} {i}/{launches}", flush=True)
            run = {"profile": name, "launch": i, "start": now().isoformat()}
            cmd = [executables[name]]
            if args.fft_only:
                cmd.append("--fft-only")
            if args.image_trials:
                cmd.append("--image-trials")
            if args.quick:
                cmd.append("--quick")
            if args.sweep:
                cmd.append("--sweep")
            data = subprocess.check_output(cmd, cwd=ROOT, text=True)
            run["end"] = now().isoformat()
            info["runs"].append(run)
            for record in csv.DictReader(io.StringIO(data)):
                row = {"profile": name, "launch": i}
                for key, val in record.items():
                    if key == "relative_l2":
                        row[key] = float(val) if val else None
                        continue
                    row[key] = (
                        val if key in ("case", "phase", "fingerprint") else int(val)
                    )
                rows.append(row)
    if args.isolate_images:
        # Retain independent observations if a shared-buffer check fails.
        write_rows(out / "raw.csv", rows)
        (out / "host.json").write_text(
            json.dumps(info, indent=2) + "\n", encoding="utf-8"
        )
        fixed_rows = isolate.run(fixed, info, args.quick)
        write_rows(out / "fixed-raw.csv", fixed_rows)
    info["end"] = now().isoformat()
    (out / "host.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    if rows and not args.isolate_images:
        write_rows(out / "raw.csv", rows)
    summary = summarize(rows, launches, samples, profiles)
    actual = {
        tuple(row[k] for k in KEY) for row in summary if row["case"].startswith("fft_")
    }
    expected = fft_cases(args.quick, args.sweep)
    if actual != expected or (args.fft_only and len(summary) != len(expected)):
        raise ValueError(f"Unexpected FFT coverage: {actual ^ expected}")
    if args.image_trials:
        required = {
            (case, 1, h, w)
            for case in ("packed_count", "packed_count4", "packed_threshold_count")
            for h, w in (
                [(32, 257)] if args.quick else [(32, 257), (512, 1024), (2048, 4096)]
            )
        } | {
            (case, 5, h, w)
            for case in ("maximum_dense", "maximum_planes")
            for h, w in ([(32, 257)] if args.quick else [(32, 257), (256, 512)])
        }
        required.update(axis_cases(args.quick, args.sweep))
        missing = required - {tuple(row[k] for k in KEY) for row in summary}
        if missing:
            raise ValueError(f"Missing image comparisons: {missing}")
    if args.isolate_images:
        isolate.finish(
            out,
            summary,
            fixed_rows,
            args.quick,
            args.sweep,
            info["isolation_control_only"],
        )
        if args.store or (args.out is None and info["os"] == "Darwin"):
            sharing_instructions(out, info)
        return
    write_rows(out / "summary.csv", summary)
    print(f"{len(summary)} cases verified. Portable throughput in Mpix/s.")
    for row in summary:
        speed = f"  {row['speedup']:.2f}x native" if "speedup" in row else ""
        if "shipping_speedup" in row:
            speed += f"  {row['shipping_speedup']:.2f}x shipping"
        if "fma_speedup" in row:
            speed += f"  {row['fma_speedup']:.2f}x FMA control"
        if "image_speedup" in row and row["case"] in (
            "axis_fma_f32",
            "axis3_fma_f32",
            "packed_count",
            "packed_threshold_count",
            "maximum_dense",
            "maximum_planes",
        ):
            speed += f"  {row['image_speedup']:.2f}x image trial"
        if row.get("count4_speedup"):
            speed += f"  {row['count4_speedup']:.2f}x four accumulators"
        print(
            f"{row['case']:24} {row['depth']}x{row['height']}x{row['width']}  "
            f"{row['portable_mpix_s']:.1f}{speed}"
        )
    if args.store or (args.out is None and info["os"] == "Darwin"):
        sharing_instructions(out, info)


if __name__ == "__main__":
    main()
