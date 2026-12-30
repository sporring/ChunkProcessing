"""Collect verified, single-worker YX measurements. See README.md."""

import argparse
import collections
import csv
import datetime
import hashlib
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

for key in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS",
):
    os.environ[key] = "1"
os.environ.update(
    DOTNET_TieredCompilation="0",
    DOTNET_CLI_TELEMETRY_OPTOUT="1",
    DOTNET_NOLOGO="1",
    PYTHONDONTWRITEBYTECODE="1",
)
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TOOLS = ("rust", "python", "dotnet", "scipy", "itk", "matlab")
MAIN = ("u16-ramp", "u16-random", "disk", "conv")
EXTRA = tuple(
    op + "-" + name
    for op in ("threshold", "median", "labels")
    for name in ("ramp", "uniform")
)
CASES = MAIN + EXTRA + ("fft",)
median = statistics.median


def fixtures(n):
    y, x = np.indices((n, n))
    ramp = (3 * x + 5 * y) % 256
    rng = np.random.default_rng(20261219)
    u = rng.integers(0, 256, (n, n), dtype=np.uint16)
    a = rng.integers(0, 256, (n, n)).astype("f4")
    mask = (((x // 8 + y // 8) % 2) ^ (rng.random((n, n)) < 0.01)).astype("u1")

    def windows(b, r):
        return np.lib.stride_tricks.sliding_window_view(np.pad(b, r), (2 * r + 1,) * 2)

    disk = windows(mask, 1)[..., np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], bool)].max(
        -1
    )
    result = {
        "u16-ramp": (ramp.astype("u2"), ramp >= 128),
        "u16-random": (u, u >= 128),
        "disk": (mask, disk),
        "conv": (a, (windows(a, 1).sum((-2, -1)) + 5 * a) / 32),
    }
    for name, b, level in (
        ("ramp", ramp.astype("f4"), 127),
        (
            "uniform",
            np.random.default_rng(42).uniform(-1, 1, (n, n)).astype("f4"),
            0.125,
        ),
    ):
        b[[0, -1], :] = 0
        b[:, [0, -1]] = 0
        m = b > level
        result["threshold-" + name] = b, m
        result["labels-" + name] = m.astype("u1"), None
        result["median-" + name] = (
            b,
            np.sort(windows(b, 2).reshape(n, n, 25), axis=-1)[:, :, 12].copy(),
        )
    a = ((71 * y + 137 * x) % 503).astype("f4") / 503 - np.float32(0.5)
    result["fft"] = a, np.fft.fft2(a.astype("f8"))
    return result


def partition(mask, labels):
    """Flood each 4-connected component once, requiring exactly one unused ID."""
    if not (
        np.isfinite(labels).all()
        and (labels <= mask.size).all()
        and (labels >= 0).all()
        and np.array_equal(labels, labels.astype("uint32"))
        and np.array_equal(labels > 0, mask)
    ):
        raise ValueError("background, label or foreground mismatch")
    left = np.pad(mask.astype(bool), 1)
    ids = set()
    for i, j in zip(*np.nonzero(mask)):
        if not left[i + 1, j + 1]:
            continue
        label = labels[i, j]
        if label in ids:
            raise ValueError("merged objects")
        ids.add(label)
        stack = [(int(i) + 1, int(j) + 1)]
        left[i + 1, j + 1] = False
        while stack:
            y, x = stack.pop()
            if labels[y - 1, x - 1] != label:
                raise ValueError("split object")
            for v, u in ((y, x - 1), (y, x + 1), (y - 1, x), (y + 1, x)):
                if left[v, u]:
                    stack.append((v, u))
                    left[v, u] = False
    return len(ids)


def relative(expected, actual):
    err = float(np.linalg.norm(expected - actual) / np.linalg.norm(expected))
    if not err < 2e-5:
        raise ValueError(f"relative L2 {err}")
    return err


def summarize(launches):
    m = list(map(median, launches))
    return median(m), min(m), max(m)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stamp():
    return datetime.datetime.now(datetime.UTC).isoformat()


def visits(case):
    case = case.removesuffix("-byte")
    return (3, 10) if case in MAIN else (1, 4) if case.startswith("fft") else (1, 7)


def verify(tool, case, path, fixture):
    a, b = fixture
    n = len(a)
    if not (path / "input").read_bytes() == a.tobytes():
        raise ValueError("fixture changed")
    result = path / "output"
    checks = {"input_sha256": sha(path / "input"), "output_sha256": sha(result)}
    if case.startswith("fft"):
        observed = np.fromfile(result, "<c8").reshape(n, -1)
        if tool != "matlab":
            b = b[:, : n // 2 + 1]
        if b.shape != observed.shape:
            raise ValueError("spectrum layout")
        checks["spectrum_l2"] = relative(b, observed)
        checks["inverse_l2"] = [
            relative(
                a.astype("f8"), np.fromfile(path / f"back{i}", "<f4").reshape(n, n)
            )
            for i in range(1, 5)
        ]
    elif case.startswith("labels"):
        dtype = {"matlab": "<f8", "scipy": "<i4", "itk": "<i4", "python": "<i4"}.get(
            tool, "<u4"
        )
        checks["components"] = partition(a, np.fromfile(result, dtype).reshape(n, n))
    elif result.read_bytes() != b.tobytes():
        raise ValueError(f"{case} output differs from oracle")
    times = np.loadtxt(path / "times", ndmin=2)
    if times.shape != (visits(case)[1], 2 if case.startswith("fft") else 1) or not (
        np.isfinite(times).all() and (times > 0).all()
    ):
        raise ValueError(f"invalid measurements {times}")
    return checks, times.astype("int64").tolist()


def output(*cmd):
    return subprocess.check_output(
        cmd, cwd=ROOT, text=True, stderr=subprocess.STDOUT
    ).strip()


def log(path, **fields):
    with path.open("a", encoding="utf-8") as f:
        print(json.dumps(dict(utc=stamp(), **fields), default=str), file=f)


def power(folder, stage):
    if sys.platform == "darwin":
        status = output("pmset", "-g", "batt")
        custom = output("pmset", "-g", "custom")
        # Older Intel machines can omit this key from the entire pmset report.
        unreported = (
            platform.machine() == "x86_64"
            and "lowpowermode" not in custom
            and re.search(r"AC Power:\s+\w+\s+\d", custom) is not None
        )
        off = re.search(r"AC Power:[^:]*?lowpowermode\s+0\b", custom) is not None
        log(
            folder / "power.jsonl",
            stage=stage,
            status=status,
            config=custom,
            low_power="unreported" if unreported else "off" if off else "check failed",
        )
        if "drawing from 'AC Power'" not in status or not (off or unreported):
            raise RuntimeError("Connect AC and turn off Low Power Mode")
    elif os.name == "nt":
        import ctypes

        status = (ctypes.c_ubyte * 12)()
        if not ctypes.windll.kernel32.GetSystemPowerStatus(status):
            raise RuntimeError("Cannot read Windows power status")
        log(folder / "power.jsonl", stage=stage, ac=status[0], saver=status[3])
        if status[0] != 1 or status[3] != 0:
            raise RuntimeError("Connect AC and turn off battery saver")
    else:
        status = {
            p.parent.name: p.read_text().strip()
            for p in Path("/sys/class/power_supply").glob("*/status")
        }
        mains = {
            p.parent.name: p.read_text().strip()
            for p in Path("/sys/class/power_supply").glob("*/online")
        }
        profile = Path("/sys/firmware/acpi/platform_profile")
        profile = profile.read_text().strip() if profile.exists() else "unavailable"
        log(
            folder / "power.jsonl",
            stage=stage,
            status=status,
            mains=mains,
            profile=profile,
        )
        if (
            "Discharging" in status.values()
            or profile == "low-power"
            or (status and "1" not in mains.values())
        ):
            raise RuntimeError("Check mains supply and power profile")


def rss_windows(child):
    import ctypes as c
    from ctypes import wintypes as w

    class Counters(c.Structure):
        _fields_ = [
            ("size", w.DWORD),
            ("faults", w.DWORD),
            ("peak", c.c_size_t),
            ("rest", c.c_size_t * 7),
        ]

    data = Counters()
    data.size = c.sizeof(data)
    if not c.windll.psapi.GetProcessMemoryInfo(
        w.HANDLE(int(child._handle)), c.byref(data), data.size
    ):
        raise c.WinError()
    return data.peak


def live_peak(child, log_file):
    """Read the Windows Rust process peak after the last check, before exit."""
    for line in child.stdout:
        if line.strip() == b"ready-for-rss":
            peak = rss_windows(child)
            child.stdin.close()
            if not peak:
                raise RuntimeError("Missing Windows peak working set")
            return peak
        log_file.write(line.decode("utf-8", errors="replace").rstrip("\r\n") + "\n")
    raise RuntimeError(f"Rust driver exited before the RSS check. See {log_file.name}")


def launch(folder, cmd, cwd, key):
    power(folder, key + " start")
    cmd = list(map(str, cmd))
    live = os.name == "nt" and Path(cmd[0]).name == "cp-planar.exe"
    if live:
        cmd.append("--wait-for-rss")
    log(folder / "commands.jsonl", key=key, command=cmd, cwd=cwd)
    path = folder / "logs" / (key + ".txt")
    with (
        path.open("w") as f,
        subprocess.Popen(
            cmd,
            cwd=cwd,
            stdin=subprocess.PIPE if live else None,
            stdout=subprocess.PIPE if live else f,
            stderr=subprocess.STDOUT,
        ) as p,
    ):
        if live:
            peak = live_peak(p, f)
            p.wait()
        elif os.name == "nt":
            p.wait()
            peak = rss_windows(p)
        else:
            _, rc, usage = os.wait4(p.pid, 0)
            p.returncode = os.waitstatus_to_exitcode(rc)
            peak = usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    log(folder / "processes.jsonl", key=key, exit_code=p.returncode, peak_bytes=peak)
    power(folder, key + " end")
    if p.returncode:
        raise RuntimeError(
            f"{key} failed ({p.returncode}), see {path}\n"
            + path.read_text(errors="replace")[-800:]
        )
    return peak, path


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def build(folder, tools):
    import importlib.metadata

    commands = {}
    cache = ROOT / "target" / "planar-build"
    cache.mkdir(parents=True, exist_ok=True)
    suffix = ".exe" if os.name == "nt" else ""

    def compile_cmd(*cmd):
        cmd = list(map(str, cmd))
        log(folder / "commands.jsonl", key="build", command=cmd, cwd=ROOT)
        with (folder / "build.log").open("a") as f:
            r = subprocess.run(
                cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, check=False
            )
        if r.returncode:
            raise RuntimeError(f"Failed {cmd}, see {folder / 'build.log'}")

    versions = {"python": sys.version, "numpy": np.__version__}
    artifacts = []
    if tools & {"rust", "dotnet", "python"}:
        versions.update(rustc=output("rustc", "-vV"), cargo=output("cargo", "-V"))
    if "rust" in tools:
        compile_cmd(
            "cargo",
            "build",
            "--manifest-path",
            "benchmarks/Cargo.toml",
            "--release",
            "--locked",
            "--bin",
            "cp-planar",
            "--features",
            "fft",
        )
        exe = ROOT / "benchmarks" / "target" / "release" / ("cp-planar" + suffix)
        commands["rust"] = [exe]
        artifacts.append(exe)
    if tools & {"dotnet", "python"}:
        compile_cmd(
            "cargo", "build", "--locked", "--release", "-p", "chunkprocessing-ffi"
        )
        name = {
            "win32": "chunkprocessing_ffi.dll",
            "darwin": "libchunkprocessing_ffi.dylib",
        }.get(sys.platform, "libchunkprocessing_ffi.so")
        lib = ROOT / "target" / "release" / name
        artifacts.append(lib)
        os.environ["CHUNKPROCESSING_LIB"] = str(lib)
    if "dotnet" in tools:
        versions["dotnet"] = output("dotnet", "--info")
        compile_cmd(
            "dotnet",
            "build",
            HERE / "Plane.csproj",
            "-c",
            "Release",
            "--artifacts-path",
            cache / "net",
            "-p:NuGetAudit=false",
            "-p:UseSharedCompilation=false",
        )
        app = cache / "net/bin/Plane/release"
        shutil.copyfile(lib, app / name)
        commands["dotnet"] = ["dotnet", app / "Plane.dll"]
        artifacts.extend([app / "Plane.dll", app / name, app / "ChunkProcessing.dll"])
    if "itk" in tools:
        versions["cmake"] = output("cmake", "--version")
        compile_cmd(
            "cmake", "-S", HERE, "-B", cache / "itk", "-DCMAKE_BUILD_TYPE=Release"
        )
        compile_cmd("cmake", "--build", cache / "itk", "--config", "Release")
        paths = [cache / "itk" / p / ("plane-itk" + suffix) for p in ("Release", "")]
        exe = next(p for p in paths if p.is_file())
        commands["itk"] = [exe]
        artifacts.append(exe)
        shutil.copyfile(cache / "itk/CMakeCache.txt", folder / "CMakeCache.txt")
    if "matlab" in tools:
        matlab = (
            os.getenv("MATLAB")
            or shutil.which("matlab")
            or "/Applications/MATLAB_R2026b.app/bin/matlab"
        )
        if not Path(matlab).is_file():
            raise RuntimeError(
                "Set MATLAB to the executable. Image Processing Toolbox is required."
            )
        commands["matlab"] = [matlab, "-singleCompThread", "-batch"]
    if "scipy" in tools:
        versions["scipy"] = importlib.metadata.version("scipy")
    for tool in tools & {"python", "scipy"}:
        commands[tool] = [sys.executable, "-B", HERE / "arrays.py", tool]
    if "python" in tools:
        artifacts.extend(
            ROOT / "bindings/python" / p for p in ("chunkprocessing.py", "_native.py")
        )
    hashes = {str(p.resolve()): sha(p) for p in artifacts}
    (folder / "build.json").write_text(
        json.dumps({"versions": versions, "sha256": hashes}, indent=2)
    )
    return commands, hashes


def matlab_cmd(cmd, root, n, cases):
    quote = lambda p: str(p).replace("'", "''")
    return cmd + [
        f"addpath('{quote(HERE)}');plane_matlab('{quote(root)}',{n},'{','.join(cases)}')"
    ]


def matrix(folder, work, tools, commands, hashes, args):
    for n in [32] if args.smoke else [128, 256, 512]:
        samples = fixtures(n)
        cases = list(EXTRA if n == 128 else CASES)
        for rep in range(1 if args.smoke else 5 if n == 256 else 3):
            selected = [t for t in TOOLS if t in tools]
            for tool in selected[rep:] + selected[:rep]:
                active = cases[:]
                if rep >= 3:
                    active = (
                        list(MAIN)
                        if tool == "rust"
                        else list(MAIN[:2])
                        if tool in ("scipy", "itk")
                        else []
                    )
                if not active:
                    continue
                if tool == "rust" and "fft" in active:
                    active.append("fft-prepared")
                if tool == "scipy":
                    active.extend([c + "-byte" for c in active if c.startswith("u16")])
                print(stamp(), tool, n, "launch", rep + 1, flush=True)

                def original(c):
                    return c.removesuffix("-byte").removesuffix("-prepared")

                grouped = tool == "matlab" and not args.isolated_matlab
                for batch in [active] if grouped else [[c] for c in active]:
                    key = f"{tool}-{n}-{rep}-" + ("group" if grouped else batch[0])
                    with tempfile.TemporaryDirectory(dir=work) as base:
                        root = Path(base)
                        for case in batch:
                            path = root / case
                            path.mkdir()
                            samples[original(case)][0].tofile(path / "input")
                        if tool == "matlab":
                            cmd = matlab_cmd(commands[tool], root, n, batch)
                            cwd = root
                        else:
                            cmd = commands[tool] + [batch[0], n]
                            cwd = root / batch[0]
                        peak, report = launch(folder, cmd, cwd, key)
                        if tool in ("python", "dotnet"):
                            lines = report.read_text(errors="replace").splitlines()
                            native = Path(
                                next(s[7:] for s in lines if s.startswith("native "))
                            ).resolve()
                            if hashes.get(str(native)) != sha(native) or sha(
                                native
                            ) != sha(Path(os.environ["CHUNKPROCESSING_LIB"])):
                                raise ValueError(f"{key} unexpected library {native}")
                            if tool == "python":
                                wrapper = ROOT / "bindings/python/chunkprocessing.py"
                                if not any(
                                    s.startswith(f"wrapper {wrapper} ") for s in lines
                                ):
                                    raise ValueError("unexpected Python module")
                            else:
                                assembly = Path(commands["dotnet"][1]).with_name(
                                    "ChunkProcessing.dll"
                                )
                                if not any(
                                    s.startswith(f"managed {assembly} ") for s in lines
                                ):
                                    raise ValueError("unexpected managed assembly")
                        for case in batch:
                            path = root / case
                            checks, times = verify(
                                tool, case, path, samples[original(case)]
                            )
                            counts = None
                            if tool in ("dotnet", "rust"):
                                counts = list(
                                    map(int, (path / "allocations").read_text().split())
                                )
                                if len(counts) != len(times):
                                    raise ValueError(f"{key} allocation record count")
                            log(
                                folder / "visits.jsonl",
                                tool=tool,
                                side=n,
                                case=case,
                                launch=rep,
                                process=key,
                                scope="group" if grouped else "case",
                                peak_bytes=peak,
                                discard=visits(original(case))[0],
                                times_ns=times,
                                checks=checks,
                                allocations=counts,
                            )


def controls(folder, work, cmd, smoke):
    heights = [35] if smoke else [32, 35, 512, 1024]
    widths = [64] if smoke else [64, 128, 256, 512]
    for rep in range(1 if smoke else 5):
        print(stamp(), "Rust layouts and sweeps", rep + 1, flush=True)
        for w in [64] if smoke else [128, 256]:
            launch(folder, cmd + ["traversal", w], work, f"traversal-{w}-{rep}")
        for w in widths:
            launch(folder, cmd + ["layouts", w], work, f"layouts-{w}-{rep}")
        for h in heights:
            paths = [("dense", h), ("list", h)]
            paths.extend(
                (mode, q)
                for q in (1, 2, 4, 8, 16, 32)
                for mode in ("borrowed", "packed")
            )
            for mode, q in paths[rep:] + paths[:rep]:
                launch(
                    folder,
                    cmd + ["sweep", h, mode, q],
                    work,
                    f"sweep-{h}-{mode}-{q}-{rep}",
                )


def read_json(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def summaries(folder):
    config = json.loads((folder / "host.json").read_text())
    tools = set(config["tools"])
    smoke = config["mode"] == "smoke"
    groups = collections.defaultdict(list)
    sizes = [32] if smoke else [128, 256, 512]
    for row in read_json(folder / "visits.jsonl"):
        groups[row["tool"], row["side"], row["case"]].append(row)
    expected = {
        (tool, n, case)
        for tool in tools
        for n in sizes
        for case in (EXTRA if n == 128 else CASES)
    }
    for t, n, c in list(expected):
        if t == "rust" and c == "fft":
            expected.add((t, n, "fft-prepared"))
        if t == "scipy" and c.startswith("u16"):
            expected.add((t, n, c + "-byte"))
    if expected != groups.keys():
        raise ValueError(f"unmatched groups {expected ^ groups.keys()}")
    report = []
    for (tool, n, case), rows in sorted(groups.items()):
        c = case.removesuffix("-byte")
        extra = n == 256 and (
            (tool == "rust" and c in MAIN)
            or (tool in ("scipy", "itk") and c.startswith("u16"))
        )
        count = 1 if smoke else 5 if extra else 3
        if [r["launch"] for r in rows] != list(range(count)):
            raise ValueError(f"missing launches for {case}")
        warmup, n_visits = visits(case)
        directions = 2 if case.startswith("fft") else 1
        for row in rows:
            if (
                row["discard"] != warmup
                or len(row["times_ns"]) != n_visits
                or any(
                    len(sample) != directions or min(sample) <= 0
                    for sample in row["times_ns"]
                )
            ):
                raise ValueError(f"invalid visit stream for {case}")
        for column, name in enumerate(
            ("forward", "inverse") if c.startswith("fft") else ("call",)
        ):
            runs = [[v[column] for v in r["times_ns"][r["discard"] :]] for r in rows]
            allocations = [
                x
                for r in rows
                if r["allocations"]
                for x in r["allocations"][r["discard"] :]
            ]
            dt, lo, hi = summarize(runs)
            report.append(
                {
                    "side": n,
                    "case": case,
                    "tool": tool,
                    "direction": name,
                    "launches": count,
                    "median_ns": dt,
                    "low_ns": lo,
                    "high_ns": hi,
                    "mpix_s": n * n * 1000 / dt,
                    "peak_rss_mib": median(r["peak_bytes"] for r in rows) / 2**20,
                    "rss_scope": rows[0]["scope"],
                    "max_managed_bytes": max(allocations) if tool == "dotnet" else "",
                    "max_rust_allocations": max(allocations) if tool == "rust" else "",
                }
            )
    write_csv(folder / "matrix.csv", report)
    if "rust" not in tools:
        return
    peaks = {r["key"]: r["peak_bytes"] for r in read_json(folder / "processes.jsonl")}
    count = 1 if smoke else 5
    output = []
    ratios = collections.defaultdict(list)
    for w in [64] if smoke else [64, 128, 256, 512]:
        times = collections.defaultdict(list)
        copies = {}
        for rep in range(count):
            key = f"layouts-{w}-{rep}"
            order = collections.defaultdict(list)
            for fields in csv.reader(
                (folder / "logs" / (key + ".txt")).read_text().splitlines()
            ):
                kind, side, op, route, visit, _j, elapsed, alloc, copy = fields
                label = kind, op, route
                if int(side) != w or int(alloc) or int(visit) != len(order[label]):
                    raise ValueError(f"invalid layout record {fields}")
                order[label].append(int(elapsed))
                copies[label] = int(copy)
            ops = ["threshold", "maximum", "conv"] + (
                ["median16", "median32"] if w < 512 else []
            )
            want = {
                ("resident", op, r)
                for op in ops
                for r in ("dense", "singleton", "list", "borrowed", "packed")
            }
            if w in (128, 512):
                want.update(
                    ("slabs", op, str(k))
                    for op in ops[:3]
                    for k in (1, 2, 4, 8, 16, 32)
                )
            if order.keys() != want:
                raise ValueError("incomplete layout group")
            for label, v in order.items():
                kind, op, route = label
                if len(v) != (11 if kind == "resident" else 13):
                    raise ValueError("incomplete visits")
                base = "dense" if kind == "resident" else "1"
                time_ns = median(v[1:])
                times[label].append(time_ns)
                ratios[w, label].append(time_ns / median(order[kind, op, base][1:]))
        for label, v in sorted(times.items()):
            kind, op, route = label
            output.append(
                {
                    "width": w,
                    "op": op,
                    "study": kind,
                    "route": route,
                    "median_ns": median(v),
                    "low_ns": min(v),
                    "high_ns": max(v),
                    "paired_ratio": median(ratios[w, label]),
                    "copied_bytes": copies[label],
                    "allocations": 0,
                }
            )
    write_csv(folder / "layouts.csv", output)
    traversal = []
    for w in [64] if smoke else [128, 256]:
        layouts = ("1", "2", "8", "32", "uneven", "separate", "shear")
        observations = {name: [] for name in layouts}
        for rep in range(count):
            values = {name: [] for name in layouts}
            path = folder / "logs" / f"traversal-{w}-{rep}.txt"
            for kind, side, name, visit, order, ns in csv.reader(
                path.read_text().splitlines()
            ):
                if (
                    kind != "traversal"
                    or int(side) != w
                    or len(values[name]) != int(visit)
                ):
                    raise ValueError(f"invalid traversal record {path}")
                values[name].append(int(ns))
            for name in layouts:
                if len(values[name]) != 13:
                    raise ValueError(f"incomplete traversal {path}")
                observations[name].append(median(values[name][1:]))
        for name, v in observations.items():
            traversal.append(
                {
                    "width": w,
                    "op": "shear" if name == "shear" else "linear",
                    "layout": "dense" if name == "shear" else name,
                    "median_ns": median(v),
                    "low_ns": min(v),
                    "high_ns": max(v),
                    "allocations": 0,
                }
            )
    write_csv(folder / "traversal.csv", traversal)
    sweeps = []
    for h in [35] if smoke else [32, 35, 512, 1024]:
        digests = set()
        for mode in ("dense", "list", "borrowed", "packed"):
            for q in [h] if mode in ("dense", "list") else [1, 2, 4, 8, 16, 32]:
                values = []
                rss = []
                live = 4 * 512 * ((2 if mode == "packed" else 1) * min(q + 2, h) + q)
                copied = (
                    4
                    * 512
                    * sum(min(h, y + q + 1) - max(y - 1, 0) for y in range(0, h, q))
                    if mode == "packed"
                    else 0
                )
                for rep in range(count):
                    key = f"sweep-{h}-{mode}-{q}-{rep}"
                    rr = list(
                        csv.reader(
                            (folder / "logs" / (key + ".txt")).read_text().splitlines()
                        )
                    )
                    if len(rr) != 5:
                        raise ValueError("incomplete sweep")
                    for i, r in enumerate(rr):
                        if (
                            r[:5] != ["sweep", str(h), mode, str(q), str(i)]
                            or int(r[11])
                            or int(r[8]) != copied
                            or int(r[9]) != live
                            or int(r[10]) < live
                        ):
                            raise ValueError(f"invalid sweep {r}")
                        digests.add(r[12])
                    values.append(
                        [median(int(r[j]) for r in rr[1:4]) for j in (5, 6, 7)]
                    )
                    rss.append(peaks[key])
                total, call, pack = zip(*values)
                sweeps.append(
                    {
                        "height": h,
                        "width": 512,
                        "layout": mode,
                        "group": q,
                        "sweep_ns": median(total),
                        "low_ns": min(total),
                        "high_ns": max(total),
                        "call_ns": median(call),
                        "copy_ns": median(pack),
                        "live_bytes": live,
                        "capacity_bytes": int(rr[0][10]),
                        "copied_bytes": copied,
                        "allocations": 0,
                        "peak_rss_mib": median(rss) / 2**20,
                        "max_rss_mib": max(rss) / 2**20,
                        "mpix_s": 512 * h * 1000 / median(total),
                    }
                )
        if len(digests) != 1:
            raise ValueError(f"checksum differs at height {h}")
    write_csv(folder / "sweeps.csv", sweeps)


def snapshot():
    paths = [
        "Cargo.*",
        "crates/*/Cargo.toml",
        "crates/*/build.rs",
        "crates/*/src/**/*",
        "bindings/python/*.py",
        "bindings/dotnet/*.cs",
        "bindings/dotnet/*.csproj",
        "bindings/dotnet/*.csv",
        "benchmarks/Cargo.*",
        "benchmarks/layout/planar/*",
        "benchmarks/Directory.Build.props",
        "Directory.Build.props",
        "LICENSE",
    ]
    return {
        str(p.relative_to(ROOT).as_posix()): sha(p)
        for pattern in paths
        for p in sorted(ROOT.glob(pattern))
        if p.is_file()
    }


def package(folder):
    paths = sorted(p for p in folder.rglob("*") if p.is_file())
    manifest = folder / "SHA256SUMS"
    manifest.write_text(
        "".join(f"{sha(p)}  {p.relative_to(folder).as_posix()}\n" for p in paths)
    )
    archive = folder.with_suffix(".zip")
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as z:
        for path in paths + [manifest]:
            z.write(path, path.relative_to(folder.parent).as_posix())
    with zipfile.ZipFile(archive) as z:
        if z.testzip():
            raise ValueError("corrupt archive")
    print("Archive", archive, sha(archive), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tool",
        default="rust,python,dotnet",
        help="comma-separated rust,python,dotnet,scipy,itk,matlab or all",
    )
    parser.add_argument(
        "--isolated-matlab",
        action="store_true",
        help="new MATLAB process per operation for isolated RSS",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--smoke",
        action="store_true",
        help="short instrumented correctness trial, excluded from full results",
    )
    mode.add_argument(
        "--prepare",
        action="store_true",
        help="validate fixtures and builds only, no timing",
    )
    mode.add_argument(
        "--verify",
        type=Path,
        help="check extracted archive and replay its summary calculations",
    )
    args = parser.parse_args()
    if args.verify:
        folder = args.verify.resolve()
        for line in (folder / "SHA256SUMS").read_text().splitlines():
            digest, path = line.split("  ", 1)
            if sha(folder / path) != digest:
                raise ValueError(f"checksum mismatch {path}")
        if (folder / "status.txt").read_text().strip() != "complete":
            raise ValueError("not a completed measurement")
        with tempfile.TemporaryDirectory() as tmp:
            replay = Path(tmp) / "replay"
            replay.mkdir()
            for item in ("visits.jsonl", "host.json", "logs", "processes.jsonl"):
                if item == "logs":
                    shutil.copytree(folder / item, replay / item)
                else:
                    shutil.copyfile(folder / item, replay / item)
            summaries(replay)
            for p in replay.glob("*.csv"):
                if p.read_bytes() != (folder / p.name).read_bytes():
                    raise ValueError("changed summary " + p.name)
        print("Verified checksums and summaries", folder)
        return
    tools = set(TOOLS if args.tool == "all" else args.tool.split(","))
    if not tools <= set(TOOLS):
        parser.error(f"unknown tools {tools - set(TOOLS)}")
    if (
        os.getenv("CARGO_TARGET_DIR")
        or os.getenv("RUSTFLAGS")
        or os.getenv("CARGO_ENCODED_RUSTFLAGS")
    ):
        parser.error("Use default Cargo target directory and compiler flags")
    name = "prepare" if args.prepare else "smoke" if args.smoke else "measurement"
    folder = (
        ROOT
        / "target"
        / "planar-study"
        / (datetime.datetime.now(datetime.UTC).strftime("%Y%m%dT%H%M%S%fZ-") + name)
    )
    (folder / "logs").mkdir(parents=True)
    print(folder, flush=True)
    status = "failed"
    try:
        if not args.prepare:
            power(folder, "before build")
        sources = snapshot()
        for source in sources:
            dest = folder / "source" / source
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / source, dest)
        cpu = platform.processor()
        if sys.platform == "darwin":
            try:
                cpu = output("sysctl", "-n", "machdep.cpu.brand_string")
            except subprocess.CalledProcessError:
                if not args.prepare:
                    raise
                cpu = "unavailable during preparation"
        elif sys.platform == "linux":
            info = Path("/proc/cpuinfo").read_text()
            cpu = next(
                (x for x in info.splitlines() if x.startswith("model name")), cpu
            )
        meta = {
            "utc": stamp(),
            "mode": name,
            "tools": sorted(tools),
            "platform": platform.platform(),
            "cpu": cpu,
            "arch": platform.machine(),
            "executable": sys.executable,
            "worker_count": 1,
            "tiered": False,
            "git": output("git", "rev-parse", "HEAD"),
            "dirty": output("git", "status", "--short"),
            "development": True,
            "argv": sys.argv,
            "sources": sources,
        }
        (folder / "host.json").write_text(json.dumps(meta, indent=2))
        commands, hashes = build(folder, tools)
        if args.prepare:
            for n in (32, 128, 256, 512):
                for case, (src, expected) in fixtures(n).items():
                    if expected is None:
                        if not src.any():
                            raise ValueError(case)
                    elif expected.shape != src.shape:
                        raise ValueError(case)
            status = "prepared"
        else:
            with tempfile.TemporaryDirectory(dir=folder) as temp:
                matrix(folder, Path(temp), tools, commands, hashes, args)
                if "rust" in tools:
                    controls(folder, Path(temp), commands["rust"], args.smoke)
            summaries(folder)
            status = "complete"
        if snapshot() != sources or any(sha(Path(p)) != h for p, h in hashes.items()):
            status = "failed"
            raise RuntimeError("sources or binaries changed during the study")
    except BaseException:
        import traceback

        status = "failed"
        (folder / "failure.txt").write_text(traceback.format_exc())
        raise
    finally:
        (folder / "status.txt").write_text(status + "\n")
        package(folder)


if __name__ == "__main__":
    main()
