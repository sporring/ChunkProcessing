"""One child at a time. Raw tables are append-only and can be resumed."""

import csv
import hashlib
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH = HERE.parents[1]
OUT = HERE.parent / "build" / "release"
RAW = Path(os.environ.get("CP_RAW", OUT / "repeat")).resolve()
REV = "a2dbb1c6d888d6dc5ef4b95ac967d90e5d98e9f7"
ENV = dict(
    os.environ,
    **{
        k: "1"
        for k in (
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS",
        )
    },
)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_source():
    repo = BENCH.parent
    rev = subprocess.check_output(
        ["git", "rev-parse", "v0.1.0^{}"], cwd=repo, text=True
    ).strip()
    if rev != REV:
        raise ValueError(rev)
    subprocess.run(
        [
            "git",
            "diff",
            "--exit-code",
            REV,
            "--",
            "crates",
            "bindings",
            "Cargo.lock",
            "Cargo.toml",
            "benchmarks/main.rs",
            "benchmarks/convolution.rs",
            "benchmarks/arrays.py",
            "benchmarks/cp_matlab.m",
            "benchmarks/run.py",
            "benchmarks/itk.cxx",
            "benchmarks/fft/Program.cs",
        ],
        cwd=repo,
        check=True,
    )
    RAW.mkdir(exist_ok=True, parents=True)


def paging():
    if sys.platform != "darwin":
        return {}
    raw = subprocess.check_output(["vm_stat"], text=True)
    return {
        k: int(v.strip().rstrip("."))
        for k, v in (l.split(":") for l in raw.splitlines() if ":" in l)
        if k in ("Swapins", "Swapouts", "Pageouts")
    }


def append(table, row):
    p = RAW / (table + ".csv")
    new = not p.exists()
    if not new:
        with p.open() as f:
            if next(csv.reader(f)) != list(row):
                raise ValueError(f"Schema changed for {table}")
    with p.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
        if new:
            w.writeheader()
        w.writerow(row)


def rotated(items, i):
    k = (i // 2) % len(items)
    seq = items[k:] + items[:k]
    return seq[::-1] if i % 2 else seq


def launch(study, case, backend, route, n, z, q, rep, order, cmd, check, **options):
    key = f"{study}-{n}-{z}-{case}-{backend}-{route}-{q}-{rep + 1}"
    runs = RAW / "runs.csv"
    attempt = 1
    if runs.exists():
        with runs.open() as f:
            for row in csv.DictReader(f):
                if row["run_id"].rsplit(".", 1)[0] == key:
                    if row["status"] == "ok":
                        return
                    attempt += 1
    key += f".{attempt}"
    print(datetime.now(timezone.utc).isoformat(timespec="seconds"), key, flush=True)
    before = paging()
    load = os.getloadavg()[0]
    start = time.monotonic()
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    after = before
    rss = ""
    status = "failed"
    log = OUT / (key + ".log")
    try:
        with (
            log.open("w") as stream,
            subprocess.Popen(
                cmd, cwd=BENCH, env=ENV, stdout=stream, stderr=subprocess.STDOUT
            ) as p,
        ):
            _, rc, usage = os.wait4(p.pid, 0)
            p.returncode = os.waitstatus_to_exitcode(rc)
            rss = usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024)
        wall = round(1000 * (time.monotonic() - start), 3)
        after = paging()
        if p.returncode:
            raise RuntimeError(f"exit {p.returncode}")
        samples, verification = check(log.read_text(), **options)
        for i, sample in enumerate(samples):
            data = {
                "iteration": i + 1,
                "warmup": "",
                "sweep_ms": "",
                "call_ms": "",
                "pack_ms": "",
                "calls": "",
                "live_pixel_bytes": "",
                "capacity_bytes": "",
                "scratch_bytes": "",
                "copied_bytes": "",
                "checksum": "",
                "inverse_ms": "",
                "managed_bytes": "",
                "table_bytes": "",
            }
            data.update(sample)
            append("samples", dict(run_id=key, **data))
        ref, comparison, count, digest, notes = verification
        append(
            "checks",
            {
                "run_id": key,
                "reference": ref,
                "comparison": comparison,
                "checked_voxels": count,
                "output_digest": digest,
                "passed": 1,
                "notes": notes,
            },
        )
        status = "ok"
    except Exception as e:  # noqa: BLE001 - record failures and continue the independent launches.
        print(key, str(e), log.read_text()[-500:], flush=True)
        append(
            "failures", {"run_id": key, "error": str(e), "tail": log.read_text()[-500:]}
        )
    finally:
        append(
            "runs",
            dict(
                run_id=key,
                study=study,
                host=os.environ.get("CP_HOST", f"{sys.platform}-{os.uname().machine}"),
                build=REV,
                backend=backend,
                case=case,
                route=route,
                z=z,
                y=n,
                x=n,
                q=q,
                launch=rep + 1,
                order=order + 1,
                threads=1,
                peak_rss_bytes=rss,
                status=status,
                start_utc=stamp,
                wall_ms=locals().get("wall", ""),
                load1=round(load, 2),
                **{k: after[k] - v for k, v in before.items()},
            ),
        )
