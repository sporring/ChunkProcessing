"""Assemble only complete, verified series. Never substitute for a requested launch."""

import csv
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
L = HERE.parent
AC = L / "ac/raw"
REP = L / "ac-repeat/raw"
TOOLS = {"rust", "dotnet", "python", "scipy", "matlab", "itk"}


def select(args):
    chosen = set(",".join(args or ["rust"]).lower().split(","))
    if "numpy" in chosen:
        chosen.remove("numpy")
        chosen.add("scipy")
    if chosen - TOOLS - {"all"}:
        raise ValueError(f"Choose from {sorted(TOOLS)} or all")
    if "rust" in chosen:
        chosen.update(("python", "dotnet"))
    return TOOLS if "all" in chosen else chosen


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def power_ok(source, mode):
    if (source, mode) != ("AC Power", "0"):
        raise ValueError(
            f"AC power and Low Power Mode off required, got {source}, {mode}"
        )


def primary(row):
    return "scipy" if row["backend"].startswith("numpy") else row["backend"]


def repeat(key):
    return {
        "arrays": "python",
        "planes": "dotnet",
        "itk": "itk",
        "matlab": "matlab",
    }.get(key.removeprefix("mask-").split("-")[0], "rust")


def paired(tools):
    return tools | ({"python"} if "scipy" in tools else set())


def keys(tools):
    return (
        {r["run_id"] for r in read(AC / "runs.csv") if primary(r) in tools},
        {
            r["run"]
            for r in read(REP / "launches.csv")
            if repeat(r["run"]) in paired(tools)
        },
    )


def required(tools):
    return tuple(map(len, keys(tools)))


def join(old, new, selected, *fields):
    def key(r):
        return tuple(r[k] for k in fields)

    expected = Counter(key(r) for r in old if r[fields[0]] in selected)
    got = Counter(map(key, new))
    if got != expected:
        raise ValueError(
            f"Coverage mismatch {fields}, missing {list((expected - got).items())[:5]}, unexpected {list((got - expected).items())[:5]}"
        )
    by_key = {key(r): r for r in new}
    return [by_key.get(key(r), r) for r in old]


def index_claims(tex, out):
    """Anchor to this manuscript. Keep line IDs and short locators, not manuscript text."""
    import re

    tables = {
        "tab:precedents": "literature",
        "fig:borrow": "model",
        "tab:scope": "api",
        "fig:hosts": "api",
        "tab:algorithms": "api",
        "fig:faces": "algorithm",
        "tab:sweeps": "sweeps",
        "fig:throughput": "plot-512 plot-1024",
        "tab:resident": "resident",
        "tab:selection": "selection",
        "tab:cuts": "traversal",
        "tab:large-storage": "storage",
        "tab:paired-costs": "external",
        "tab:external-memory": "external",
        "tab:fft-resident": "resident-fft",
        "tab:additional": "additional",
        "tab:public": "public",
        "tab:scratch": "algorithm",
    }
    # Numerical methods, results, discussion and repeated claims in the abstract/conclusion.
    ranges = [
        (51, "external sweeps storage public"),
        (530, "platform"),
        (545, "sweeps"),
        (550, "resident"),
        (553, "emd"),
        (559, "sweeps"),
        (561, "emd"),
        (564, "resident"),
        (569, "selection"),
        (574, "traversal"),
        (597, "sweeps"),
        (599, "depth"),
        (603, "storage"),
        (615, "external"),
        (618, "additional"),
        (621, "resident-fft"),
        (626, "public"),
        (637, "checks"),
        (707, "sweeps"),
        (730, "resident"),
        (752, "selection"),
        (756, "emd"),
        (780, "traversal"),
        (791, "sweeps"),
        (793, "depth"),
        (812, "storage"),
        (849, "external"),
        (864, "additional"),
        (868, "resident-fft"),
        (903, "public external"),
        (911, "checks"),
        (919, "traversal sweeps selection"),
        (929, "sweeps"),
        (931, "storage"),
        (937, "external storage additional"),
        (943, "platform"),
        (947, "checks resident selection"),
        (949, "sweeps storage"),
        (953, "external public"),
    ]
    lines = tex.read_text().splitlines()
    rows = []
    for i, line in enumerate(lines, 1):
        m = re.search(r"\\label\{((?:fig|tab):[^}]+)\}", line)
        if m:
            label = m[1]
            rows.append({"line": i, "claim": label, "evidence": tables.pop(label)})
        if (
            (i == 51 or 520 <= i <= 953)
            and line[:1].isalpha()
            and "&" not in line
            and not line.startswith(("packed mark", "volume mark", "list mark"))
        ):
            group = next(v for end, v in ranges if i <= end)
            rows.append({"line": i, "claim": line[:60], "evidence": group})
    if tables or "methods" not in lines[519] or "sec:public" not in lines[883]:
        raise ValueError(f"Report structure changed. Review the claim index {tables}")
    write(out / "index.csv", rows)


# The current erosion samples the reflected footprint. Its independent
# shift-oracle bytes were also checked against SciPy minimum_filter.
EROSION = {
    "inputs-256.sha256": "5c3441cfca38311f37cd9bc09654ccb0bae61b5f32491e39785b9508ac5fd478",
    "inputs-512.sha256": "55412fbd20964effb2bbede4f071105ea35e28138071a0c71a7022cb69994318",
}
MATRIX = {"rust", "scipy", "itk", "matlab"}


def excluded_erosions(tools):
    if not MATRIX & tools:
        return set()
    return {
        r["run_id"]
        for r in read(AC / "runs.csv")
        if r["case"] == "erode" and primary(r) not in tools
    }


def validate_primary(out, tools, dest, reference=None):
    old_ids, _ = keys(tools)
    reused = keys(select(["rust"]))[0] if reference else set()
    excluded = excluded_erosions(tools | ({"rust"} if reference else set()))
    fresh = out / "raw"
    provenance = []
    for name, fields in [
        (
            "runs",
            (
                "run_id",
                "backend",
                "study",
                "case",
                "route",
                "z",
                "y",
                "x",
                "q",
                "order",
                "launch",
            ),
        ),
        ("checks", ("run_id", "checked_voxels")),
        ("samples", ("run_id", "iteration", "warmup")),
    ]:
        file = name + ".csv"
        old = read(AC / file)
        if reference:
            old = join(old, read(reference / "raw" / file), reused, *fields)
        new = read(fresh / file) if old_ids else []
        rows = join(old, new, old_ids, *fields)
        if name == "runs":
            if len(rows) != 553 or any(
                r["status"] != "ok"
                or r["threads"] != "1"
                or int(r["peak_rss_bytes"]) <= 0
                for r in rows
            ):
                raise ValueError("Invalid run status, memory or worker count")
            if [r["run_id"] for r in new] != [
                r["run_id"] for r in old if r["run_id"] in old_ids
            ]:
                raise ValueError("Primary launch order differs")
            for r in rows:
                if r["run_id"] in excluded:
                    continue
                provenance.append(
                    {
                        "series": "primary",
                        "key": r["run_id"],
                        "tool": primary(r),
                        "origin": "new"
                        if r["run_id"] in old_ids
                        else "rust-reference.zip"
                        if r["run_id"] in reused
                        else "AC v0.1.0",
                    }
                )
        write(dest / file, [r for r in rows if r["run_id"] not in excluded])
    for p in AC.glob("*.sha256"):
        path = p
        if p.name == "fft.sha256":
            if reference:
                path = reference / "raw" / p.name
            if "dotnet" in tools:
                path = fresh / p.name
                if len((fresh / "fft-images.txt").read_text().splitlines()) != 6:
                    raise ValueError("FFT native images incomplete")
        elif tools & MATRIX:
            path = fresh / p.name
            expected = p.read_bytes()
            if p.name in EROSION:
                import re

                expected = re.sub(
                    rb"(?m)^[0-9a-f]{64}  erode$",
                    EROSION[p.name].encode() + b"  erode",
                    expected,
                )
            if path.read_bytes() != expected:
                raise ValueError(f"Input reference differs {p.name}")
        shutil.copyfile(path, dest / p.name)
    source = fresh if "rust" in tools else reference / "raw" if reference else AC
    for name in ["lookup-counts", "traversal", "pivots", "acquisition"]:
        file = name + ".csv"
        actual = read(source / file)
        if name in ("lookup-counts", "traversal"):
            fields = [
                "variant",
                "launch",
                "order",
                "op",
                "width",
                "layout",
                "round",
                "position",
            ]
            if [[r[f] for f in fields] for r in actual] != [
                [r[f] for f in fields] for r in read(AC / file)
            ]:
                raise ValueError(f"Incomplete or reordered {name}")
            if any(int(r.get("ns", 1)) <= 0 for r in actual):
                raise ValueError("Nonpositive traversal time")
        if (
            name == "acquisition"
            and actual[0]["input_sha256"] != read(AC / file)[0]["input_sha256"]
        ):
            raise ValueError("EMD-5880 digest differs")
        shutil.copyfile(source / file, dest / file)
        provenance.append(
            {
                "series": "primary",
                "key": name,
                "tool": "rust",
                "origin": "new"
                if "rust" in tools
                else "rust-reference.zip"
                if reference
                else "AC v0.1.0",
            }
        )
    return provenance


def validate_repeat(out, tools, dest, reference=None):
    _, ids = keys(tools)
    previous = reference / "repeat" if reference else REP
    reused = keys(select(["rust"]))[1] - ids if reference else set()
    fresh = out / "repeat"
    new = read(fresh / "launches.csv") if ids else []
    old = read(REP / "launches.csv")
    if reference:
        old = join(
            old,
            [r for r in read(previous / "launches.csv") if r["run"] not in ids],
            reused,
            "run",
        )
    logs = join(old, new, ids, "run")
    if len(logs) != 42 or [r["run"] for r in new] != [
        r["run"] for r in old if r["run"] in ids
    ]:
        raise ValueError("Repeat coverage or launch order")
    write(dest / "launches.csv", logs)
    power = [r for r in read(REP / "power.csv") if r["run"] not in ids | reused]
    if reference:
        power += [r for r in read(previous / "power.csv") if r["run"] in reused]
    if ids:
        power += read(fresh / "power.csv")
    write(dest / "power.csv", power)
    provenance = []
    for r in logs:
        key = r["run"]
        folder = fresh if key in ids else previous if key in reused else REP
        for file in {key + ".csv", key.removesuffix("-log") + ".csv"}:
            shutil.copyfile(folder / file, dest / file)
        provenance.append(
            {
                "series": "repeat",
                "key": key,
                "tool": repeat(key),
                "origin": "new"
                if key in ids
                else "rust-reference.zip"
                if key in reused
                else "AC repeat v0.1.0",
            }
        )
    for name, needed in [
        ("fixtures.sha256", bool(paired(tools) - {"rust"})),
        ("median-inputs.sha256", "rust" in tools),
    ]:
        src = (fresh if needed else previous) / name
        if sha(src) != sha(REP / name):
            raise ValueError(f"Fixture mismatch {name}")
        shutil.copyfile(src, dest / name)
    images = []
    hashes = []
    for tool, root in [("python", "python/"), ("dotnet", "managed/")]:
        folder = fresh if tool in paired(tools) else previous
        images.extend(
            s
            for s in (folder / "images.txt").read_text().splitlines()
            if s.split()[1].startswith(root)
        )
        hashes.extend(
            s
            for s in (folder / "packages.sha256").read_text().splitlines()
            if s.split()[1].startswith(root)
        )
    (dest / "images.txt").write_text("\n".join(images) + "\n")
    (dest / "packages.sha256").write_text("\n".join(hashes) + "\n")
    return provenance


def render(paper, dest):
    # The manuscript renderer's input checks pin the prior build, its winner,
    # exact number of power polls and plot limits. Validate the new ledger
    # separately. Reuse its numerical formatting and paired ratios verbatim.
    s = (paper / "evidence/generate.py").read_text()
    s = s[: s.index("for entry in")] + s[s.index("def rows(") :]
    s = (
        s[: s.index("repeat = HERE")]
        + "repeat = HERE/'repeat'\n"
        + s[s.index("def repeat_rows(") :]
    )
    s = s[: s.index("images = [")] + s[s.index("assert sum(int") :]
    s = s.replace("    assert r['lowest_rss']=='itk'\n", "")
    s = s.replace("if len(external)==5:", "if external and external[-1][0]!=r['side']:")
    s = s.replace(
        "'numpy-bool':'NumPy','matlab':'MATLAB'",
        "'numpy-bool':'NumPy','numpy-u8':'NumPy (byte)','matlab':'MATLAB','scipy':'SciPy','itk':'ITK'",
    )
    s = s.replace("assert 0 < low <= y <= high < 200", "assert low <= y <= high")
    script = dest / "render.py"
    script.write_text(s)
    subprocess.run([sys.executable, "-B", script], check=True)


def reference_data(out, folder):
    ref = json.loads((out / "run.json").read_text()).get("reference")
    if not ref:
        return None
    source = out / "rust-reference.zip"
    if sha(source) != ref["sha256"]:
        raise ValueError("Reference archive changed")
    with zipfile.ZipFile(source) as z:
        for name in z.namelist():
            path = Path(name)
            if len(path.parts) == 3 and path.parts[1] in ("raw", "repeat"):
                dest = folder / path.parts[1] / path.name
                dest.parent.mkdir(exist_ok=True)
                dest.write_bytes(z.read(name))
    return folder


def assemble(out, tools, root=None):
    if not __debug__:
        raise RuntimeError("Enable assertions")
    root = root or out
    if tools == {"direct"}:
        from direct import assemble as supplemental
        return supplemental(out, root)
    dest = root / "analysis"
    raw = dest / "raw"
    rep = dest / "repeat"
    raw.mkdir(parents=True)
    (rep / "raw").mkdir(parents=True)
    with tempfile.TemporaryDirectory() as work:
        ref = reference_data(out, Path(work))
        provenance = validate_primary(out, tools, raw, ref)
        provenance += validate_repeat(out, tools, rep / "raw", ref)
    write(dest / "provenance.csv", provenance)
    subprocess.run(
        [sys.executable, "-B", L / "release/analyze.py", raw, dest / "summary"],
        check=True,
    )
    for name in ("analyze.py", "verify.py"):
        text = (REP.parent / name).read_text()
        # A future run may have no >=2% outliers. Still emit header-only files.
        text = text.replace(
            '    with (OUT / (name + ".csv")).open',
            """    if not rows and name in ("outliers","launch-outliers"):
        src = "layout" if name=="outliers" else "layout-launches"
        header = (OUT/(src+".csv")).read_text().splitlines()[0]
        (OUT/(name+".csv")).write_text(header+(",list_abs_pct" if src!="layout" else "")+"\\n")
        return
    with (OUT / (name + ".csv")).open""",
        )
        (rep / name).write_text(text)
    for script in ("analyze", "verify"):
        subprocess.run([sys.executable, "-B", rep / (script + ".py")], check=True)
    render(out / "paper", dest)
    actual = {p.name for p in (root / "results").glob("*.tex")}
    expected = {p.name for p in (out / "paper/results").glob("*.tex")}
    # The report adds two external tables through its own postprocessor.
    if actual != expected - {"external-memory.tex", "fft-resident.tex"} or len(actual) != 10:
        raise ValueError("Missing or unexpected tables")
    if not tools:
        # The report now shows development measurements. The original AC
        # replay must still match the ten v0.1.0 fragments byte for byte.
        original = json.loads((HERE / "v010-fragments.json").read_text())
        for name in actual:
            if sha(root / "results" / name) != original[name]:
                raise ValueError(f"Replay differs from v0.1.0: {name}")
    from claims import summarize

    summarize(dest, tools)
    if tools & {"matlab", "scipy", "itk"}:
        from external_summary import summarize_external

        summarize_external(out, tools, dest)
    if "rust" in tools:
        from direct import assemble as supplemental
        supplemental(out, root)


if __name__ == "__main__":
    out = HERE.parents[3]
    meta = json.loads((out / "run.json").read_text())
    if sys.argv[1:] == ["--assemble"]:
        assemble(out, set(meta["tools"]))
        sys.exit(0)
    if meta["status"] not in ("complete", "replay passed"):
        raise ValueError("This archive is incomplete or diagnostic only")
    for line in (out / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        if sha(out / name) != digest:
            raise ValueError(name)
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        assemble(out, set(meta["tools"]), root)
        for directory in ("analysis", "results"):

            def files(p, directory=directory):
                return {
                    f.relative_to(p): sha(f)
                    for f in (p / directory).rglob("*")
                    if f.is_file()
                }

            if files(out) != files(root):
                raise ValueError(f"Regeneration differs: {directory}")
        print("Verified archive, summaries and all manuscript fragments")
