"""Generate isolated traversal controls only in the ignored build directory."""

import csv
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from record import BENCH, ENV, HERE, OUT, RAW, verify_source

VARIANTS = ["release", "per_tap", "binary_search", "recompute", "uncached_shear"]
ROOT = OUT / "controls"
STATS = """pub static LOOKUPS: std::sync::atomic::AtomicUsize=std::sync::atomic::AtomicUsize::new(0);
pub static POSITIONS: std::sync::atomic::AtomicUsize=std::sync::atomic::AtomicUsize::new(0);
"""


def replace(s, old, new):
    if s.count(old) != 1:
        raise ValueError(old)
    return s.replace(old, new)


def generate(name, count):
    # A previous build can have modules that were moved or removed.
    # Give each variant a fresh source tree and keep only its executable.
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        build_variant(Path(tmp), name, count)


def build_variant(build, name, count):
    src = build / "src"
    original = BENCH.parent / "crates/chunkprocessing/src"
    shutil.copytree(original, src)
    # The archived v0.1.0 tree has both operations in geometry.rs.
    split = (original / "resampling/resize.rs").is_file()
    resize = src / ("resampling/resize.rs" if split else "geometry.rs")
    affine = src / "resampling/affine.rs" if split else resize
    window = src / "types/window.rs"
    if not window.is_file():
        window = src / "window.rs"
    w = window.read_text()
    g = resize.read_text()
    driver = (HERE.parent / "controls.rs").read_text()
    # Restrict the original, exact endpoint and affine controls to the two operations.
    driver = (
        driver[: driver.index("    let crop =")]
        + "    let extra=true;\n"
        + driver[driver.index("    // Exact endpoint") :]
    )
    driver = replace(
        driver,
        "    let shape = Shape::new(input).unwrap();",
        '    if name=="nearest" {return;}\n    let shape = Shape::new(input).unwrap();',
    )
    if name == "per_tap":
        # Reuse the production coordinate constructor on rank-generic builds.
        # The manuscript control still instantiates only the 3D specialization.
        point = "point(z,y,x)" if "let point = |z, y, x|" in g else "[z,y,x]"
        g = (
            g[: g.index("    if src.whole_rows()")]
            + f"""
    resize_rows(dst, nearest, position, |z,y| move |x| src.span({point})[0]);
"""
            + g[g.index("    Ok(())", g.index("    if src.whole_rows()")) :]
        )
    if name == "binary_search":
        g0 = w.index("                let idx = if *step == 0")
        w = (
            w[:g0]
            + "                let idx = views.partition_point(|v| v.region().end[*axis] <= p[*axis]);\n"
            + w[w.index("                &views[idx]", g0) :]
        )
    if name == "recompute":
        # Re-evaluate the y,z fractions for each interpolated output rather than
        # reusing the positions used to select the rows. Allow compiler hoisting.
        g = replace(
            g,
            "let xy = |u: &mut R, v: &mut R|",
            """let y = position(1,p[1]);
            let z = position(0,p[0]);
            let xy = |u: &mut R, v: &mut R|""",
        )
    if count:
        with (src / "lib.rs").open("a") as f:
            f.write("\n" + STATS)
        pos = w.index("        match &self.storage", w.index("pub(crate) fn view_at"))
        w = (
            w[:pos]
            + "        crate::LOOKUPS.fetch_add(1,std::sync::atomic::Ordering::Relaxed);\n"
            + w[pos:]
        )
        g = replace(
            g,
            "|axis: usize, i: u64| (i as f64 * spacing[axis]).min((input[axis] - 1) as f64);",
            """|axis: usize, i: u64| {
        crate::POSITIONS.fetch_add(1,std::sync::atomic::Ordering::Relaxed);
        (i as f64 * spacing[axis]).min((input[axis] - 1) as f64)
    };""",
        )
        driver = replace(driver, "0..=12", "0..=0")
        driver = replace(
            driver,
            "let ns = start.elapsed().as_nanos();",
            """let ns = chunkprocessing::LOOKUPS.swap(0,std::sync::atomic::Ordering::Relaxed);
            let coord=chunkprocessing::POSITIONS.swap(0,std::sync::atomic::Ordering::Relaxed);
            let digest=out.iter().fold(0_u64, |s,v| (s^v.to_bits() as u64).wrapping_mul(1099511628211));""",
        )
        driver = driver.replace(
            "{position},{ns}", "{position},{ns},{coord},{digest:016x}"
        ).replace("position,ns", "position,owner_lookups,positions,checksum")
    resize.write_text(g)
    if name == "uncached_shear":
        a = affine.read_text()
        affine.write_text(
            a[: a.index("                    let bounds = owner.region();")]
            + "                    *owner = src.view_at([z,lo[1],lo[2]]);\n"
            + a[a.index("                    // If one of the four XY corners") :]
        )
    window.write_text(w)
    (build / "control.rs").write_text(driver)
    flags = ["rustc", f"@{OUT.resolve()}/deps.args", "--edition=2021", "-C", "opt-level=3", "-A", "unused"]
    subprocess.run(
        flags
        + [
            "--crate-name",
            "chunkprocessing",
            "--crate-type",
            "rlib",
            "src/lib.rs",
            "-o",
            "libcp.rlib",
        ],
        cwd=build,
        check=True,
    )
    subprocess.run(
        flags
        + [
            "--extern",
            "chunkprocessing=libcp.rlib",
            "control.rs",
            "-o",
            ROOT.resolve() / (name + ("-count" if count else "")),
        ],
        cwd=build,
        check=True,
    )


def collect(count):
    table = "lookup-counts" if count else "traversal"
    target = RAW / (table + ".csv")
    with target.open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        for rep in range(1 if count else 5):
            for j, name in enumerate(VARIANTS[rep:] + VARIANTS[:rep]):
                with subprocess.Popen(
                    [ROOT / (name + ("-count" if count else "")), "extra"],
                    env=ENV,
                    text=True,
                    stdout=subprocess.PIPE,
                ) as child:
                    output = child.stdout.read()
                    _, rc, usage = os.wait4(child.pid, 0)
                    child.returncode = os.waitstatus_to_exitcode(rc)
                    if child.returncode:
                        raise RuntimeError(f"control {name} failed: {child.returncode}")
                    rss = usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024)
                header, *rows = list(csv.reader(output.splitlines()))
                if len(rows) != 24 * (1 if count else 13):
                    raise ValueError(name)
                if not rep and not j:
                    writer.writerow(
                        ["variant", "launch", "order", "peak_rss_bytes", *header]
                    )
                for row in rows:
                    writer.writerow([name, rep + 1, j + 1, rss, *row])


if __name__ == "__main__":
    verify_source()
    ROOT.mkdir(exist_ok=True)
    for action in sys.argv[1:]:
        if action == "build":
            for v in VARIANTS:
                for instrument in (False, True):
                    print("compile", v, instrument, flush=True)
                    generate(v, instrument)
        elif action == "run":
            collect(True)
            collect(False)
