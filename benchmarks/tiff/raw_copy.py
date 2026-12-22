"""Isolate publication and strip costs in the StackProcessing TIFF copy probe.

Only builds disposable libraries in temporary storage. The direct-write
control exposes incomplete files and must never be installed as a backend.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import tifffile

ROOT = Path(__file__).resolve().parents[2]
TIFF = ROOT / "tiff"
LIB = (
    "libchunkprocessing_tiff.dylib"
    if sys.platform == "darwin"
    else "libchunkprocessing_tiff.so"
)
COUNT = 64
PHASES = ["open", "page", "ifd", "flush_position", "close", "install", "unlink"]


def instrument(directory):
    """Time one-page writes in a throwaway build. Fail on source drift."""
    directory.mkdir()
    manifest = (TIFF / "Cargo.toml").read_text()
    manifest = (
        manifest[: manifest.index("[[example]]")]
        + manifest[manifest.index("[dev-dependencies]") :]
    )
    manifest = manifest.replace(
        "../../geotiff-rust", (ROOT.parent / "geotiff-rust").as_posix()
    )
    (directory / "Cargo.toml").write_text(manifest)
    shutil.copyfile(TIFF / "Cargo.lock", directory / "Cargo.lock")
    src = directory / "src"
    src.mkdir()
    for module in ("lib.rs", "ffi.rs"):
        shutil.copyfile(TIFF / "src" / module, src / module)
    s = (TIFF / "src/writer.rs").read_text()

    def edit(old, new):
        nonlocal s
        if s.count(old) != 1:
            raise RuntimeError(f"Check instrumentation for {old}")
        s = s.replace(old, new)

    edit(
        "    stage: Option<Stage>,",
        "    rename: bool, clock: [std::time::Instant; 2],\n    stage: Option<Stage>,",
    )
    edit(
        "let variant = match options.variant {",
        """
        let start = std::time::Instant::now();
        let mode = std::env::var("CP_RAW_TRIAL").unwrap();
        let direct = direct || mode.starts_with("direct");
        if mode.ends_with("-one") { options.rows = u32::MAX; }
        let variant = match options.variant {""",
    )
    edit(
        "inner: Some(inner),",
        'inner: Some(inner), rename: mode.starts_with("rename"), clock: [start, std::time::Instant::now()],',
    )
    edit(
        "let mut file = w.finish()?;",
        """
        let [a,b] = self.clock;
        let c = std::time::Instant::now();
        let mut file = w.finish()?;
        let d = std::time::Instant::now();""",
    )
    edit(
        """drop(file);
        if let Some(stage) = &mut self.stage {
            fs::hard_link(&stage.tmp, &stage.target)?;
            stage.remove()?;
        }""",
        """
        let e = std::time::Instant::now();
        drop(file);
        let f = std::time::Instant::now();
        let g;
        if let Some(stage) = &mut self.stage {
          if self.rename {
            #[cfg(target_os = "macos")]
            {
                use std::ffi::{CString, c_char};
                use std::os::unix::ffi::OsStrExt;
                unsafe extern "C" {
                    fn renamex_np(src: *const c_char, dst: *const c_char, flags: u32) -> i32;
                }
                // Darwin sys/stdio.h. Never use a clobbering rename.
                const RENAME_EXCL: u32 = 4;
                let src = CString::new(stage.tmp.as_os_str().as_bytes()).unwrap();
                let dst = CString::new(stage.target.as_os_str().as_bytes()).unwrap();
                // SAFETY: both NUL-terminated paths live through the synchronous call.
                if unsafe { renamex_np(src.as_ptr(), dst.as_ptr(), RENAME_EXCL) } != 0 {
                    return Err(io::Error::last_os_error().into());
                }
            }
            #[cfg(not(target_os = "macos"))]
            unreachable!();
          } else { fs::hard_link(&stage.tmp, &stage.target)?; }
          g = std::time::Instant::now();
          if self.rename { stage.tmp.clear(); } else { stage.remove()?; }
        } else {
          g = f;
        }
        let h = std::time::Instant::now();
        static SUM: std::sync::Mutex<([u64;7], usize)> = std::sync::Mutex::new(([0;7],0));
        let mut sum = SUM.lock().unwrap();
        for (total, times) in sum.0.iter_mut().zip([a,b,c,d,e,f,g,h].windows(2)) {
            *total += times[1].duration_since(times[0]).as_nanos() as u64;
        }
        sum.1 += 1;
        if sum.1 == 64 {
            eprintln!("PHASES {:?}", sum.0);
            *sum = ([0;7],0);
        }""",
    )
    (src / "writer.rs").write_text(s)


def build(directory, target):
    subprocess.run(
        [
            "cargo",
            "build",
            "--release",
            "--locked",
            "--manifest-path",
            directory / "Cargo.toml",
            "--target-dir",
            target,
        ],
        check=True,
    )
    return target / "release" / LIB


def run(args, work):
    bench = work / "bench"
    bench.mkdir()
    for path in args.probe.parent.iterdir():
        if path.suffix in (".dll", ".json", ".so", ".dylib"):
            shutil.copyfile(path, bench / path.name)
    stock = build(TIFF, args.target)
    shutil.copyfile(stock, work / "stock")
    instrument(work / "diagnostic")
    test = build(work / "diagnostic", args.target / "diagnostic")
    if sys.platform == "darwin":
        # Exercise round trips, abort and a competing creator before timing.
        tests = work / "diagnostic" / "tests"
        tests.mkdir()
        shutil.copyfile(TIFF / "tests/roundtrip.rs", tests / "roundtrip.rs")
        (work / "tests/fixtures").mkdir(parents=True)
        shutil.copyfile(
            ROOT / "tests/fixtures/tiff-u16.txt", work / "tests/fixtures/tiff-u16.txt"
        )
        subprocess.run(
            [
                "cargo",
                "test",
                "--release",
                "--locked",
                "--test",
                "roundtrip",
                "--manifest-path",
                work / "diagnostic/Cargo.toml",
                "--target-dir",
                args.target / "diagnostic",
            ],
            stdout=sys.stderr,
            env=dict(os.environ, CP_RAW_TRIAL="rename"),
            check=True,
        )
    for folder in args.inputs:
        src = work / folder.name
        src.mkdir()
        digest = hashlib.sha256()
        for path in sorted(folder.glob("*.tiff"))[:COUNT]:
            page = tifffile.imread(path)
            if page.ndim != 2 or page.dtype.name != "uint16":
                raise ValueError("Expected UInt16 page")
            digest.update(page.tobytes())
            (src / path.name).symlink_to(path.resolve())
        if len(list(src.iterdir())) != COUNT:
            raise ValueError("Expected at least 64 pages")
        order = ["bitmiracle", "stock", "staged", "direct", "staged-one", "direct-one"]
        if sys.platform == "darwin":
            order += ["rename", "rename-one"]
        for sweep in range(args.start, args.start + args.sweeps):
            for variant in order if sweep % 2 == 0 else reversed(order):
                control = variant in ("bitmiracle", "stock")
                shutil.copyfile(work / "stock" if control else test, work / "backend")
                (work / "backend").replace(bench / LIB)
                backend = "bitmiracle" if variant == "bitmiracle" else "chunkprocessing"
                env = dict(
                    os.environ,
                    CP_RAW_TRIAL=variant,
                    STACKPROCESSING_TIFF=backend,
                    DOTNET_TieredCompilation="0",
                )
                result = subprocess.run(
                    [
                        "dotnet",
                        bench / args.probe.name,
                        "probe",
                        "--reader",
                        backend,
                        "--mode",
                        "copy",
                        "--input",
                        src,
                        "--pixel-type",
                        "UInt16",
                        "--repeat",
                        str(args.repeat),
                        "--group",
                        "8",
                    ],
                    env=env,
                    cwd=work,
                    text=True,
                    capture_output=True,
                    check=False,
                )
                if result.returncode:
                    raise RuntimeError(result.stderr + result.stdout)
                row = json.loads(result.stdout.splitlines()[-1])
                times = [
                    json.loads(v[7:])
                    for v in result.stderr.splitlines()
                    if v.startswith("PHASES ")
                ]
                if (
                    row["digest"] != digest.hexdigest()
                    or row["reader"] != backend
                    or len(times) != (0 if control else args.repeat + 1)
                ):
                    raise RuntimeError((row, result.stderr))
                row.update(
                    variant=variant,
                    shape=[COUNT, *page.shape],
                    sweep=sweep,
                    phases_ns=[dict(zip(PHASES, v, strict=True)) for v in times],
                )
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", type=Path)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--target", type=Path)
    parser.add_argument("--repeat", type=int, default=7)
    parser.add_argument("--sweeps", type=int, default=2)
    parser.add_argument("--start", type=int, default=0, help="first sweep index")
    args = parser.parse_args()
    if sys.platform not in ("darwin", "linux"):
        parser.error("This diagnostic runner supports macOS and Linux")
    if args.repeat < 1 or args.repeat % 2 != 1 or args.sweeps < 1:
        parser.error("Use a positive odd repeat count and positive sweep count")
    with tempfile.TemporaryDirectory(prefix="cp-raw-") as tmp:
        work = Path(tmp)
        args.target = args.target or work / "target"
        run(args, work)
