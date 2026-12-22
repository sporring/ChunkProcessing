"""Bundle the measurements and, optionally, a standalone LaTeX source tree."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

here = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--paper", type=Path, help="directory containing main.tex")
parser.add_argument(
    "--kernels",
    type=Path,
    help="optional patch against d5d67cd for the measured source",
)
args = parser.parse_args()
out = here / "build"
out.mkdir(exist_ok=True)
files = [
    "owners.rs",
    "owners.py",
    "owners.csv",
    "owners.patch",
    "README.md",
    "protocol.md",
    "layout.rs",
    "residency.rs",
    "rss.py",
    "tables.py",
    "arrays.py",
    "planes.fsx",
    "itk_median.cpp",
    "CMakeLists.txt",
    "package.py",
    "layout.csv",
    "slabs.csv",
    "rss.csv",
    "controls.rs",
    "parity.rs",
    "controls.py",
    "compare.py",
    "traversal.csv",
    "retention.csv",
    "retention-repeat.csv",
    "masks.py",
    "compare_masks.py",
    "compare_masks.fsx",
    "compare_matlab.m",
    "itk_masks.cpp",
    "run_masks.sh",
]
files.extend(
    f"{driver}-{i}.csv"
    for i in range(1, 4)
    for driver in (
        "arrays",
        "planes",
        "itk",
        "controls",
        "threshold-control",
        "itk-one-thread",
        "itk-default-threads",
    )
)
for pattern in ("mask-*.csv", "matlab-*.csv", "initial/*.csv"):
    files.extend(str(p.relative_to(here)) for p in sorted(here.glob(pattern)))
license_file = here / "LICENSE"
if not license_file.exists():
    license_file = here.parents[1] / "LICENSE"
with ZipFile(
    out / "ChunkProcessing-experiments.zip", "w", compression=ZIP_DEFLATED
) as z:
    z.write(license_file, "LICENSE")
    patch = args.kernels or here / "kernels.patch"
    if patch.is_file():
        z.write(patch, "kernels.patch")
    for name in files:
        z.write(here / name, name)

if args.paper:
    if not (args.paper / "main.tex").is_file():
        parser.error("--paper must contain main.tex")
    with ZipFile(
        out / "ChunkProcessing-source.zip", "w", compression=ZIP_DEFLATED
    ) as z:
        for path in sorted(args.paper.iterdir()):
            if path.suffix in {".tex", ".dat"} and path.is_file():
                z.write(path, path.name)
