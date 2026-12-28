"""Check source versions and component isolation. Run with Python 3.11+ and NumPy."""

import importlib
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import tomllib

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "bindings/python"))
sys.path.insert(0, str(root / "distribution"))
from packages import PYTHON_VERSION

core = root / "crates/chunkprocessing"
version = tomllib.loads((core / "Cargo.toml").read_text(encoding="utf-8"))["package"][
    "version"
]
for project in (
    core,
    core.with_name("chunkprocessing-cpu"),
    core.with_name("chunkprocessing-fft"),
    core.with_name("chunkprocessing-ffi"),
    root / "tiff",
    root / "zarr",
    root / "hdf5",
):
    pkg = tomllib.loads((project / "Cargo.toml").read_text(encoding="utf-8"))["package"]
    if pkg["version"] != version or pkg["license"] != "MPL-2.0":
        sys.exit(f"Review version and license in {project}/Cargo.toml")

managed = ET.parse(root / "bindings/dotnet/ChunkProcessing.csproj")
if (
    managed.findtext(".//Version") != version
    or managed.findtext(".//FileVersion") != version.split("-")[0] + ".0"
    or managed.findtext(".//PackageLicenseExpression") != "MPL-2.0"
):
    sys.exit("Review managed version and license")

cp = importlib.import_module("chunkprocessing")
storage = ("chunkprocessing_tiff", "chunkprocessing_zarr", "chunkprocessing_hdf5")
if any(name in sys.modules for name in storage):
    sys.exit("Numerical import loaded a storage adapter")
for module in (cp, *map(importlib.import_module, storage)):
    if module.__version__ != PYTHON_VERSION:
        sys.exit(f"Version mismatch in {module.__file__}")
print(f"Source versions match {version} (Python {PYTHON_VERSION})")
