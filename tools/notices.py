"""Reproduce the four-target source notice bundle from locked Cargo sources."""

import argparse
import json
import subprocess
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notices"
TARGETS = (
    "aarch64-apple-darwin",
    "x86_64-apple-darwin",
    "x86_64-pc-windows-msvc",
    "x86_64-unknown-linux-gnu",
)
FORK = "39e1615f2f94d68b27ccc6f69615943907a38ee5"
# Paths within the exact archives. Include native code, ports and data notices.
ADDITIONAL = {
    "libdeflate-sys": ["libdeflate/COPYING"],
    "libz-sys": ["src/zlib/LICENSE"],
    "lz4-sys": ["liblz4/lib/LICENSE"],
    "moka": ["LICENSE-APACHE", "NOTICE"],
    "regex-syntax": ["src/unicode_tables/LICENSE-UNICODE"],
    "rust-hdf5": ["LICENSE-HDF5"],
    "rust-zstd": ["LICENSE-BSD-3-Clause", "src/LICENSE-ZSTD"],
    "snappy_src": ["snappy/COPYING"],
    "unicode-ident": ["LICENSE-UNICODE"],
    "zstd-sys": ["LICENSE.BSD-2-Clause", "LICENSE.BSD-3-Clause", "zstd/LICENSE"],
}


def notices(pkg):
    name, version = pkg["name"], pkg["version"]
    base = Path(pkg["manifest_path"]).parent
    if not pkg["source"]:
        if name not in ("tiff-core", "tiff-reader", "tiff-writer"):
            raise ValueError(f"Unreviewed path dependency {name}")
        yield "geotiff-rust/LICENSE-MIT", base.parent / "LICENSE-MIT"
        return
    if name.startswith("lerc-") and version == "0.5.2":
        # No license file in the three dual-licensed crate archives.
        yield "Apache-2.0", ROOT / "tiff/licenses/geotiff-Apache-2.0.txt"
        return
    if (name, version) == ("zarrs_plugin", "0.4.2"):
        yield "zarrs/LICENCE-MIT", OUT / "upstream/plugin.txt"
        return
    if (name, version) == ("blosc-src", "0.3.9"):
        for stem in ("blosc-src", "blosc-pin", "BITSHUFFLE", "FASTLZ", "ZLIB-NG"):
            yield stem, OUT / "upstream" / (stem + ".txt")
        return
    # Prefer MIT when available. Any AND terms need explicit review above.
    if " AND " in pkg["license"] and name not in ADDITIONAL:
        raise ValueError(f"Review combined license of {name}")
    candidates = (
        "LICENSE-MIT",
        "license-mit",
        "LICENCE-MIT",
        "LICENSE-MIT.md",
        "LICENSE",
        "LICENSE.md",
        "COPYING",
    )
    # Use the actual archive spelling even on case-insensitive file systems.
    files = {f.name for f in base.iterdir() if f.is_file()}
    filename = next((f for f in candidates if f in files), None)
    if not filename:
        raise ValueError(f"No notice for {name} {version}")
    for path in [filename, *ADDITIONAL.get(name, [])]:
        yield path, base / path


def dependencies(target):
    fork = ROOT.parent / "geotiff-rust"
    rev = subprocess.check_output(
        ["git", "-C", fork, "rev-parse", "HEAD"], text=True
    ).strip()
    if rev != FORK or subprocess.check_output(
        ["git", "--no-optional-locks", "-C", fork, "status", "--porcelain"]
    ):
        raise ValueError(f"Need clean geotiff-rust {FORK}")
    groups = defaultdict(set)
    packages = {}
    for component, workspace, extra in [
        ("compute", ".", []),
        ("tiff", "tiff", []),
        ("tiff+libdeflate", "tiff", ["--features", "libdeflate"]),
        ("zarr", "zarr", []),
        ("hdf5", "hdf5", []),
    ]:
        command = [
            "cargo",
            "metadata",
            "--locked",
            "--format-version",
            "1",
            "--filter-platform",
            target,
            *extra,
        ]
        data = json.loads(subprocess.check_output(command, cwd=ROOT / workspace))
        members = set(data["workspace_members"])
        for pkg in data["packages"]:
            if pkg["id"] in members:
                continue
            key = pkg["name"], pkg["version"]
            previous = packages.setdefault(key, pkg)
            if previous["id"] != pkg["id"]:
                raise ValueError(f"Different sources for {key}")
            groups[key].add(component)
    return packages, groups


def generate():
    packages = {}
    groups = defaultdict(set)
    for target in TARGETS:
        resolved, components = dependencies(target)
        for key, pkg in resolved.items():
            previous = packages.setdefault(key, pkg)
            if previous["id"] != pkg["id"]:
                raise ValueError(f"Different sources for {key}")
            groups[key].update(components[key])
    texts = defaultdict(list)
    rows = ["crate\tversion\tcomponents\tdeclared_license\ttext_ids"]
    for key, pkg in sorted(packages.items()):
        ids = []
        for origin, path in notices(pkg):
            text = "\n".join(
                line.rstrip()
                for line in path.read_text(encoding="utf-8-sig").splitlines()
            ).strip()
            if not text:
                raise ValueError(f"Empty notice: {path}")
            texts[text].append(f"{key[0]} {key[1]} / {origin}")
            ids.append(str(list(texts).index(text) + 1))
        rows.append(
            "\t".join(
                (*key, ",".join(sorted(groups[key])), pkg["license"], ",".join(ids))
            )
        )
    sections = [
        "ChunkProcessing source dependencies for " + ", ".join(TARGETS),
        "Includes build and test dependencies. See notices/README.md for scope and provenance.",
    ]
    for i, (text, sources) in enumerate(texts.items(), 1):
        sections.extend(["", f"=== {i} ===", *sources, "", text])
    return {"dependencies.tsv": rows, "licenses.txt": sections}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for filename, lines in generate().items():
        contents = ("\n".join(lines) + "\n").encode()
        target = OUT / filename
        if args.check:
            if target.read_bytes() != contents:
                raise SystemExit(f"Review and regenerate {target}")
        else:
            target.write_bytes(contents)
