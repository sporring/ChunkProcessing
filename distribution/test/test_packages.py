"""Portable checks of the artifact handoff, before building native code."""

import hashlib
import tempfile
import unittest
from pathlib import Path, PureWindowsPath

from packages import TARGETS, asset, host, validate, write_manifest


class Packages(unittest.TestCase):
    def test_incompatible_library_cases_follow_api_revision(self):
        from verify import incompatible_library_cases

        cases = incompatible_library_cases(11)
        self.assertIn((3, 5, "revision 5"), cases)
        self.assertIn((3, 10, "revision 10"), cases)
        self.assertIn((3, 11, "Missing required native export"), cases)
        self.assertIn((3, 12, "Missing required native export"), cases)
        self.assertNotIn((3, 5, "Missing required native export"), cases)

        # A future API revision must move the missing-export checks with it.
        updated = incompatible_library_cases(15)
        self.assertIn((3, 14, "revision 14"), updated)
        self.assertIn((3, 15, "Missing required native export"), updated)
        self.assertIn((3, 16, "Missing required native export"), updated)

    def test_development_versions(self):
        from packages import python_version

        self.assertEqual(python_version("0.2.0-dev.1"), "0.2.0.dev1")
        self.assertEqual(python_version("0.2.0-dev.11"), "0.2.0.dev11")
        self.assertEqual(python_version("0.2.0"), "0.2.0")

    def test_source_contract(self):
        import zipfile

        from packages import VERSION

        from build import source_archive

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_archive(root, False)
            stem = f"chunkprocessing-{VERSION}-source"
            with zipfile.ZipFile(root / (stem + ".zip")) as archive:
                for path in (
                    "RELEASES.md",
                    "docs/README.md",
                    "docs/API.md",
                    "docs/reference/python.md",
                    "docs/reference/dotnet.md",
                    "docs/reference/rust.md",
                    "spec/python.md",
                    "spec/operations/qim3d-buffers.md",
                    "bindings/python/test_backend.py",
                    "crates/chunkprocessing-cpu/src/lib.rs",
                    "crates/chunkprocessing-fft/Cargo.toml",
                    "crates/chunkprocessing-fft/src/lib.rs",
                    "crates/chunkprocessing-fft/src/radix4.rs",
                    "bindings/dotnet/ChunkProcessing.Memory.csv",
                ):
                    self.assertIn(f"{stem}/{path}", archive.namelist())
                self.assertFalse(
                    any("/test/qim3d/bindings/" in p for p in archive.namelist())
                )
                self.assertFalse(
                    any(
                        "/notes/" in p or "/benchmarks/" in p
                        for p in archive.namelist()
                    )
                )

    def test_storage_source_is_independent_of_developer_checkout(self):
        import zipfile

        from packages import VERSION

        from build import source_archive

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_archive(root, True)
            stem = f"chunkprocessing-{VERSION}-source"
            with zipfile.ZipFile(root / (stem + ".zip")) as archive:
                self.assertFalse(
                    any(
                        "/notes/" in p or "/benchmarks/" in p
                        for p in archive.namelist()
                    )
                )
                for component in ("tiff", "zarr", "hdf5"):
                    manifest = archive.read(f"{stem}/{component}/Cargo.toml")
                    self.assertNotIn(b"../benchmarks", manifest)

    def test_platforms(self):
        for system, arch, rid, filename in [
            ("darwin", "arm64", "osx-arm64", "libchunkprocessing_ffi.dylib"),
            ("darwin", "x86_64", "osx-x64", "libchunkprocessing_ffi.dylib"),
            ("win32", "AMD64", "win-x64", "chunkprocessing_ffi.dll"),
            ("linux", "x86_64", "linux-x64", "libchunkprocessing_ffi.so"),
        ]:
            self.assertEqual(host(system, arch), rid)
            self.assertEqual(asset("core", rid), filename)
            self.assertEqual(asset("zarr", rid), filename.replace("_ffi", "_zarr"))
        self.assertEqual(len(set(TARGETS.values())), 4)
        with self.assertRaises(ValueError):
            host("linux", "aarch64")

    def test_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            f = directory / "one.whl"
            f.write_bytes(b"wheel")
            write_manifest(directory, "abc")
            validate(directory, "abc")
            with self.assertRaises(ValueError):
                validate(directory, "other")
            f.write_bytes(b"corrupted")
            with self.assertRaises(ValueError):
                validate(directory, "abc")
            f.unlink()
            with self.assertRaises(ValueError):
                validate(directory, "abc")

    def test_cross_platform_manifest(self):
        # Exercise Windows filename comparison with real files on every runner.
        class WindowsOrder(type(Path())):
            def __lt__(self, other):
                return PureWindowsPath(self.name) < PureWindowsPath(other.name)

        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            for name in ("chunkprocessing.whl", "ChunkProcessing.nupkg"):
                (directory / name).write_bytes(name.encode("ascii"))
            expected = b"".join(
                hashlib.sha256(data).hexdigest().encode("ascii") + b"  " + name + b"\n"
                for name, data in (
                    (b"ChunkProcessing.nupkg", b"ChunkProcessing.nupkg"),
                    (b"REVISION", b"abc\n"),
                    (b"chunkprocessing.whl", b"chunkprocessing.whl"),
                )
            )
            windows = WindowsOrder(tmp)
            write_manifest(windows, "abc")
            manifest = directory / "SHA256SUMS"
            self.assertEqual(manifest.read_bytes(), expected)
            validate(directory, "abc")
            write_manifest(directory, "abc")
            validate(windows, "abc")
            manifest.write_bytes(b"".join(reversed(expected.splitlines(keepends=True))))
            with self.assertRaises(ValueError):
                validate(windows, "abc")

    def test_four_runtime_layout(self):
        # Marker bytes exercise the packer only. Never publish or load test fixtures.
        import zipfile

        from packages import PYTHON_VERSION, STORAGE, module, nuget, wheel

        from build import collect, common, pack

        components = ("core", *STORAGE)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root / "dist"
            dest.mkdir()
            for rid in TARGETS:
                part = root / f"wheels-{rid}"
                part.mkdir()
                for c in components:
                    common(part, c)
                    with zipfile.ZipFile(part / wheel(c, rid), "w") as whl:
                        whl.writestr(
                            f"{module(c)}/{asset(c, rid)}", f"marker:{c}:{rid}"
                        )
                        whl.writestr(
                            f"{module(c)}-{PYTHON_VERSION}.dist-info/WHEEL",
                            f"Tag: py3-none-{TARGETS[rid]}\n",
                        )
                        for f in ("NOTICE.txt", "LICENSE"):
                            whl.write(
                                part / f,
                                f"{module(c)}-{PYTHON_VERSION}.dist-info/licenses/{f}",
                            )
                for f in ("LICENSE", "NOTICE.txt", "README.md"):
                    (part / f).unlink()
                write_manifest(part, "fixture")
            collect(root, dest, "fixture", components)
            self.assertEqual(len(list(dest.glob("*.whl"))), 16)
            for c in components:
                pack(root / c, dest, c, TARGETS)
                with zipfile.ZipFile(dest / nuget(c)) as nupkg:
                    for rid in TARGETS:
                        self.assertEqual(
                            nupkg.read(f"runtimes/{rid}/native/{asset(c, rid)}"),
                            f"marker:{c}:{rid}".encode(),
                        )
                    self.assertEqual(
                        "lib/net10.0/ChunkProcessing.dll" in nupkg.namelist(),
                        c == "core",
                    )
            from promotion import stage

            from build import source_archive

            sha = "a" * 40
            source_archive(dest, True)
            write_manifest(dest, sha)
            for registry, pattern, count in (
                ("pypi", "*.whl", 16),
                ("nuget", "*.nupkg", 4),
            ):
                upload = root / registry
                jobs = stage(dest, upload, sha, registry)
                self.assertEqual(
                    jobs,
                    ["pypi", "pypi-tiff", "pypi-zarr", "pypi-hdf5"]
                    if registry == "pypi"
                    else ["nuget"],
                )
                files = [f for f in upload.rglob("*") if f.is_file()]
                self.assertEqual(len(files), count)
                self.assertEqual(
                    {f.name for f in files}, {f.name for f in dest.glob(pattern)}
                )
                for f in files:
                    self.assertEqual(f.read_bytes(), (dest / f.name).read_bytes())
                if registry == "pypi":
                    for c in components:
                        environment = "pypi" if c == "core" else f"pypi-{c}"
                        self.assertEqual(
                            {f.name for f in (upload / environment).iterdir()},
                            {wheel(c, rid) for rid in TARGETS},
                        )
                else:
                    self.assertTrue(all(f.parent == upload for f in files))

            for scope, chosen, jobs in (
                ("core", ("core",), ["pypi"]),
                ("storage", STORAGE, ["pypi-tiff", "pypi-zarr", "pypi-hdf5"]),
            ):
                upload = root / f"selected-{scope}"
                self.assertEqual(stage(dest, upload, sha, "pypi", scope), jobs)
                self.assertEqual(
                    {f.relative_to(upload) for f in upload.rglob("*") if f.is_file()},
                    {
                        Path(job) / wheel(c, rid)
                        for job, c in zip(jobs, chosen, strict=True)
                        for rid in TARGETS
                    },
                )

            def reject():
                with self.assertRaises(ValueError):
                    stage(dest, root / "bad", sha, "pypi")
                self.assertFalse((root / "bad").exists())

            write_manifest(dest, "b" * 40)
            reject()
            extra = dest / "unreviewed.whl"
            extra.write_bytes(b"bad")
            write_manifest(dest, sha)
            reject()
            extra.unlink()
            linux = dest / wheel("tiff", "linux-x64")
            raw = linux.with_name(linux.name.replace("manylinux_2_35", "linux"))
            linux.rename(raw)
            write_manifest(dest, sha)
            reject()
            raw.rename(linux)
            write_manifest(dest, sha)
            with zipfile.ZipFile(linux, "a") as archive:
                archive.writestr("libunexpected.so", b"unreviewed")
            reject()
            write_manifest(dest, sha)
            reject()
            part = root / "wheels-win-x64"
            (part / wheel("zarr", "win-x64")).unlink()
            write_manifest(part, "fixture")
            with self.assertRaises(ValueError):
                collect(root, dest, "fixture", components)
