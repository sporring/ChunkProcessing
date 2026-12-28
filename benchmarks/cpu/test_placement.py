"""Regression tests for the native axis follow-up."""

import itertools
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import isolate
import native
import placement


class PlacementTests(unittest.TestCase):
    def test_load_and_timing_orders_are_crossed(self):
        launches = range(1, 17)
        pairs = [(placement.load_order(i), tuple(native.order(i, 0))) for i in launches]
        self.assertEqual(len(set(pairs)), 16)
        for timing in {t for _, t in pairs}:
            loads = [load for load, t in pairs if t == timing]
            for position in zip(*loads):
                self.assertCountEqual(position, native.PROFILES)
            self.assertEqual(
                len(
                    set(
                        itertools.chain.from_iterable(
                            itertools.pairwise(x) for x in loads
                        )
                    )
                ),
                12,
            )

    def test_entire_cached_set_must_match(self):
        with TemporaryDirectory() as tmp:
            files = [Path(tmp) / p for p in native.PROFILES]
            for path in files:
                path.write_bytes(path.name.encode())
            profiles = {p.name: {"binary_sha256": isolate.digest(p)} for p in files}
            self.assertTrue(placement.matches(files, profiles))
            files[2].write_bytes(b"other")
            self.assertFalse(placement.matches(files, profiles))
            files[1].unlink()
            self.assertFalse(placement.matches(files, profiles))

    def test_paired_loops_and_alignment(self):
        # Synthetic instruction fragments with the two LLVM backward jumps.
        def loop(taps, stores):
            body = bytes.fromhex("c4 e2 2d 98 f4") * (taps * stores)
            body += bytes.fromhex("c5 fc 11 34 81") * stores
            body += (
                bytes.fromhex("48 83 c0")
                + bytes([8 * stores])
                + bytes.fromhex("48 39 c1")
            )
            if taps == 3:
                return (
                    body
                    + b"\x0f\x85"
                    + (-len(body) - 6).to_bytes(4, "little", signed=True)
                )
            return body + b"\x75" + bytes([256 - len(body) - 2])

        short = loop(3, 4)
        long = loop(5, 2)
        data = short.ljust(512, b"\x90") + long
        pairs = placement.candidates(data, 0x1020)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0]["3"]["bytes"], short.hex())
        self.assertEqual(pairs[0]["5"]["address"], 0x1220)
        self.assertEqual(pairs[0]["3"]["mod64"], 32)
        self.assertEqual(placement.candidates(data[:-1], 0), [])
        self.assertEqual(placement.candidates(data.replace(b"\x98", b"\x00"), 0), [])

    def test_focus_includes_only_affected_calls(self):
        cases = placement.cases(False)
        self.assertEqual(len(cases), 8)
        self.assertTrue(cases < native.cases(False))
        self.assertEqual({k[0] for k in cases}, {"axis_fma_f32", "axis3_fma_f32"})

    def test_orders_recover_four_timing_rotations(self):
        rows = []
        for launch in range(1, 17):
            for visit in range(3):
                for position, name in enumerate(native.order(launch, visit)):
                    rows.append(
                        {
                            "launch": launch,
                            "case": "axis_fma_f32",
                            "height": 256,
                            "width": 512,
                            "offset": 0,
                            "profile": name,
                            "visit": visit,
                            "position": position,
                            "phase": ("first", "warmup", "sample")[visit],
                            "calls": 1,
                            "elapsed_ns": 16 >> native.PROFILES.index(name),
                            "fingerprint": "abcd",
                            "addresses": "16:32",
                        }
                    )
        summary = list(placement.by_order(rows, 16, 1, {("axis_fma_f32", 256, 512, 0)}))
        self.assertEqual(len(summary), 12)
        self.assertEqual(len({s["load_order"] for s in summary}), 4)
        self.assertTrue(
            all(s["median_speedup"] == 2 and s["wins"] == 4 for s in summary)
        )

    def test_pe_section_and_relative_offsets(self):
        import struct
        from io import StringIO

        data = bytearray(512)
        struct.pack_into("<I", data, 60, 64)
        data[64:68] = b"PE\0\0"
        struct.pack_into("<H", data, 70, 1)
        data[88:93] = b".text"
        struct.pack_into("<III", data, 100, 4096, 2, 510)
        data[510:] = b"XY"
        self.assertEqual(placement.pe_text(data), (b"XY", 4096))
        stream = "loaded,0,0\nloaded,1,8192\nloaded,3,300\nloaded,2,4096\n"
        pairs = [{"3": {"address": 4112}}]
        diag = {
            "shipping": {"pairs": pairs},
            "maximum": {"pairs": pairs, "export": 2048},
        }
        observed = placement.read_loads(StringIO(stream), 1, diag)
        self.assertEqual(
            observed["loops_mod_2MiB"],
            {"shipping": [{"3": 12304}], "maximum": [{"3": 6160}]},
        )
        with self.assertRaises(ValueError):
            placement.read_loads(StringIO(stream), 2, diag)

    def test_archive_reuse_and_fresh_build_are_separate(self):
        import json
        from unittest.mock import patch

        with (
            TemporaryDirectory() as tmp,
            patch("placement.sys.platform", "win32"),
            patch("placement.native.build") as build,
        ):
            root = Path(tmp)
            cached = root / "target" / "native-bindings"
            cached.mkdir(parents=True)
            directory = root / "benchmarks/results/cpu/windows-test-native-3fc118f/run"
            directory.mkdir(parents=True)
            files = [cached / (p + ".dll") for p in native.PROFILES]
            for f in files:
                f.write_bytes(f.name.encode())
            profiles = {f.stem: {"binary_sha256": isolate.digest(f)} for f in files}
            (directory / "host.json").write_text(
                json.dumps({"profiles": profiles, "triple": "test"})
            )
            with patch.object(placement.probe, "ROOT", root):
                info = {"triple": "test"}
                self.assertEqual(placement.libraries(info, cached), files)
                build.assert_not_called()
                self.assertEqual(info["placement"]["source"], "archived binaries")
                files[1].write_bytes(b"changed")
                info = {"triple": "test"}
                placement.libraries(info, cached)
                self.assertEqual(info["placement"]["source"], "fresh build")
                self.assertEqual(build.call_count, 4)
                self.assertTrue(
                    all(
                        call.args[-1] == cached.parent / "axis-placement"
                        for call in build.call_args_list
                    )
                )
