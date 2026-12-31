"""Driver checks. No timing or host-specific expectations."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from probe import (
    ROOT,
    fft_cases,
    main,
    sharing_instructions,
    stored_path,
    summarize,
    supports_fma_control,
)


class StorageTests(unittest.TestCase):
    def test_macos_default_prints_guide_after_image_and_fft_verification(self):
        info = dict(
            os="Darwin",
            revision="123456789abc",
            branch="work",
            dirty=False,
            model="Intel(R) Core(TM) i5-5287U CPU @ 2.90GHz",
            arch="x86_64",
            rustc="host: x86_64-apple-darwin",
        )
        cases = [("copy", 1, 2, 5), *sorted(fft_cases(False, False))]
        data = "case,depth,height,width,phase,elapsed_ns,calls,allocations,scratch_bytes,fingerprint,relative_l2\n"
        data += "".join(
            f"{case},{d},{h},{w},{phase},20,1,0,0,abcd,0\n"
            for case, d, h, w in cases
            for phase in ["first", "warmup"] + ["sample"] * 7
        )
        with (
            TemporaryDirectory() as tmp,
            patch("probe.ROOT", Path(tmp)),
            patch("probe.TARGET", Path(tmp) / "target/cpu-probe"),
            patch("probe.sys.argv", ["probe.py"]),
            patch("probe.host", return_value=info),
            patch("probe.shutil.which", return_value="tool"),
            patch("probe.build", return_value=("cp-cpu", {})),
            patch("probe.subprocess.check_output", return_value=data),
            patch("builtins.print") as log,
        ):
            main()
            lines = [call.args[0] for call in log.call_args_list]
            verified = next(
                i
                for i, line in enumerate(lines)
                if line.startswith(f"{len(cases)} cases verified")
            )
            guide = next(i for i, line in enumerate(lines) if line.startswith("cp -n "))
            self.assertLess(verified, guide)
            self.assertIn("macos-i5-5287u-1234567/", lines[guide])
            self.assertTrue(
                any(line.startswith("git commit --only ") for line in lines[guide:])
            )
            self.assertEqual(lines[-1], "git push origin HEAD")

    def test_default_macos_run_suggests_copy_before_git(self):
        info = dict(
            os="Darwin",
            revision="123456789abc",
            branch="work",
            dirty=False,
            model="Intel(R) Core(TM) i5-5287U CPU @ 2.90GHz",
            arch="x86_64",
        )
        out = ROOT / "target/cpu-probe/results/first"
        dest = "benchmarks/results/cpu/macos-i5-5287u-1234567/first"
        with patch("builtins.print") as log:
            sharing_instructions(out, info)
        lines = [call.args[0] for call in log.call_args_list]
        self.assertIn(f"mkdir -p {dest}", lines)
        copy = next(line for line in lines if line.startswith("cp "))
        for name in ("host.json", "raw.csv", "summary.csv"):
            self.assertIn(f"target/cpu-probe/results/first/{name}", copy)
        self.assertLess(lines.index(copy), lines.index(f"git add -- {dest}"))
        self.assertEqual(lines[-1], "git push origin HEAD")

    def test_only_suggest_sharing_clean_branch_runs(self):
        info = {
            "os": "Linux",
            "revision": "123456789abc",
            "branch": "work/feature",
            "dirty": False,
        }
        path = stored_path("epyc7643", info, "first")
        with patch("builtins.print") as log:
            sharing_instructions(path, info)
            log.assert_any_call("git push origin HEAD")
            log.assert_any_call(
                "git add -- benchmarks/results/cpu/linux-epyc7643-1234567/first"
            )
        for change in ({"branch": None}, {"dirty": True}, {"dirty": None}):
            with patch("builtins.print") as log:
                sharing_instructions(path, {**info, **change})
                self.assertFalse(
                    any(c.args[0].startswith("git ") for c in log.call_args_list)
                )

    def test_mac_fallback_records_model_without_identifiers(self):
        from probe import host

        def replies(*args):
            if args[0] == "system_profiler":
                return "    Chip: Apple M1\n    Model Identifier: MacBookPro17,1\n    Serial Number: private"
            return None

        with (
            patch("probe.sys.platform", "darwin"),
            patch("probe.facts", replies),
            patch("probe.command", return_value=""),
        ):
            result = host()
        self.assertEqual(result["model"], "Apple M1")
        self.assertEqual(result["hardware"], "MacBookPro17,1")
        self.assertNotIn("private", str(result))

    def test_revision_and_timestamp_identify_each_run(self):
        info = {"os": "Linux", "revision": "123456789abc", "branch": "work/feature"}
        base = ROOT / "benchmarks/results/cpu/linux-epyc7643-1234567"
        self.assertEqual(stored_path("epyc7643", info, "first"), base / "first")
        info["branch"] = None
        self.assertEqual(stored_path("epyc7643", info, "second"), base / "second")

    def test_reject_invalid_labels_and_missing_revision(self):
        info = {"os": "Windows", "revision": "abcdef123456"}
        for label in ("", "..", "a/b", "a\\b", "two words", "a$1"):
            with self.assertRaises(ValueError):
                stored_path(label, info, "run")
        with self.assertRaises(ValueError):
            stored_path("m1", {"os": "Darwin", "revision": None}, "run")


def trial(profile, launch, ns=20):
    return [
        {
            "profile": profile,
            "launch": launch,
            "case": "copy",
            "width": 5,
            "height": 2,
            "depth": 1,
            "phase": phase,
            "elapsed_ns": t,
            "calls": 2,
            "allocations": 0,
            "scratch_bytes": 0,
            "fingerprint": "abcd",
        }
        for phase, t in [("first", 999), ("warmup", 500), ("sample", ns)]
    ]


class SummaryTests(unittest.TestCase):
    def test_trial_axis_matrix_keeps_control_and_all_sweep_tails(self):
        from probe import axis_cases

        self.assertEqual(len(axis_cases(True, True)), 3)
        cases = axis_cases(False, True)
        self.assertEqual(len(cases), 36)
        self.assertIn(("axis3_fma_f32", 1, 256, 512), cases)
        self.assertIn(("axis_fma_f32", 1, 63, 516), cases)
        self.assertIn(("axis_fma_f32", 1, 4096, 1024), cases)

    def setUp(self):
        self.rows = trial("portable", 1) + trial("native", 1, 10)
        self.rows += trial("native", 2, 20) + trial("portable", 2, 60)

    def test_avx2_control_requires_all_detected_features(self):
        full = {k: {"detected": True} for k in ("avx", "avx2", "fma")}
        self.assertTrue(supports_fma_control(full))
        self.assertFalse(supports_fma_control({}))
        for key in full:
            missing = dict(full, **{key: {"compiled": True, "detected": False}})
            self.assertFalse(supports_fma_control(missing))

    def test_image_trial_is_paired_against_shipping(self):
        profiles = ["portable", "shipping", "image_trial"]
        rows = []
        for i, times in enumerate([(180, 90, 30), (90, 30, 20)], 1):
            for name, elapsed in zip(profiles, times):
                rows.extend(trial(name, i, elapsed))
        row = summarize(rows, 2, 1, profiles)[0]
        self.assertEqual(row["image_speedup"], 2.25)
        self.assertEqual(row["image_min_ratio"], 1.5)
        self.assertEqual(row["image_max_ratio"], 3)

    def test_packed_control_pairs_shipping_visits_and_checks_results(self):
        profiles = ["portable", "shipping", "image_trial"]
        rows = []
        for case, times in (("packed_count4", [20, 30]), ("packed_count", [40, 90])):
            for name in profiles:
                for i, elapsed in enumerate(times, 1):
                    rows.extend(dict(r, case=case) for r in trial(name, i, elapsed))
        control, current = summarize(rows, 2, 1, profiles)
        self.assertEqual(control["count4_speedup"], "")
        self.assertEqual(current["count4_speedup"], 2.5)
        self.assertEqual(current["count4_min_ratio"], 2)
        self.assertEqual(current["count4_max_ratio"], 3)
        for row in rows:
            if row["case"] == "packed_count4":
                row["fingerprint"] = "ffff"
        with self.assertRaisesRegex(ValueError, "Packed control"):
            summarize(rows, 2, 1, profiles)

    def test_shipping_and_isolated_fma(self):
        profiles = ["portable", "shipping", "native", "avx2", "avx2_fma"]
        rows = []
        for profile, ns in zip(profiles, [100, 25, 20, 90, 15]):
            rows.extend(trial(profile, 1, ns))
        row = summarize(rows, 1, 1, profiles)[0]
        self.assertEqual(row["shipping_speedup"], 4)
        self.assertEqual(row["shipping_over_native"], 1.25)
        self.assertEqual(row["fma_speedup"], 6)
        self.assertEqual(row["speedup"], 5)
        with self.assertRaises(ValueError):
            summarize(rows[:-3], 1, 1, profiles)

    def test_coverage_includes_fft_sweep_and_control_lengths(self):
        self.assertEqual(len(fft_cases(False, False)), 20)
        self.assertEqual(len(fft_cases(False, True)), 60)
        self.assertEqual(len(fft_cases(True, True)), 14)
        self.assertIn(("fft_z_planes_forward", 512, 1, 1023), fft_cases(False, True))
        self.assertIn(("fft_z_planes_forward", 512, 1, 2048), fft_cases(False, True))
        self.assertIn(("fft_z_dense_inverse", 1024, 1, 4099), fft_cases(False, True))
        self.assertIn(("fft_xyz_forward", 256, 256, 16), fft_cases(True, False))

    def test_fft_allows_different_plans_with_verified_outputs(self):
        rows = [
            dict(
                r,
                case="fft_xyz_forward",
                relative_l2=1e-7,
                scratch_bytes=32 if r["profile"] == "native" else 64,
                fingerprint=r["profile"],
            )
            for r in self.rows
        ]
        row = summarize(rows, 2, 1, ["portable", "native"])[0]
        self.assertEqual(row["native_scratch_bytes"], 32)
        self.assertEqual(row["portable_scratch_bytes"], 64)
        self.assertEqual(row["native_max_relative_l2"], 1e-7)
        self.assertEqual(row["speedup"], 2.5)
        for change in (
            {"relative_l2": float("nan")},
            {"relative_l2": 2e-5},
            {"relative_l2": None},
            {"scratch_bytes": 12},
            {"fingerprint": "changed"},
        ):
            with self.assertRaises(ValueError):
                summarize(
                    rows[:-1] + [dict(rows[-1], **change)], 2, 1, ["portable", "native"]
                )

    def test_fft_requires_matching_plane_controls(self):
        dense = [
            dict(r, case="fft_z_dense_inverse", relative_l2=1e-7) for r in self.rows
        ]
        planes = [dict(r, case="fft_z_planes_inverse") for r in dense]
        profiles = ["portable", "native"]
        self.assertEqual(len(summarize(dense + planes, 2, 1, profiles)), 2)
        for bad in ([], [dict(r, fingerprint="wrong") for r in planes]):
            with self.assertRaises(ValueError):
                summarize(dense + bad, 2, 1, profiles)

    def test_paired_medians(self):
        row = summarize(self.rows, 2, 1, ["portable", "native"])[0]
        self.assertEqual(row["portable_ns"], 20)
        self.assertEqual(row["portable_mpix_s"], 500)
        self.assertEqual(row["native_ns"], 7.5)
        self.assertEqual(row["speedup"], 2.5)
        self.assertNotIn(
            "speedup", summarize(trial("portable", 1), 1, 1, ["portable"])[0]
        )

    def test_reject_incomplete_or_unverified_data(self):
        for changed in [
            [],
            [dict(self.rows[-1], fingerprint="efgh")],
            [dict(self.rows[-1], allocations=1)],
            [self.rows[-1]] * 2,
            [dict(self.rows[-1], width=6)],
        ]:
            with self.assertRaises(ValueError):
                summarize(self.rows[:-1] + changed, 2, 1, ["portable", "native"])


if __name__ == "__main__":
    unittest.main()
