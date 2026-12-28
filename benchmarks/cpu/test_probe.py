"""Driver checks. No timing or host-specific expectations."""

import unittest
from unittest.mock import patch

from probe import ROOT, sharing_instructions, stored_path, summarize, supports_fma_control


class StorageTests(unittest.TestCase):
    def test_default_macos_run_suggests_copy_before_git(self):
        info = dict(os="Darwin", revision="123456789abc", branch="work", dirty=False,
                    model="Intel(R) Core(TM) i5-5287U CPU @ 2.90GHz", arch="x86_64")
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
        info = dict(os="Linux", revision="123456789abc", branch="work/feature", dirty=False)
        path = stored_path("epyc7643", info, "first")
        with patch("builtins.print") as log:
            sharing_instructions(path, info)
            log.assert_any_call("git push origin HEAD")
            log.assert_any_call("git add -- benchmarks/results/cpu/linux-epyc7643-1234567/first")
        for change in (dict(branch=None), dict(dirty=True), dict(dirty=None)):
            with patch("builtins.print") as log:
                sharing_instructions(path, {**info, **change})
                self.assertFalse(any(c.args[0].startswith("git ") for c in log.call_args_list))

    def test_revision_and_timestamp_identify_each_run(self):
        info = dict(os="Linux", revision="123456789abc", branch="work/feature")
        base = ROOT / "benchmarks/results/cpu/linux-epyc7643-1234567"
        self.assertEqual(stored_path("epyc7643", info, "first"), base / "first")
        info["branch"] = None
        self.assertEqual(stored_path("epyc7643", info, "second"), base / "second")

    def test_reject_invalid_labels_and_missing_revision(self):
        info = dict(os="Windows", revision="abcdef123456")
        for label in ("", "..", "a/b", "a\\b", "two words", "a$1"):
            with self.assertRaises(ValueError):
                stored_path(label, info, "run")
        with self.assertRaises(ValueError):
            stored_path("m1", dict(os="Darwin", revision=None), "run")


def trial(profile, launch, ns=20):
    return [
        dict(
            profile=profile,
            launch=launch,
            case="copy",
            width=5,
            height=2,
            depth=1,
            phase=phase,
            elapsed_ns=t,
            calls=2,
            allocations=0,
            scratch_bytes=0,
            fingerprint="abcd",
        )
        for phase, t in [("first", 999), ("warmup", 500), ("sample", ns)]
    ]


class SummaryTests(unittest.TestCase):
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

    def test_paired_medians(self):
        row = summarize(self.rows, 2, 1, ["portable", "native"])[0]
        self.assertEqual(row["portable_ns"], 20)
        self.assertEqual(row["portable_mpix_s"], 500)
        self.assertEqual(row["native_ns"], 7.5)
        self.assertEqual(row["speedup"], 2.5)
        self.assertNotIn("speedup", summarize(trial("portable", 1), 1, 1, ["portable"])[0])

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
