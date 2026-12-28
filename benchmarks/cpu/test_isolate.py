"""Paired image checks use synthetic visits and no host instructions."""

import itertools
import unittest
from copy import deepcopy
from unittest.mock import patch

import isolate
import probe


class IsolationTests(unittest.TestCase):
    @patch("isolate.sys.platform", "linux")
    @patch("isolate.os.sched_setaffinity", create=True)
    @patch("isolate.os.sched_getaffinity", create=True)
    def test_linux_cpu_must_be_allowed_and_verified(self, get, set_cpu):
        info = {}
        get.return_value = {2, 4}
        with self.assertRaises(ValueError):
            isolate.configure(info, 0)
        isolate.configure(info, None)
        self.assertEqual(info["timed_cpu"], 2)
        isolate.configure(info, 4)
        with self.assertRaises(RuntimeError):
            isolate.pin(info)
        get.return_value = {4}
        isolate.pin(info)
        set_cpu.assert_called_with(0, {4})

    def test_independent_comparisons_include_unchanged_fft(self):
        rows = []
        for name, ns in zip(isolate.PROFILES, [60, 30, 20, 15]):
            for phase in ["first", "warmup", "sample"]:
                rows.append(
                    {
                        "profile": name,
                        "launch": 1,
                        "case": "fft_x_forward",
                        "depth": 1,
                        "height": 2,
                        "width": 8,
                        "phase": phase,
                        "elapsed_ns": ns,
                        "calls": 1,
                        "allocations": 0,
                        "scratch_bytes": 40,
                        "fingerprint": "abcd",
                        "relative_l2": 1e-8,
                    }
                )
        summary = probe.summarize(rows, 1, 1, isolate.PROFILES)[0]
        for name, speed in zip(isolate.CANDIDATES, [2, 3, 4]):
            self.assertEqual(summary[name + "_speedup"], speed)
            for field, value in [("fingerprint", "other"), ("scratch_bytes", 80)]:
                bad = [
                    dict(r, **{field: value}) if r["profile"] == name else r
                    for r in rows
                ]
                with self.assertRaises(ValueError):
                    probe.summarize(bad, 1, 1, isolate.PROFILES)

    def test_only_one_changed_feature(self):
        for name in isolate.CANDIDATES:
            self.assertEqual(
                probe.cargo_flags(name, isolated=True),
                [
                    "--no-default-features",
                    "--features",
                    "cpu-dispatch,fft",
                    "--features",
                    "chunkprocessing/x86-packed-count"
                    if name == "count"
                    else f"chunkprocessing/x86-{name}-trial",
                ],
            )
        self.assertEqual(
            probe.cargo_flags("shipping", isolated=True),
            ["--no-default-features", "--features", "cpu-dispatch,fft"],
        )
        self.assertEqual(probe.cargo_flags("shipping"), ["--features", "fft"])

    def test_balanced_process_order(self):
        orders = [isolate.order(i) for i in range(1, 5)]
        for row in orders + list(zip(*orders)):
            self.assertCountEqual(row, ("shipping", *isolate.CANDIDATES))
        self.assertEqual(
            len({pair for row in orders for pair in itertools.pairwise(row)}), 12
        )

    def test_expected_coverage(self):
        self.assertEqual(len(isolate.fixed_cases(True, False)), 16)
        self.assertEqual(len(isolate.fixed_cases(False, True)), 42)

    def test_incomplete_process_sweep_fails_before_publication_of_summaries(self):
        with self.assertRaisesRegex(ValueError, "162 independent"):
            isolate.finish(None, [], [], False, True, False)

    def setUp(self):
        self.rows = []
        self.reference = {}
        for candidate, case, d, h, w, offset in isolate.fixed_cases(True, False):
            self.reference[case, d, h, w] = {
                "shipping_fingerprint": "1234",
                "shipping_scratch_bytes": 0,
            }
            for visit in range(5):
                for position in range(2):
                    trial = (position + visit) % 2
                    self.rows.append(
                        {
                            "candidate": candidate,
                            "case": case,
                            "depth": d,
                            "height": h,
                            "width": w,
                            "offset": offset,
                            "launch": 1,
                            "visit": visit,
                            "position": position,
                            "phase": ["first", "warmup", "sample", "sample", "sample"][
                                visit
                            ],
                            "profile": candidate if trial else "shipping",
                            "layout": "8:12",
                            "elapsed_ns": 10 if trial else 20,
                            "calls": 1,
                            "allocations": 0,
                            "scratch_bytes": 0,
                            "fingerprint": "1234",
                        }
                    )

    def check(self, rows):
        return isolate.summarize_fixed(rows, self.reference, True, False)

    def test_pairing_and_evidence(self):
        summary = self.check(self.rows)
        self.assertTrue(all(r["speedup"] == 2 for r in summary))
        for field, invalid in (
            ("layout", "8:16"),
            ("calls", 2),
            ("allocations", 1),
            ("fingerprint", "abcd"),
            ("scratch_bytes", 1),
            ("position", 0),
            ("profile", "shipping"),
            ("phase", "first"),
            ("elapsed_ns", 0),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                bad = deepcopy(self.rows)
                bad[-1][field] = invalid
                self.check(bad)
        for incomplete in [self.rows[1:], self.rows[10:], self.rows + self.rows[:1]]:
            with self.assertRaises(ValueError):
                self.check(incomplete)
