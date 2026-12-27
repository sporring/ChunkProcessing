"""Driver checks. No timing or host-specific expectations."""

import unittest

from probe import summarize, supports_fma_control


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
