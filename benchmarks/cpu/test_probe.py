"""Driver checks. No timing or host-specific expectations."""

import unittest

from probe import summarize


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

    def test_paired_medians(self):
        row = summarize(self.rows, 2, 1, True)[0]
        self.assertEqual(row["portable_ns"], 20)
        self.assertEqual(row["portable_mpix_s"], 500)
        self.assertEqual(row["native_ns"], 7.5)
        self.assertEqual(row["speedup"], 2.5)
        self.assertNotIn("speedup", summarize(trial("portable", 1), 1, 1, False)[0])

    def test_reject_incomplete_or_unverified_data(self):
        for changed in [
            [],
            [dict(self.rows[-1], fingerprint="efgh")],
            [dict(self.rows[-1], allocations=1)],
            [self.rows[-1]] * 2,
            [dict(self.rows[-1], width=6)],
        ]:
            with self.assertRaises(ValueError):
                summarize(self.rows[:-1] + changed, 2, 1, True)


if __name__ == "__main__":
    unittest.main()
