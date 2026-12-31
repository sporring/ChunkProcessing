import unittest
from copy import deepcopy

import native


class NativeTests(unittest.TestCase):
    def test_feature_ladder(self):
        expected = {"cpu-dispatch", "fft", "ffi"}
        for name, feature in zip(
            native.PROFILES,
            [None, "x86-packed-count", "x86-maximum-trial", "x86-axis-trial"],
            strict=True,
        ):
            if feature:
                expected.add(feature)
            self.assertEqual(native.expected(name), expected)
        self.assertEqual(
            native.flags("shipping"),
            ["--no-default-features", "--features", "chunkprocessing/x86-packed-count"],
        )
        for name in native.PROFILES:
            self.assertIn("--no-default-features", native.flags(name))
        self.assertEqual(native.flags("control"), ["--no-default-features"])

    def test_validate_paired_samples(self):
        rows = []
        for visit in range(5):
            for position, name in enumerate(native.order(1, visit)):
                rows.append(
                    {
                        "launch": 1,
                        "case": "packed_count",
                        "height": 32,
                        "width": 257,
                        "offset": 0,
                        "profile": name,
                        "visit": visit,
                        "position": position,
                        "phase": ["first", "warmup", "sample"][min(visit, 2)],
                        "calls": 1,
                        "elapsed_ns": 100
                        if visit < 2
                        else 32 >> native.PROFILES.index(name),
                        "fingerprint": "abcd",
                        "addresses": "0:8",
                    }
                )
        cases = {("packed_count", 32, 257, 0)}
        summary = native.summarize(rows, 1, 3, cases)
        self.assertEqual([s["median_speedup"] for s in summary], [2, 2, 2])
        for key, value in [
            ("fingerprint", "bad"),
            ("addresses", "8:0"),
            ("position", 9),
            ("calls", 0),
            ("phase", "invalid"),
        ]:
            bad = deepcopy(rows)
            bad[-1][key] = value
            with self.assertRaises(ValueError):
                native.summarize(bad, 1, 3, cases)
        for bad in (rows[:-1], rows + rows[:1]):
            with self.assertRaises(ValueError):
                native.summarize(bad, 1, 3, cases)
