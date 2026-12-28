import unittest

from evidence import join, power_ok, required, select


class Study(unittest.TestCase):
    def test_matlab_log_and_output_count_once(self):
        from claims import fresh_repeats

        provenance = [
            {"series": series, "key": key, "origin": origin}
            for series, key, origin in [
                ("repeat", "arrays-1", "new"),
                ("repeat", "matlab-1-log", "new"),
                ("repeat", "planes-1", "rust-reference.zip"),
                ("primary", "other", "new"),
            ]
        ]
        self.assertEqual(fresh_repeats(provenance), {"arrays-1", "matlab-1"})

    def test_managed_measurement_settings(self):
        from run import FILES, managed_settings

        self.assertIn("bindings/dotnet/ChunkProcessing.Memory.csv", FILES)
        self.assertEqual(managed_settings(False), {"DOTNET_TieredCompilation": "0"})
        self.assertEqual(managed_settings(True), {"DOTNET_TieredCompilation": "1"})

    def test_schedule(self):
        self.assertEqual(
            select(["numpy,matlab", "rust"]),
            {"scipy", "rust", "matlab", "python", "dotnet"},
        )
        self.assertEqual(required(select(["rust"])), (385, 33))
        self.assertEqual(required(select(["all"])), (553, 42))
        with self.assertRaises(ValueError):
            select(["others"])

    def test_no_fill(self):
        old = [{"id": "a", "value": "1"}, {"id": "b", "value": "2"}]
        for rows in ([], old, old[:1] * 2, old[1:]):
            with self.assertRaises(ValueError):
                join(old, rows, {"a"}, "id")
        self.assertEqual(
            join(old, [{"id": "a", "value": "3"}], {"a"}, "id")[0]["value"], "3"
        )

    def test_erosion_requires_matching_support(self):
        from evidence import excluded_erosions

        self.assertFalse(excluded_erosions(select(["all"])))
        self.assertFalse(excluded_erosions(set()))
        excluded = excluded_erosions(select(["rust"]))
        self.assertEqual(len(excluded), 18)
        self.assertTrue(all("-erode-" in k and "-rust-" not in k for k in excluded))

    def test_power(self):
        for state, mode in [("Battery Power", "0"), ("AC Power", "1"), ("", "")]:
            with self.assertRaises(ValueError):
                power_ok(state, mode)


if __name__ == "__main__":
    unittest.main()
