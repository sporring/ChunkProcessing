import unittest

from analyze import frontier, reductions, summarize


class Analysis(unittest.TestCase):
    def test_independent_minima(self):
        # The fastest competitor uses more memory. Preserve negative reductions.
        self.assertEqual(
            reductions({"rust": (3, 9), "itk": (2, 12), "scipy": (4, 8)}),
            ("itk", -50, "scipy", -12.5),
        )

    def test_process_weight(self):
        self.assertEqual(summarize([[1, 2, 8], [9, 9, 10], [4, 5, 6]]), (5, 2, 9))

    def test_budget(self):
        self.assertEqual(frontier([("a", 8, 4), ("b", 12, 6)], 9), "a")
        self.assertIsNone(frontier([("a", 8, 4)], 7))

    def test_partial_last_group(self):
        from stream import verify

        # Depth 35 and group 32 give two clipped windows of 33 and 4 planes.
        # Capacity includes a 34th input plane in both source and stage.
        line = "500,300,100,2,392,400,148,ab\n"
        rows, _ = verify(line * 4, 35, 1, 32, "packed")
        self.assertEqual(rows[1]["capacity_bytes"], 400)
        with self.assertRaises(ValueError):
            verify(line.replace(",392,", ",400,") * 4, 35, 1, 32, "packed")


if __name__ == "__main__":
    unittest.main()
