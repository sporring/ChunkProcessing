import unittest

from evidence import join, power_ok, required, select


class Study(unittest.TestCase):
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

    def test_power(self):
        for state, mode in [("Battery Power", "0"), ("AC Power", "1"), ("", "")]:
            with self.assertRaises(ValueError):
                power_ok(state, mode)


if __name__ == "__main__":
    unittest.main()
