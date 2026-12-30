import tempfile
import unittest
from pathlib import Path

import numpy as np
from run import fixtures, log, partition, relative, summaries, summarize, verify, visits


class Checks(unittest.TestCase):
    def test_components(self):
        mask = np.array([[1, 0, 1], [1, 0, 0], [0, 1, 1]], bool)
        ok = np.array([[9, 0, 7], [9, 0, 0], [0, 5, 5]])
        partition(mask, ok)
        for index, value in [((0, 0), 5), ((1, 0), 2), ((2, 1), 0), ((1, 1), 8)]:
            bad = ok.copy()
            bad[index] = value
            with self.assertRaises(ValueError):
                partition(mask, bad)

    def test_fixture(self):
        cases = fixtures(32)
        a, b = cases["median-ramp"]
        self.assertEqual(b[5, 6], 43)
        self.assertEqual(b[0, 0], 0)
        self.assertTrue(np.all(a[:, 0] == 0))
        self.assertFalse(cases["labels-uniform"][0][0].any())
        with self.assertRaises(ValueError):
            relative(np.array([1.0]), np.array([np.nan]))

    def test_output_files(self):
        data = fixtures(32)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in (
                "u16-ramp-byte",
                "median-uniform",
                "conv",
                "disk",
                "fft-prepared",
            ):
                fixture = data[name.removesuffix("-byte").removesuffix("-prepared")]
                src, expected = fixture
                src.tofile(root / "input")
                v = visits(name)[1]
                if name.startswith("fft"):
                    for i in range(1, 5):
                        src.tofile(root / f"back{i}")
                    expected = expected[:, :17].astype("c8")
                    (root / "times").write_text("12 15\n" * v)
                else:
                    (root / "times").write_text("17\n" * v)
                expected.tofile(root / "output")
                verify("rust", name, root, fixture)
                (root / "output").write_bytes(bytes(expected.nbytes))
                with self.assertRaises(ValueError):
                    verify("rust", name, root, fixture)

    def test_summary_requires_all_cases_and_skips_cold_calls(self):
        from run import CASES

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "trial"
            root.mkdir()
            (root / "host.json").write_text('{"mode":"smoke","tools":["python"]}')
            for i, case in enumerate(CASES):
                discard, count = visits(case)
                log(
                    root / "visits.jsonl",
                    tool="python",
                    case=case,
                    side=32,
                    launch=0,
                    discard=discard,
                    peak_bytes=1024,
                    allocations=None,
                    scope="case",
                    times_ns=(
                        [[1000, 2000]] * discard + [[34, 56]] * (count - discard)
                        if case == "fft"
                        else [[1000]] * discard + [[34]] * (count - discard)
                    ),
                )
                if i == 0:
                    with self.assertRaises(ValueError):
                        summaries(root)
            summaries(root)
            rows = (root / "matrix.csv").read_text().splitlines()
            self.assertEqual(len(rows), len(CASES) + 2)
            self.assertIn(",forward,1,34,34,34,", "\n".join(rows))
            self.assertIn(",inverse,1,56,56,56,", "\n".join(rows))

    def test_rust_replay_rejects_mismatched_hash(self):
        from run import CASES

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "host.json").write_text('{"mode":"smoke","tools":["rust"]}')
            for case in (*CASES, "fft-prepared"):
                discard, count = visits(case)
                log(
                    root / "visits.jsonl",
                    tool="rust",
                    case=case,
                    side=32,
                    launch=0,
                    discard=discard,
                    peak_bytes=1024,
                    allocations=[0] * count,
                    scope="case",
                    times_ns=[
                        [100, 100] if case.startswith("fft") else [100]
                        for _ in range(count)
                    ],
                )
            logs = root / "logs"
            logs.mkdir()
            with (logs / "layouts-64-0.txt").open("w") as out:
                for op in ("threshold", "maximum", "conv", "median16", "median32"):
                    for i in range(11):
                        for j, mode in enumerate(
                            ("dense", "singleton", "list", "borrowed", "packed")
                        ):
                            print(f"resident,64,{op},{mode},{i},{j},20,0,0", file=out)
            with (logs / "traversal-64-0.txt").open("w") as out:
                for i in range(13):
                    for j, mode in enumerate(
                        ("1", "2", "8", "32", "uneven", "separate", "shear")
                    ):
                        print(f"traversal,64,{mode},{i},{j},100", file=out)
            for mode in ("dense", "list", "borrowed", "packed"):
                for q in [35] if mode in ("dense", "list") else (1, 2, 4, 8, 16, 32):
                    key = f"sweep-35-{mode}-{q}-0"
                    log(root / "processes.jsonl", key=key, peak_bytes=1 << 20)
                    live = 2048 * (q + min(35, q + 2) * (2 if mode == "packed" else 1))
                    copy = 2048 * (35 + 2 * (34 // q)) if mode == "packed" else 0
                    path = logs / (key + ".txt")
                    path.write_text(
                        "".join(
                            f"sweep,35,{mode},{q},{i},110,55,0,{copy},{live},{live},0,1234\n"
                            for i in range(5)
                        )
                    )
            summaries(root)
            self.assertEqual(len((root / "sweeps.csv").read_text().splitlines()), 15)
            path.write_text(path.read_text().replace(",1234", ",2345", 1))
            with self.assertRaisesRegex(ValueError, "checksum"):
                summaries(root)

    def test_aggregation(self):
        self.assertEqual(summarize([[1, 2, 9], [4, 5, 6], [7, 9, 10]]), (5, 2, 9))


if __name__ == "__main__":
    unittest.main()
