"""Small adversarial tests for additional numerical checks (NumPy required)."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from extra import verify as check_extra
from fft import verify as check_fft


class Verification(unittest.TestCase):
    def test_components(self):
        with TemporaryDirectory() as root:
            folder = Path(root)
            output = folder / "out"
            np.array([0, 1, 1, 0, 2, 2, 0, 0], "<u4").tofile(folder / "labels")

            def check(pair):
                np.array(pair, "<f8").tofile(output)
                check_extra("ms 1", folder, "labels", "matlab", output, 2, 1)

            check([0, 2, 2, 0, 1, 1, 0, 0])
            for bad in (
                [0, 1, 1, 0, 1, 1, 0, 0],
                [0, 2, 1, 0, 3, 3, 0, 0],
                [1, 2, 2, 0, 1, 1, 0, 0],
                [0, 2, 2, 0, 0.5, 0.5, 0, 0],
            ):
                with self.assertRaises(ValueError):
                    check(bad)

    def test_fft(self):
        rows = "header\n" + "".join(
            f"512,False,{i},1,2,0,1,16,abcd,1e-6\n" for i in range(4)
        )
        check_fft(rows, 512, "planes")
        for bad in ("2e-5", "nan", "inf"):
            with self.assertRaises(ValueError):
                check_fft(rows.replace("1e-6", bad, 1), 512, "planes")


if __name__ == "__main__":
    unittest.main()
