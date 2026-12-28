import tempfile
import unittest
from pathlib import Path

import numpy as np
from external_fft import fixture, parse, schedule, verify_spectrum


class External(unittest.TestCase):
    def test_schedule(self):
        cases = list(schedule({"scipy", "matlab"}))
        self.assertEqual(len(cases), 18)
        self.assertEqual(len({(n, b, rep) for n, b, rep, _ in cases}), 18)
        self.assertEqual(list(schedule({"rust", "dotnet", "python"})), [])

    def test_spectrum(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            n = 8
            fixture(path, n)
            a = np.fromfile(path / "input", "<f4").reshape((n,) * 3)
            self.assertEqual(
                a[1, 2, 3],
                np.float32((71 + 137 * 19) % 503) / np.float32(503) - np.float32(0.5),
            )
            # Explicit three-dimensional DFT independent of the FFT implementation.
            u = np.exp((-2j * np.pi / n) * np.outer(np.arange(n), np.arange(n)))
            f = np.einsum("az,by,cx,zyx->abc", u, u, u, a, optimize=True).astype("<c8")
            for backend, data in [("scipy", f[:, :, :5]), ("matlab", f)]:
                data.tofile(path / "output")
                self.assertLess(verify_spectrum(path, n, backend), 1e-6)
                for bad in [data.conj(), data * 2, data.swapaxes(0, 1), data[:-1]]:
                    bad.tofile(path / "output")
                    with self.assertRaises(ValueError):
                        verify_spectrum(path, n, backend)
            f[0, 0, -1] = np.nan
            f.tofile(path / "output")
            with self.assertRaises(ValueError):
                verify_spectrum(path, n, "matlab")

    def test_rounds(self):
        text = "".join(f"pair {i} 1 2 1e-7\n" for i in range(4))
        self.assertEqual(len(parse(text)), 4)
        for t in (
            text[:-17],
            text + text,
            text.replace("1e-7", "nan"),
            text.replace("1e-7", "2e-5"),
            text.replace(" 2 ", " -1 "),
        ):
            with self.assertRaises(ValueError):
                parse(t)
