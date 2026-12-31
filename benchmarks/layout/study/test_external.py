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
        self.assertEqual(len(list(schedule({"rust", "dotnet", "python"}))), 18)

    def test_fft_supplement(self):
        self.assertEqual(
            list(schedule({"fft", "python", "dotnet"})),
            [
                (n, backend, rep, order)
                for n in (256, 512)
                for rep in range(3)
                for order, backend in enumerate(
                    (["python", "rust", "prepared"] * 2)[rep : rep + 3]
                )
            ],
        )
        self.assertEqual(
            list(schedule({"fft", "python", "dotnet"}, True)),
            [(16, "python", 0, 0), (16, "rust", 0, 1), (16, "prepared", 0, 2)],
        )

    def test_itk_supplement(self):
        from fft_update import resident_line

        self.assertEqual(
            list(schedule({"fft", "itk", "python", "dotnet"})),
            [
                (n, b, rep, order)
                for n in (256, 512)
                for rep in range(3)
                for order, b in enumerate(
                    (["python", "rust", "prepared", "itk"] * 2)[rep : rep + 4]
                )
            ],
        )
        self.assertEqual(len(list(schedule({"itk"}))), 6)
        lines = [r"256 & \cp{} (Python) & old", "256 & SciPy & prior"]
        for _ in range(2):
            resident_line(
                lines,
                {
                    "side": 256,
                    "backend": "itk",
                    "forward_ms": 1,
                    "inverse_ms": 2,
                    "spectrum_mib": 64.5,
                    "peak_mib": 220,
                },
            )
        self.assertEqual(len(lines), 3)
        self.assertTrue(lines[1].startswith("256 & ITK & 1.0 & 2.0 & 64.5 & 220.0"))
        self.assertEqual(lines[-1], "256 & SciPy & prior")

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
            for backend, data in [
                ("scipy", f[:, :, :5]),
                ("itk", f[:, :, :5]),
                ("matlab", f),
            ]:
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


class Direct(unittest.TestCase):
    def test_planning_and_prepared_control(self):
        cases = list(schedule({"direct"}))
        self.assertEqual(len(cases), 12)
        for side in (256, 512):
            self.assertEqual(
                [b for n, b, _, i in cases if n == side and i == 0],
                ["rust", "prepared", "rust"],
            )

    def test_primary_row_keeps_python(self):
        from fft_update import resident_line

        lines = [r"512 & \cp{} (Python) & old", "512 & ITK & prior"]
        for _ in range(2):
            resident_line(
                lines,
                {
                    "side": 512,
                    "backend": "rust",
                    "forward_ms": 1,
                    "inverse_ms": 2,
                    "spectrum_mib": 514,
                    "peak_mib": 2054,
                },
            )
        self.assertEqual(len(lines), 3)
        self.assertTrue(lines[0].startswith(r"512 & \cp{} (Rust) & 1.0"))
        self.assertEqual(lines[1], r"512 & \cp{} (Python) & old")

    def test_small_calls(self):
        from direct import parse_calls

        lines = [
            f"{op} {name} {i} {i + 1}"
            for name in ("ramp", "uniform")
            for op in ("threshold", "labels")
            for i in range(7)
        ]
        self.assertEqual(len(parse_calls(lines, "masks")), 28)
        for bad in [
            lines[:-1],
            lines[::-1],
            lines + lines,
            ["threshold ramp 0 0"] + lines[1:],
        ]:
            with self.assertRaises(ValueError):
                parse_calls(bad, "masks")
