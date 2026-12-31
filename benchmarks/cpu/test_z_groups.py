"""Portable FFT experiment controls. No hardware or Rust tools required."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import z_groups


class HostTests(unittest.TestCase):
    def test_only_apple_silicon_disables_neon_for_portable_oracle(self):
        for arch, profile in (("x86_64", "shipping"), ("arm64", "portable")):
            info = {
                "os": "Darwin",
                "arch": arch,
                "power": "Now drawing from 'AC Power'",
            }
            z_groups.configure_host(info)
            self.assertEqual(info["profile"], profile)
        with self.assertRaises(RuntimeError):
            z_groups.configure_host(
                {"os": "Darwin", "arch": "arm64", "power": "Battery Power"}
            )

    def test_linux_server_can_lack_a_mains_sensor(self):
        info = {"os": "Linux", "arch": "x86_64"}
        with (
            patch("z_groups.os.sched_getaffinity", return_value={7, 2}, create=True),
            patch("z_groups.linux_power", return_value=None),
            patch("z_groups.probe.facts", return_value="max 100000"),
        ):
            z_groups.configure_host(info)
        self.assertEqual(info["profile"], "shipping")
        self.assertEqual(info["affinity"], [2, 7])
        self.assertIsNone(info["power_line"])
        self.assertEqual(info["cpu_max"], "max 100000")

    def test_windows_still_requires_ac(self):
        for state in ("Offline", "Unknown"):
            with (
                patch("z_groups.probe.command", return_value=state),
                self.assertRaises(RuntimeError),
            ):
                z_groups.configure_host({"os": "Windows", "arch": "AMD64"})

    def test_incomplete_run_never_produces_a_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "raw.csv").write_text("n,width,mode,layout,direction,method\n")
            with self.assertRaises(ValueError):
                z_groups.summarize(out)
            self.assertFalse((out / "summary.csv").exists())


if __name__ == "__main__":
    unittest.main()
