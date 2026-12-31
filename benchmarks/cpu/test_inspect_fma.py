"""No compiler, hardware counters or probe binaries required."""

import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from inspect_fma import disassemble, vector_loops


class FmaTests(unittest.TestCase):
    @patch("inspect_fma.sys.platform", "darwin")
    @patch("inspect_fma.subprocess.check_output")
    def test_only_disassemble_matching_symbol_on_macos(self, run):
        symbol = "__R8with_fma5fused4axis"
        run.side_effect = [f"0000 t other\n0100 t {symbol}\n", "assembly"]
        self.assertEqual(disassemble("probe"), "assembly")
        self.assertEqual(run.call_args_list[0].args[0], ["nm", "probe"])
        self.assertEqual(
            run.call_args.args[0],
            ["objdump", "-d", f"--disassemble-symbols={symbol}", "probe"],
        )
        for call in run.call_args_list:
            self.assertGreater(call.kwargs["timeout"], 0)

    @patch("inspect_fma.sys.platform", "darwin")
    @patch("inspect_fma.subprocess.check_output")
    def test_no_whole_binary_fallback_when_symbols_missing(self, run):
        run.return_value = "0000 t other\n"
        with self.assertRaises(ValueError):
            disassemble("probe")
        run.assert_called_once()

    @patch("inspect_fma.sys.platform", "darwin")
    @patch("inspect_fma.subprocess.check_output")
    def test_timeout_identifies_stalled_tool(self, run):
        run.side_effect = subprocess.TimeoutExpired(["nm", "probe"], 30)
        with self.assertRaisesRegex(ValueError, "nm.*30"):
            disassemble("probe")

    def test_only_complete_output_loops_in_the_axis_kernel(self):
        for label in ["__R8with_fma5fused4axis:", "000001 <_R8with_fma5fused4axis>:"]:
            for groups in [2, 4]:
                loop = (
                    ["100 vfmadd231ps %ymm0,%ymm1,%ymm2"] * (5 * groups)
                    + ["110 vmovups %ymm1,0x20(%rax,%rcx,4)"] * groups
                    + ["120 jne 100"]
                )
                assembly = ["other:", *loop, label, *loop, "end:", *loop]
                self.assertEqual(list(vector_loops(assembly)), [(5, 8 * groups)])

    def test_unrecognized_code_is_inconclusive(self):
        self.assertEqual(list(vector_loops(["other:", "100 jne 100"])), [])

    def test_grouped_stores_skip_stack_spills_and_forward_branch(self):
        body = (
            ["100: vfmadd231ps %ymm0,%ymm1,%ymm2"] * 20
            + ["110: vmovups %ymm1,-0x80(%rbp)", "111: vmovaps %ymm2,(%rsp)"]
            + [
                f"120: vmovups %ymm1,{offset}(%rcx)"
                for offset in ("", "32", "64", "96")
            ]
        )
        lines = ["<with_fma_fused_axis>:", *body, "130: je 150", *body, "150: jne 100"]
        self.assertEqual(list(vector_loops(lines)), [(5, 32)])

    @patch("inspect_fma.disassemble")
    def test_probe_rejects_replaced_binary_before_inspection(self, run):
        from inspect_fma import inspect_binary

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cp-cpu"
            path.write_bytes(b"replaced")
            with self.assertRaisesRegex(RuntimeError, "differs"):
                inspect_binary(path, "old")
            run.assert_not_called()

    def test_width_selected_loops_keep_both_widths(self):
        from inspect_fma import loop_widths

        self.assertEqual(loop_widths([(5, 32), (3, 32), (5, 16)]), {3: 32, 5: [16, 32]})
        self.assertEqual(loop_widths([(3, 32), (5, 16)]), {3: 32, 5: 16})
        for malformed in ([], [(5, 16), (5, 32)], [(3, 32), (5, 16), (5, 16)]):
            with self.assertRaises(ValueError):
                loop_widths(malformed)
