"""No compiler, hardware counters or probe binaries required."""

import unittest

from inspect_fma import vector_loops


class FmaTests(unittest.TestCase):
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
