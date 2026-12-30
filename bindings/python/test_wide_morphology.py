"""Independent integer reference for non-flat morphology. No SciPy import."""

import json
import unittest
from pathlib import Path

import chunkprocessing as cp
import numpy as np


def reference(a, heights, mask, axes, origin, mode, cval):
    """Enumerate votes on complete domains using Python arbitrary-precision integers."""
    bounds = np.iinfo(a.dtype)
    samples = {p: int(v) for p, v in np.ndenumerate(a)}
    support = []
    for index in np.ndindex(heights.shape):
        if mask[index]:
            delta = [0] * a.ndim
            for j, axis in enumerate(axes):
                delta[axis] = index[j] - heights.shape[j] // 2 - origin[j]
            support.append((delta, int(heights[index])))

    def fetch(field, p):
        q = []
        for i, n in zip(p, a.shape, strict=True):
            while not 0 <= i < n:
                if mode == "constant":
                    return cval
                if n == 1 or mode == "nearest":
                    i = min(n - 1, max(0, i))
                elif mode == "periodic":
                    i = i + n if i < 0 else i - n
                else:
                    # Reflect about a half-integer (reflect) or an endpoint (mirror).
                    edge = 1 if mode == "reflect" else 0
                    i = -i - edge if i < 0 else 2 * (n - 1) + edge - i
            q.append(i)
        return field[tuple(q)]

    def transform(field, sign):
        result = {}
        for p in samples:
            votes = []
            for delta, height in support:
                point = tuple(i - sign * d for i, d in zip(p, delta, strict=True))
                votes.append(fetch(field, point) + sign * height)
            result[p] = max(votes) if sign > 0 else min(votes)
        return result

    erosion = transform(samples, -1)
    dilation = transform(samples, 1)
    opening = transform(erosion, 1)
    closing = transform(dilation, -1)
    white = {p: samples[p] - opening[p] for p in samples}
    black = {p: closing[p] - samples[p] for p in samples}
    results = {}
    for name, field in (
        ("erosion", erosion),
        ("dilation", dilation),
        ("opening", opening),
        ("closing", closing),
        ("white_tophat", white),
        ("black_tophat", black),
    ):
        result = np.empty_like(a)
        for p, v in field.items():
            result[p] = max(int(bounds.min), min(int(bounds.max), v))
        results[name] = result
    return results


class WideMorphology(unittest.TestCase):
    def test_hand_examples(self):
        path = Path(__file__).resolve().parents[2] / "tests/fixtures/wide-morphology.json"
        for case in json.loads(path.read_text()):
            a = np.array(case.pop("samples"), dtype=case.pop("dtype")).reshape(1, 1, -1)
            structure = np.array(case.pop("heights")).reshape(1, 1, -1)
            for op, values in case.items():
                plan = cp.grey_plan(op, a.dtype, boundary="reflect", structure=structure, arithmetic="wide")
                out = np.empty_like(a)
                self.assertIs(plan.apply_into(a, out), out)
                np.testing.assert_array_equal(out.ravel(), values)

    def test_full_domain_oracle(self):
        for dtype in ("i1", "u1", "i2", "u2", "i4", "u4"):
            lim = np.iinfo(dtype)
            for shape, axes in (((2, 7), (0, 1)), ((3, 2, 5), (0, 2)), ((1, 2, 3), (0, 1, 2))):
                a = np.resize(
                    np.array([lim.min, lim.max, 1, 0, lim.max - 3, lim.min + 1], dtype), shape
                )
                original = a.copy()
                a.flags.writeable = False
                h = np.array([[2**32, -(2**32), 0], [-10, 9, 2]], dtype=np.int64)
                if len(axes) == 3:
                    h = np.stack([h, -h], axis=1)
                mask = h != 9
                origin = (-1,) + (0,) * (len(axes) - 1)
                for mode in ("constant", "nearest", "periodic", "reflect", "mirror"):
                    expected = reference(a, h, mask, axes, origin, mode, 19)
                    for op, ref in expected.items():
                        plan = cp.grey_plan(
                            op,
                            dtype,
                            structure=h,
                            footprint=mask,
                            axes=axes,
                            origin=origin,
                            boundary=mode,
                            cval=19,
                            arithmetic="wide",
                        )
                        rows = min(int(mask.sum()), max(1, a.size // shape[-1] - 1))
                        n = 0 if op in ("erosion", "dilation") else rows * shape[-1]
                        self.assertEqual(plan.workspace(shape), n)
                        self.assertEqual(plan.workspace_bytes(shape), 8 * n)
                        self.assertEqual(plan.workspace_dtype, np.dtype("i8"))
                        work = np.full(n + 3, -53, np.int64)
                        pool = np.full(a.size + 3, 17, a.dtype)
                        out = pool[1:-2].reshape(shape)
                        self.assertIs(plan.apply_into(a, out, work[1:]), out)
                        np.testing.assert_array_equal(
                            out, ref, err_msg=f"{dtype} {shape} {mode} {op}"
                        )
                        np.testing.assert_array_equal(pool[[0, -2, -1]], [17] * 3)
                        np.testing.assert_array_equal(work[[0, -2, -1]], [-53] * 3)
                np.testing.assert_array_equal(a, original)

    def test_asymmetric_cache_and_top_hat(self):
        a = np.random.default_rng(42).integers(-128, 128, (4, 3, 131), dtype="i1")
        heights = np.array([[10.0, -5.0, 63.0], [-5.0, -129.0, 3.0]])
        mask = heights != -5
        for op, ref in reference(a, heights, mask, (0, 2), (0, 1), "periodic", 0).items():
            f = heights.copy()
            plan = cp.grey_plan(
                op,
                a.dtype,
                structure=f,
                footprint=mask,
                axes=(0, 2),
                origin=(0, 1),
                boundary="periodic",
                arithmetic="wide",
            )
            f.fill(0)
            np.testing.assert_array_equal(plan.apply_into(a, np.empty_like(a)), ref)

    def test_shared_rows_and_shifted_blocks(self):
        # Integer-exact in all three profiles, including the floating control.
        # Two physical rows force one row to be evaluated in blocks. With
        # seven rows all three active Y offsets fit, including edge aliases.
        heights = np.array([[1, 0, -2], [0, 3, 0], [4, 0, 5]], dtype=np.int16)
        mask = heights != 0
        for rows in (2, 7):
            a = (np.arange(rows * 131).reshape(rows, 131) * 31 % 251).astype("i2")
            for mode in ("nearest", "reflect", "mirror", "periodic", "constant"):
                expected = reference(a, heights, mask, (0, 1), (0, 0), mode, 11)
                for dtype, arithmetic in (("i2", "wide"), ("i2", "typed"), ("f4", "typed")):
                    src = a.astype(dtype)
                    for op in ("opening", "closing", "white_tophat", "black_tophat"):
                        plan = cp.grey_plan(
                            op, dtype, structure=heights, footprint=mask,
                            boundary=mode, cval=11, arithmetic=arithmetic,
                        )
                        work = np.full(plan.workspace(a.shape) + 1, -53, plan.workspace_dtype)
                        out = np.empty_like(src)
                        self.assertIs(plan.apply_into(src, out, work), out)
                        np.testing.assert_array_equal(out, expected[op])
                        self.assertEqual(work[-1], -53)

    def test_workspace_is_bounded_and_opt_in(self):
        h = np.ones((3, 3, 3), dtype=np.int16)
        wide = cp.grey_plan("opening", "u1", boundary="reflect", structure=h, arithmetic="wide")
        typed = cp.grey_plan("opening", "u1", boundary="reflect", structure=h)
        for depth in (64, 4096, 1000000):
            shape = (depth, 96, 128)
            self.assertEqual(wide.workspace_bytes(shape), 27648)
            self.assertEqual(typed.workspace_bytes(shape), 3456)
        with self.assertRaises(ValueError):
            wide.workspace_bytes((1, 1, np.iinfo(np.intp).max // 8 + 1))
        a = np.array([[[0, 1, 2]]], np.uint8)
        erosion = cp.grey_plan("erosion", "u1", boundary="reflect", structure=h)
        np.testing.assert_array_equal(erosion.apply_into(a, np.empty_like(a)), [[[255, 255, 0]]])
        erosion = cp.grey_plan("erosion", "u1", boundary="reflect", structure=h, arithmetic="wide")
        np.testing.assert_array_equal(erosion.apply_into(a, np.empty_like(a)), [[[0, 0, 0]]])

    def test_validation_precedes_mutation(self):
        for dtype, h in (("f4", 1), ("?", 0), ("u2", 0.5), ("i2", 2**32 + 1), ("u4", np.nan)):
            with self.assertRaises(ValueError):
                cp.grey_plan("opening", dtype, structure=np.array([[h]]), arithmetic="wide")
        with self.assertRaises(ValueError):
            cp.grey_plan("opening", "u2", size=3, arithmetic="wide")
        with self.assertRaises(ValueError):
            cp.grey_plan("opening", "u2", structure=np.ones((1, 3)), arithmetic="unknown")
        storage = np.full(128, 9, np.int64)
        a = storage.view(np.uint16)[:30].reshape(5, 6)
        original = a.copy()
        dst = np.full_like(a, 35)
        plan = cp.grey_plan("closing", a.dtype, structure=np.ones((2, 2)), arithmetic="wide")
        n = plan.workspace(a.shape)
        for bad in (np.empty(n - 1, "i8"), np.empty(n, a.dtype), storage, storage[:n][::-1]):
            with self.assertRaises(ValueError):
                plan.apply_into(a, dst, bad)
        with self.assertRaises(ValueError):
            plan.apply_into(a, a)
        # Overlap only in the unused tail of caller scratch must also fail.
        tail = storage[n:].view(np.uint16)[:30].reshape(a.shape)
        with self.assertRaises(ValueError):
            plan.apply_into(original, tail, storage)
        self.assertTrue((storage == 9).all())
        np.testing.assert_array_equal(a, original)
        self.assertTrue((dst == 35).all())


if __name__ == "__main__":
    unittest.main()
