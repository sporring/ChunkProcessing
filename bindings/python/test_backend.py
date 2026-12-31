"""Public numerical backend and metadata-only sampling checks."""

import inspect
import os
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import chunkprocessing as cp
import numpy as np


class BackendTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(os.environ["CHUNKPROCESSING_LIB"])
        self.backend = cp.open_backend()

    def test_public_signatures(self):
        self.assertEqual(cp.API_REVISION, 11)
        self.assertIs(cp.open_backend(self.path), self.backend)
        for name in cp.__all__:
            if name in {"API_REVISION", "BackendUnavailableError", "open_backend"}:
                continue
            with self.subTest(operation=name):
                self.assertEqual(
                    inspect.signature(getattr(cp, name)),
                    inspect.signature(getattr(self.backend, name)),
                )

    def test_override_changes_and_pinned_plan(self):
        src = np.arange(6, dtype=np.uint16).reshape(2, 3)
        out = np.full_like(src, 99)
        plan = self.backend.zoom_plan(src.shape, src.shape, src.dtype, 0)
        # Environment variables cannot represent embedded NULs.
        with self.assertRaises(cp.BackendUnavailableError):
            cp.open_backend("bad\0path")
        for path in ("", "no-such-build"):
            with patch.dict(os.environ, CHUNKPROCESSING_LIB=path):
                with self.assertRaises(cp.BackendUnavailableError):
                    cp.open_backend().maximum_into(src, out)
                np.testing.assert_array_equal(out, 99)
                self.assertIs(cp.open_backend(self.path), self.backend)
        with patch.dict(os.environ, CHUNKPROCESSING_LIB="no-such-build"):
            self.assertIs(plan.apply_into(src, out), out)
            np.testing.assert_array_equal(out, src)
        self.assertIs(cp.open_backend(), self.backend)

    def test_complete_match_and_isolated_dispatch(self):
        lib = cp._library()
        second = Mock(wraps=lib)
        incomplete = Mock(wraps=lib)
        incomplete.cp_v1_fft_free = None
        wrong = Mock()
        wrong.cp_v1_abi.return_value = 99
        with patch.object(
            cp._native.c, "CDLL", side_effect=[second, incomplete, wrong]
        ) as load:
            other = cp.open_backend("second-build")
            self.assertIsNot(other, self.backend)
            with patch.dict(os.environ, CHUNKPROCESSING_LIB="second-build"):
                self.assertIs(cp.open_backend(), other)
            for path in ("missing-export", "incorrect-abi"):
                with self.assertRaises(cp.BackendUnavailableError):
                    cp.open_backend(path)
            self.assertEqual(load.call_count, 3)
            second.cp_v1_abi.assert_called_once()
            src = np.array([3, 5, 6], dtype=np.uint16)
            out = np.empty(3, dtype=bool)
            self.assertIs(other.threshold_into(src, 5, out), out)
            np.testing.assert_array_equal(out, [False, False, True])
            self.backend.threshold_into(src, 4, out)
            np.testing.assert_array_equal(out, [False, True, True])
            second.cp_v1_threshold.assert_called_once()
            second.cp_v1_api_revision.assert_called_once()
            wrong.cp_v1_api_revision.assert_not_called()

    def test_reject_previous_derivative_sign_convention(self):
        old = Mock(wraps=cp._library())
        old.cp_v1_abi.return_value = 2
        with patch.object(cp._native.c, "CDLL", return_value=old):
            with self.assertRaisesRegex(cp.BackendUnavailableError, "ABI 2, expected 3"):
                cp.open_backend("previous-derivative-sign")
        old.cp_v1_api_revision.assert_not_called()

    def test_revision_and_exports(self):
        for revision, cause in [(None, "cp_v1_api_revision"), (1, "revision 1"),
                                (2, "revision 2"), (3, "revision 3"),
                                (4, "revision 4"), (5, "revision 5"), (6, "revision 6"), (7, "revision 7"),
                                (8, "revision 8"), (9, "revision 9"),
                                (10, "revision 10"), (14, "cp_v1_draw"), (11, "cp_v1_cross3_f64"),
                                (12, "cp_v1_binary_volume"), (13, None)]:
            lib = Mock(wraps=cp._library())
            if revision is None:
                del lib.cp_v1_api_revision
            else:
                lib.cp_v1_api_revision.return_value = revision
            if revision == 14:
                lib.cp_v1_draw = None
            if revision == 12:
                lib.cp_v1_binary_volume = None
            if revision == 11:
                lib.cp_v1_cross3_f64 = None
            with self.subTest(revision=revision), patch.object(cp._native.c, "CDLL", return_value=lib):
                path = f"revision-{revision}"
                if cause:
                    with self.assertRaisesRegex(cp.BackendUnavailableError, cause):
                        cp.open_backend(path)
                else:
                    backend = cp.open_backend(path)
                    self.assertIs(cp.open_backend(path), backend)
                    lib.cp_v1_api_revision.assert_called_once()
                    self.assertEqual(cp.API_REVISION, 11)


    def test_sampling_views_and_identity(self):
        owner = np.arange(3 * 4 * 5 * 3, dtype=np.uint16).reshape(3, 4, 5, 3)
        before = owner.copy()
        for src in (
            owner[0, :, :, 1],
            owner[..., 1],
            owner[..., 2].T,
            owner[::2, :, ::2, 0],
        ):
            src.flags.writeable = False
            ptr = src.ctypes.data
            self.assertIs(self.backend.validate_sampling_source(src), src)
            self.assertEqual(src.ctypes.data, ptr)
            coords = np.array([[0, n - 1] for n in src.shape], dtype=np.float64)
            dst = np.full(4, 999, dtype=src.dtype)
            self.backend.sample_into(src, coords, 0, "nearest", 0, dst[1:3])
            np.testing.assert_array_equal(dst, [999, src.flat[0], src.flat[-1], 999])
        np.testing.assert_array_equal(owner, before)
        for dtype in ("?", "u8", "i8", "f4", "f8"):
            src = np.zeros((1, 2), dtype=dtype)
            self.assertIs(cp.validate_sampling_source(src), src)
        src = np.frombuffer(bytes(16), dtype=np.uint16).reshape(2, 4)
        self.assertIs(cp.validate_sampling_source(src), src)

    def test_invalid_sources_before_sampling(self):
        a = np.zeros((2, 3), dtype=np.uint16)
        for src in (
            None,
            a[0],
            a[:0],
            a[None, None],
            a[:, ::-1],
            np.broadcast_to(a[:1], a.shape),
            a.astype(np.float16),
            a.astype(a.dtype.newbyteorder("S")),
            np.ndarray(a.shape, dtype=a.dtype, buffer=bytearray(13), offset=1),
            np.lib.stride_tricks.as_strided(a, shape=(5, 3), strides=(6, 2)),
            np.lib.stride_tricks.as_strided(a, shape=(5, 3), strides=(60, 2)),
        ):
            with self.assertRaises(ValueError):
                self.backend.validate_sampling_source(src)


if __name__ == "__main__":
    unittest.main()
