"""An unavailable override must never silently select the bundled library."""

import sys

import chunkprocessing as cp
import numpy as np

src = np.ones((3, 5, 7), dtype=np.uint16)
dst = np.full_like(src, 123)
try:
    cp.open_backend().maximum_into(src, dst)
except cp.BackendUnavailableError as exc:
    if len(sys.argv) > 1 and sys.argv[1] not in str(exc):
        raise AssertionError(f"Expected {sys.argv[1]}, got {exc}") from exc
    np.testing.assert_array_equal(dst, 123)
else:
    raise AssertionError("Unexpected native dispatch")

try:
    cp.maximum_into(src, dst)
except cp.BackendUnavailableError:
    np.testing.assert_array_equal(dst, 123)
else:
    raise AssertionError("Unexpected default dispatch")
