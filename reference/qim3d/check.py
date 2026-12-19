"""Check the upstream Python behavior. Run in the pinned qim3d environment."""
import json
import os
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import qim3d

if version("qim3d") != "1.7.0":
    raise RuntimeError("The reference version is qim3d 1.7.0")

path = Path(__file__).resolve().parents[2] / "tests/fixtures/threshold-u16.json"
case = json.loads(path.read_text(encoding="utf-8"))
original = np.array(case["input"], dtype=np.uint16).reshape(case["shape_zyx"])
expected = np.array(case["qim3d_bool"], dtype=np.bool_).reshape(original.shape)
source = original.copy()
result = qim3d.filters.Threshold(case["threshold"])(source)
np.testing.assert_array_equal(result, expected, strict=True)
np.testing.assert_array_equal(source, original, strict=True)
print("qim3d threshold fixture passed")

if "CHUNKPROCESSING_LIB" in os.environ:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "bindings/python"))
    import _native

    lib = _native.load(os.environ["CHUNKPROCESSING_LIB"])
    if lib is None:
        raise RuntimeError("Expected the native v1 library")
    threshold = qim3d.filters.Threshold(case["threshold"])
    for engine, x, native in [(lib, source, True), (lib, source[..., ::-1], False),
                              (None, source, False)]:
        actual = _native.threshold(engine, x, threshold.threshold)
        if (actual is not NotImplemented) != native:
            raise AssertionError("Unexpected dispatch")
        if actual is NotImplemented:
            actual = threshold(x)
        np.testing.assert_array_equal(actual, threshold(x), strict=True)
    np.testing.assert_array_equal(source, original, strict=True)
    print("Native threshold and original qim3d fallback passed")
