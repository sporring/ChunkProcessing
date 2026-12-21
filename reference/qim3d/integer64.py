"""Run the issue #8 public regression subset with an optional in-memory host gate."""

import argparse
import builtins
import os
import sys
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

root = Path(__file__).resolve().parents[2]
host = root.parent / "qim3d"
sys.path[:0] = [str(root), str(host)]
from qim3d import _spatial as spatial

selection = [
    "filters/test_filters.py",
    "morphology",
    "operations/test_operations.py",
    "operations/test_warping.py",
    "operations/test_slicing.py",
    "segmentation/test_segmentation.py",
    "generate",
    "processing/test_structure_tensor.py",
    "features",
    "mesh",
    "data_handling",
    "test_smoke.py",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--trial",
        action="store_true",
        help="Allow wide sources for these spatial calls",
    )
    args = parser.parse_args()
    calls = Counter()
    direct = Counter()
    original = spatial._binding
    importer = builtins.__import__

    def observe(name, globals=None, *rest, **kwargs):
        caller = (globals or {}).get("__name__", "")
        if caller.startswith("qim3d.") and name.split(".")[0] == "scipy":
            direct[caller, name] += 1
        return importer(name, globals, *rest, **kwargs)

    def eligible(operation, src, *, valid=True, order=None):
        selection = spatial.cp.backend()
        if (
            args.trial
            and valid
            and selection in ("auto", "require")
            and spatial.cp._dense(src)
            and src.size
            and src.ndim in (2, 3)
            and src.dtype in (np.int64, np.uint64)
            and (
                operation in ("label", "distance_transform_edt")
                or (
                    operation == "map_coordinates"
                    and type(order) is int
                    and order in (0, 1)
                )
            )
        ):
            adapter, lib = spatial.cp._binding(selection, operation)
            if lib is None:
                raise RuntimeError("Missing matched binding for trial")
            calls[operation, src.dtype.name] += 1
            return adapter, lib
        return original(operation, src, valid=valid, order=order)

    assert Path(spatial.__file__).resolve().is_relative_to(host.resolve())
    assert os.environ["CHUNKPROCESSING_LIB"]
    with (
        patch.object(spatial, "_binding", eligible),
        patch.object(builtins, "__import__", observe),
    ):
        result = pytest.main(
            [
                "-p",
                "no:cacheprovider",
                "-q",
                "--tb=short",
                *(str(host / "tests" / p) for p in selection),
            ]
        )
    print("Trial eligibility", calls)
    print("Direct SciPy imports", direct)
    return result


if __name__ == "__main__":
    sys.exit(main())
