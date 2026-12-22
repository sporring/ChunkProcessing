"""Run the unchanged source test files against only the installed package."""

import os
import runpy
import sys
from pathlib import Path

import chunkprocessing as cp

# Older binding tests import the private module directly and probe explicit paths.
sys.modules["_native"] = cp._native
os.environ["CHUNKPROCESSING_LIB"] = cp._library()._name
test = Path(sys.argv.pop())
runpy.run_path(str(test), run_name="__main__")
