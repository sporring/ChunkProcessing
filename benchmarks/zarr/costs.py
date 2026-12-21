"""Diagnostic controls for the fly scan. No changes to the qim3d checkout."""

import csv
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from types import SimpleNamespace

import numpy as np
import qim3d
import tifffile
from volume import BLOCKS, profile

import zarr


def costs(root, data, codec, output):
    source = root / "input"
    with profile(codec):
        a = zarr.create_array(source, shape=data.shape, dtype=data.dtype, zarr_format=3)
    a[:] = data
    payloads = [f.read_bytes() for f in (source / "c").rglob("*") if f.is_file()]
    # Hold the exact compressed files outside timing. Isolate the per-file
    # rename on fresh paths, without encoding, syncing or creating directories.
    assert len(payloads) == 16

    def replay(staged, trial):
        paths = [root / f"{trial}-{staged}-{i}" for i in range(len(payloads))]
        start = perf_counter_ns()
        for path, payload in zip(paths, payloads, strict=True):
            target = path.with_suffix(".tmp") if staged else path
            with target.open("xb") as f:
                f.write(payload)
            if staged:
                target.replace(path)
        elapsed = perf_counter_ns() - start
        for path, payload in zip(paths, payloads, strict=True):
            assert path.read_bytes() == payload
        return elapsed

    # Execute the existing Python traversal and packing, replacing only
    # the final block write. Verify gathered blocks before timing the no-op sink.
    observed = {}

    def capture(index, block):
        observed[index] = block.copy()

    sink = SimpleNamespace(
        shape=a.shape,
        chunks=a.chunks,
        fill=a.fill_value,
        dtype=a.dtype,
        write_chunk=capture,
    )
    BLOCKS(sink, data, writing=True)
    for index, block in observed.items():
        view = a.blocks[index]
        np.testing.assert_array_equal(block[: len(view)], view)
    assert len(observed) == len(payloads)
    observed.clear()
    sink.write_chunk = lambda index, block: None
    samples = {"gather": [], "direct": [], "rename": []}
    for trial in range(13):
        start = perf_counter_ns()
        BLOCKS(sink, data, writing=True)
        samples["gather"].append(perf_counter_ns() - start)
        for stage in (True, False) if trial % 2 else (False, True):
            samples["rename" if stage else "direct"].append(replay(stage, trial))
        output.writerow(
            [codec, trial, *(f"{v[-1] / 1e6:.5f}" for v in samples.values())]
        )
    print(codec, {k: median(v[2:]) / 1e6 for k, v in samples.items()})


if __name__ == "__main__":
    fly = tifffile.imread(
        Path(qim3d.__file__).parent / "examples" / "fly_150x256x256.tif"
    )
    with Path("costs.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["codec", "trial", "gather_ms", "direct_ms", "rename_ms"])
        for name in ("raw", "zstd", "blosc"):
            with TemporaryDirectory() as folder:
                costs(Path(folder), fly, name, writer)
