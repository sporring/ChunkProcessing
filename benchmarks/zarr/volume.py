"""Run from the repo root with the experimental qim3d checkout on PYTHONPATH."""

import csv
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns, process_time_ns
from unittest.mock import patch

import numpy as np
import qim3d
import tifffile
from qim3d.io import _storage

import zarr

BLOCKS = _storage._transfer
MODES = ("original", "serial", "blocks", "volume", "host4")
SERIAL = {"async.concurrency": 1, "codec_pipeline.max_workers": 1}
BLOSC = zarr.codecs.BloscCodec(cname="lz4", clevel=3, shuffle="shuffle")
ITERATIONS = 9


def profile(codec):
    # Only the benchmark process changes the Python default used by both writers.
    if codec == "zstd":
        return nullcontext()
    codecs = () if codec == "raw" else (BLOSC,)
    return patch("zarr.core.array.default_compressors_v3", lambda dtype: codecs)


def host4(pool, path, first, volume, writing):
    """Diagnostic only. Split keys across four independently opened handles."""
    grid = tuple(
        (n + c - 1) // c for n, c in zip(first.shape, first.chunks, strict=True)
    )

    def worker(item):
        number, array = item
        block = np.empty(array.chunks, dtype=array.dtype)
        for i, index in enumerate(np.ndindex(grid)):
            if i % 4 != number:
                continue
            region = tuple(
                slice(k * c, k * c + c)
                for k, c in zip(index, array.chunks, strict=True)
            )
            view = volume[region]
            active = block[tuple(slice(n) for n in view.shape)]
            if writing:
                if not np.any(view.view(np.uint8)):
                    continue
                if view.shape != array.chunks:
                    block.fill(array.fill)
                active[:] = view
                array.write_chunk(index, block)
            else:
                array.read_chunk_into(index, block)
                view[:] = active

    with ExitStack() as stack:
        handles = [first]
        for _ in range(3):
            handles.append(
                stack.enter_context(
                    type(first)(path, access="close" if writing else "read")
                )
            )
        futures = [pool.submit(worker, item) for item in enumerate(handles)]
        for future in futures:
            future.result()


def run(mode, path, data, write, pool):
    calls = []

    def transfer(array, volume, *, writing):
        calls.append(writing)
        if mode == "host4":
            host4(pool, path, array, volume, writing)
        elif mode == "blocks":
            BLOCKS(array, volume, writing=writing)
        elif writing:
            array.write(
                volume, skip_fill=not zarr.config.get("array.write_empty_chunks")
            )
        else:
            result = array.read_into(volume)
            assert result is volume

    native = mode in ("volume", "blocks", "host4")
    os.environ["QIM3D_BACKEND"] = "require" if native else "original"
    config = zarr.config.set(SERIAL) if mode == "serial" else nullcontext()
    with config, patch.object(_storage, "_transfer", transfer):
        cpu = process_time_ns()
        start = perf_counter_ns()
        if write:
            qim3d.io.save(path, data, compression=False)
        else:
            result = qim3d.io.load(path)
        elapsed = perf_counter_ns() - start
        cpu = process_time_ns() - cpu
    assert calls == ([write] if native else [])
    if write:
        result = zarr.load(path)
    np.testing.assert_array_equal(result, data, strict=True)
    return elapsed / 1e6, cpu / elapsed


def inspect_store(path):
    a = zarr.open_array(path, mode="r")
    return (
        a.chunks,
        a.compressors,
        sum(p.stat().st_size for p in (path / "c").rglob("*") if p.is_file()),
    )


def compare(root, label, codec, data, output, pool):
    source = root / "input.zarr"
    run("original", source, data, True, pool)
    chunks, compressors, size = inspect_store(source)
    assert (
        compressors
        == {
            "raw": (),
            "zstd": (zarr.codecs.ZstdCodec(),),
            "blosc": (
                zarr.codecs.BloscCodec(
                    typesize=data.itemsize, cname="lz4", clevel=3, shuffle="shuffle"
                ),
            ),
        }[codec]
    ), compressors
    print(label, codec, data.shape, chunks, compressors, size, flush=True)
    for task in ("read", "write"):
        times = {key: [] for key in MODES}
        for i in range(ITERATIONS):
            order = MODES[i % len(MODES) :] + MODES[: i % len(MODES)]
            for mode in order:
                write = task == "write"
                path = root / f"{mode}-{i}.zarr" if write else source
                ms, cores = run(mode, path, data, write, pool)
                shape, chain, encoded = (
                    inspect_store(path) if write else (chunks, compressors, size)
                )
                assert shape == chunks and chain == compressors
                output.writerow(
                    [label, codec, task, mode, i, f"{ms:.5f}", f"{cores:.3f}", encoded]
                )
                times[mode].append(ms)
        print(task, *(f"{k} {median(v[2:]):.3f}" for k, v in times.items()), flush=True)


def main():
    fly = tifffile.imread(
        Path(qim3d.__file__).parent / "examples" / "fly_150x256x256.tif"
    )
    ramp = np.arange(64 * 96 * 128, dtype="u2").reshape(64, 96, 128)
    with (
        Path("volume.csv").open("w", newline="") as stream,
        ThreadPoolExecutor(4) as pool,
    ):
        output = csv.writer(stream, lineterminator="\n")
        output.writerow(
            [
                "input",
                "codec",
                "task",
                "mode",
                "trial",
                "ms",
                "cpu_per_wall",
                "encoded_bytes",
            ]
        )
        for label, data in (("ramp", ramp), ("fly", fly)):
            before = data.copy()
            for codec in ("zstd", "raw", "blosc"):
                with TemporaryDirectory() as folder, profile(codec):
                    compare(Path(folder), label, codec, data, output, pool)
                np.testing.assert_array_equal(data, before, strict=True)


if __name__ == "__main__":
    main()
