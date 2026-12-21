"""Run from the repository root. One fresh process per adapter, case and direction."""

import csv
import json
import statistics
import subprocess
import sys
import tempfile
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import psutil

# Shape, dtype, chunks, gzip level and depth per synchronous call.
CASES = {
    "fly": ((150, 256, 256), "u1", (4, 128, 128), 4, 8),
    "contiguous": ((128, 512, 512), "u2", None, 0, 8),
    "chunked": ((128, 512, 512), "u2", (4, 128, 128), 0, 8),
    "compressed": ((128, 512, 512), "u2", (4, 128, 128), 4, 8),
    "unaligned": ((128, 512, 512), "u2", (4, 128, 128), 4, 7),
}
PASSES = 4


def options(chunks, level):
    return (
        {
            "chunks": chunks,
            "compression": "gzip",
            "compression_opts": level,
            "shuffle": True,
        }
        if level
        else {"chunks": chunks}
    )


def slabs(case):
    shape, dtype, _, _, depth = CASES[case]
    block = np.empty((depth, *shape[1:]), dtype)
    for z in range(0, shape[0], depth):
        yield z, block[: min(depth, shape[0] - z)]


def peak():
    if sys.platform == "win32":
        return psutil.Process().memory_info().peak_wset
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1 if sys.platform == "darwin" else 1024
    )


def child(case, api, op, folder):
    if api == "rust":
        from chunkprocessing_hdf5 import Hdf5Reader, Hdf5Writer
    else:
        import h5py
    shape, dtype, chunks, level, _ = CASES[case]
    writing = op == "write"
    samples = []
    baseline = psutil.Process().memory_info().rss
    for i in range(PASSES):
        path = folder / (f"out{i}.h5" if writing else "ref.h5")
        digest = sha256()
        t = perf_counter_ns()
        if api == "rust":
            file = (
                Hdf5Writer(
                    path,
                    "data",
                    shape,
                    dtype,
                    chunks=chunks,
                    deflate=level,
                    shuffle=bool(level),
                )
                if writing
                else Hdf5Reader(path, "data")
            )
        else:
            file = h5py.File(path, "x" if writing else "r")
            ds = (
                file.create_dataset(
                    "data", shape=shape, dtype=dtype, **options(chunks, level)
                )
                if writing
                else file["data"]
            )
        opened = perf_counter_ns() - t
        elapsed = 0
        with (folder / "source.bin").open("rb") as src:
            for z, buf in slabs(case):
                if writing:
                    assert src.readinto(buf) == buf.nbytes
                else:
                    buf.fill(0)
                region = np.s_[z : z + len(buf), :, :]
                origin = (z, 0, 0)
                t = perf_counter_ns()
                if api == "rust":
                    if writing:
                        file.write(origin, buf)
                    else:
                        file.read_into(origin, buf)
                elif writing:
                    ds.write_direct(buf, dest_sel=region)
                else:
                    ds.read_direct(buf, source_sel=region)
                elapsed += perf_counter_ns() - t
                digest.update(buf)
        t = perf_counter_ns()
        if api == "rust" and writing:
            file.finish()
        else:
            file.close()
        closed = perf_counter_ns() - t
        samples.append(
            [
                opened / 1e6,
                (opened + elapsed + closed) / 1e6,
                closed / 1e6,
                digest.hexdigest(),
                path.stat().st_size,
            ]
        )
    print(json.dumps([baseline, peak(), samples]))


def main():
    import h5py
    import tifffile

    fly = tifffile.imread("../qim3d/qim3d/examples/fly_150x256x256.tif", maxworkers=1)
    report = csv.writer(sys.stdout, lineterminator="\n")
    report.writerow(
        [
            "case",
            "api",
            "op",
            "raw_bytes",
            "file_bytes",
            "first_ms",
            "warm1_ms",
            "warm2_ms",
            "warm3_ms",
            "median_ms",
            "MiB_s",
            "open_ms",
            "close_ms",
            "base_rss_MiB",
            "peak_rss_MiB",
        ]
    )
    for j, (case, (shape, dtype, chunks, level, _)) in enumerate(CASES.items()):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            rng = np.random.default_rng(42)
            digest = sha256()
            with (
                (folder / "source.bin").open("wb") as raw,
                h5py.File(folder / "ref.h5", "x") as f,
            ):
                ds = f.create_dataset(
                    "data", shape=shape, dtype=dtype, **options(chunks, level)
                )
                for z, buf in slabs(case):
                    src = fly[z : z + len(buf)]
                    if case == "fly":
                        buf[:] = src
                    else:
                        buf[:] = np.tile(src, (1, 2, 2))
                        buf <<= 8
                        buf += rng.integers(16, size=buf.shape, dtype="u2")
                    ds[z : z + len(buf)] = buf
                    raw.write(buf)
                    digest.update(buf)
            for op in ("read", "write"):
                for api in ("rust", "h5py") if j % 2 else ("h5py", "rust"):
                    info = subprocess.check_output(
                        [sys.executable, "-B", __file__, case, api, op, tmp], text=True
                    )
                    base, rss, samples = json.loads(info)
                    for i, sample in enumerate(samples):
                        assert digest.hexdigest() == sample[3]
                        if op == "write":
                            path = folder / f"out{i}.h5"
                            with h5py.File(path, "r") as f:
                                ds = f["data"]
                                assert (
                                    ds.shape == shape
                                    and ds.chunks == chunks
                                    and ds.dtype == np.dtype(dtype)
                                )
                                assert ds.shuffle == bool(
                                    level
                                ) and ds.compression_opts == (level or None)
                                actual = sha256()
                                for z, buf in slabs(case):
                                    actual.update(ds[z : z + len(buf)])
                                assert digest.digest() == actual.digest()
                            path.unlink()
                    times = [s[1] for s in samples]
                    med = statistics.median(times[1:])
                    size = (folder / "source.bin").stat().st_size
                    report.writerow(
                        [
                            case,
                            api,
                            op,
                            size,
                            samples[-1][-1],
                            *[
                                round(v, 3)
                                for v in [
                                    *times,
                                    med,
                                    size / 2**20 * 1000 / med,
                                    statistics.median(s[0] for s in samples[1:]),
                                    statistics.median(s[2] for s in samples[1:]),
                                    base / 2**20,
                                    rss / 2**20,
                                ]
                            ],
                        ]
                    )
                    sys.stdout.flush()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        child(*sys.argv[1:4], Path(sys.argv[4]))
    else:
        main()
