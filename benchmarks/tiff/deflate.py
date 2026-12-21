"""Cross-codec probe. Supply the release deflate example as argv[1]."""

import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import imagecodecs as ic
import numpy as np
import tifffile as tf


def measure(label, raw, run):
    times = []
    for _ in range(5):
        t = time.perf_counter_ns()
        size = run()
        times.append((time.perf_counter_ns() - t) / 1e6)
    ms = statistics.median(times[2:])
    print(f"{label},{size},{times[0]:.3f},{times[1]:.3f},{ms:.3f},{len(raw) / 1048.576 / ms:.2f}")


def compare(case, data, block, folder):
    raw = data.tobytes()
    parts = [raw[i : i + block] for i in range(0, len(raw), block)]
    assert len(raw) == 4194304 and len(raw) % block == 0
    streams = [ic.deflate_encode(p, level=6) for p in parts]
    (folder / "samples").write_bytes(raw)
    (folder / "streams").write_bytes(b"".join(len(p).to_bytes(4, "little") + p for p in streams))
    result = subprocess.check_output(
        [Path(sys.argv[1]).resolve(), str(block)], cwd=folder, text=True
    )
    label = f"{case},{block},"
    for level in (1, 2, 3, 6):
        with (folder / f"check-{level}").open("rb") as f:
            for part in parts:
                for _ in range(2):
                    size = int.from_bytes(f.read(4), "little")
                    assert ic.deflate_decode(f.read(size)) == part
            assert not f.read(1)
    for line in result.splitlines():
        print(label + line)
    dst = bytearray(block)
    out = bytearray(2 * block)
    for part, stream in zip(parts, streams):
        assert ic.deflate_decode(stream, out=dst) == part

    def read():
        for stream in streams:
            ic.deflate_decode(stream, out=dst)
        return sum(map(len, streams))

    measure(label + "libdeflate-read,6", raw, read)
    for level in (1, 2, 3, 6):
        for part in parts:
            encoded = ic.deflate_encode(part, level=level, out=out)
            assert ic.deflate_decode(encoded) == part
        measure(
            label + f"libdeflate-write,{level}",
            raw,
            lambda level=level: sum(len(ic.deflate_encode(p, level=level, out=out)) for p in parts),
        )


def cases():
    ramp = np.arange(8 * 512 * 512, dtype="u2").reshape(8, 512, 512)
    ramp += np.arange(8, dtype="u2")[:, None, None] * 17
    yield "ramp", ramp
    yield "ramp-delta", np.diff(ramp, axis=-1, prepend=np.zeros_like(ramp[:, :, :1]))
    yield "noise", np.random.default_rng(42).integers(0, 65536, ramp.shape, "u2")
    stack = Path("../stackProcessing/tmp/benchmarks/input/UInt16_512x512x64")
    if stack.exists():
        yield "stack", np.stack([tf.imread(f) for f in sorted(stack.glob("*.tiff"))[:8]])
    fly = Path("../qim3d/qim3d/examples/fly_150x256x256.tif")
    if fly.exists():
        data = tf.imread(fly, key=range(64), maxworkers=1)
        yield "fly", data
        yield "fly-delta", np.diff(data, axis=-1, prepend=np.zeros_like(data[:, :, :1]))


if __name__ == "__main__":
    print("fixture,block_bytes,route,level,encoded_bytes,first_ms,warm_ms,median_ms,MiB_s")
    with tempfile.TemporaryDirectory() as tmp:
        for name, data in cases():
            for n in (65536, 262144):
                compare(name, data, n, Path(tmp))
