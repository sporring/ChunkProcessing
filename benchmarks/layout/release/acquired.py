"""CC0 EMD-5880 primary map in stored axis order. No header scaling or conversion."""

import csv
import gzip
import struct
import subprocess

import numpy as np
from record import OUT, RAW, launch, sha, verify_source

source = OUT / "5880.f32"
ref = OUT / "5880.sorted"
result = OUT / "5880.output"


def prepare():
    archive = OUT / "emd_5880.map.gz"
    with gzip.open(archive) as f:
        h = f.read(1024)
        assert struct.unpack_from("<4i", h) == (224, 224, 224, 2)
        assert struct.unpack_from("<3i", h, 64) == (1, 2, 3) and struct.unpack_from(
            "<i", h, 92
        ) == (0,)
        data = f.read()
    assert len(data) == 224**3 * 4
    source.write_bytes(data)
    if (
        sha(source)
        != "38e1e7de38505062d0f232094dbd560282ea0d33aeb2e10898ac0a7e1f3b2e67"
    ):
        raise ValueError("primary volume changed")
    a = np.frombuffer(data, dtype="<f4")
    desc = {
        "dtype": "Float32",
        "side": 224,
        "compressed_sha256": sha(archive),
        "input_sha256": sha(source),
        "nans": np.isnan(a).sum(),
        "infinite": np.isinf(a).sum(),
        "positive_zero": (a.view("<u4") == 0).sum(),
        "negative_zero": (a.view("<u4") == 0x80000000).sum(),
        "minimum": a.min(),
        "maximum": a.max(),
    }
    with (RAW / "acquisition.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=desc, lineterminator="\n")
        w.writeheader()
        w.writerow(desc)
    with (RAW / "pivots.csv").open("w") as f:
        subprocess.run([OUT / "real", "oracle", source, ref], stdout=f, check=True)


def verify(text, kind):
    rows = list(csv.reader(text.splitlines()))
    if len(rows) != 4 or len({r[1] for r in rows}) != 1 or sha(result) != sha(ref):
        raise ValueError("median verification")
    return [
        {
            "warmup": int(i == 0),
            "call_ms": int(ns) / 1e6,
            "calls": 224 if kind == "clipped" else 1,
            "scratch_bytes": 500,
            "checksum": digest,
        }
        for i, (ns, digest) in enumerate(rows)
    ], (
        "full sort total_cmp",
        "four checksums and final SHA256",
        224**3,
        sha(result),
        "EMD-5880",
    )


if __name__ == "__main__":
    verify_source()
    prepare()
    for i in range(3):
        kinds = ["volume", "list", "clipped"]
        for j, k in enumerate(kinds[i:] + kinds[:i]):
            launch(
                "D3",
                "median-5880",
                "rust",
                k,
                224,
                224,
                "",
                i,
                j,
                [OUT / "real", k, source, result],
                verify,
                kind=k,
            )
