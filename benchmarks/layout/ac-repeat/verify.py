"""Check AC data joins and rebuild all summaries without any native dependency."""

import subprocess
import sys
import tempfile
from pathlib import Path

from analyze import HERE, OUT, read


def extra_checks():
    for i in range(1, 6):
        for mode, order, n in [
            ("layout", ["volume", "singleton", "list", "clipped", "packed"], 5),
            ("slabs", ["1", "2", "4", "8", "16", "32"], 6),
        ]:
            for r in read(f"{mode}-{i}"):
                j, k = int(r["position"]), int(r["round"])
                index = (k + j if k <= n else k + n - 1 - j) % n
                assert order[index] == r.get("layout", r.get("count"))
        for w in (128, 1024):
            rows = read(f"median-{w}-{i}")
            methods = ["Baseline", "Library"] + (
                ["Rolling", "Pivot"] if w == 128 else []
            )
            for j, r in enumerate(rows):
                expected = methods[(i - 1 + j + int(r["trial"])) % len(methods)]
                assert r["method"] == expected
    for i in range(1, 4):
        assert (HERE / "raw" / f"matlab-{i}-log.csv").read_text().strip().endswith("1")


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    extra_checks()
    with tempfile.TemporaryDirectory() as work:
        subprocess.run([sys.executable, "-B", HERE / "analyze.py", work], check=True)
        tables = {p.name for p in Path(work).glob("*.csv")}
        assert tables == {p.name for p in OUT.glob("*.csv")}
        for name in sorted(tables):
            assert (Path(work) / name).read_bytes() == (OUT / name).read_bytes(), name
        print(len(tables), "summary CSVs reproduced byte for byte")


if __name__ == "__main__":
    main()
