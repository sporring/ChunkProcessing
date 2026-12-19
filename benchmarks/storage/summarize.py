"""Report first and warmed timings from validated storage worker CSVs."""
import argparse
import csv
from collections import defaultdict
from statistics import median


def summarize(files):
    cases = defaultdict(dict)
    for file in files:
        with open(file, encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                key = tuple(row[name] for name in
                            ("format", "shape_zyx", "block_zyx", "codec", "backend"))
                sample = row["operation"], int(row["trial"])
                if sample in cases[key]:
                    raise ValueError(f"Duplicate sample {key} {sample}")
                cases[key][sample] = row
    if not cases:
        raise ValueError("No measurements")
    group = None
    for key, data in sorted(cases.items()):
        fmt, shape, block, codec, backend = key
        operations = ("read", "write", "copy")
        n = len(data) // len(operations)
        if n < 2 or set(data) != {(op, i) for op in operations for i in range(n)}:
            raise ValueError(f"Need first and warmed trials for each operation in {key}")
        if group != key[:3]:
            group = key[:3]
            print(f"\n### {fmt.upper()} {shape} with {block} blocks\n")
            print("| Codec | Worker | Read ms | Write ms | Copy ms | Copy MiB/s | RSS MiB | Managed MiB/copy |")
            print("|---|---|---:|---:|---:|---:|---:|---:|")

        def warm(op, column):
            return median(int(data[op, i][column]) for i in range(1, n))

        times = [f"{int(data[op, 0]['ns'])/1e6:.2f} / {warm(op, 'ns')/1e6:.2f}"
                 for op in operations]
        probe = data["copy", 0]
        mib = int(probe["logical_bytes"]) / 2**20
        throughput = mib * 1e9 / warm("copy", "ns")
        peak = int(probe["peak_rss_bytes"]) / 2**20
        alloc = (f"{warm('copy', 'managed_allocated_bytes') / 2**20:.2f}"
                 if probe["managed_allocated_bytes"] else "—")
        columns = [codec, f"`{backend}`", *times, f"{throughput:.1f}",
                   f"{peak:.1f}" if peak else "—", alloc]
        print("| " + " | ".join(columns) + " |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+")
    summarize(parser.parse_args().files)
