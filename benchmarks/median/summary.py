"""Print warm medians from the two trial CSVs. No dependency on either host."""

import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median


def load(path):
    results = defaultdict(dict)
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["case"], row["bits"], row["mode"], row["k"]
            method = row.get("method", "matlab")
            trial = int(row["trial"])
            assert int(row.get("allocs", 0)) == 0
            samples = results[key].setdefault(method, {})
            assert trial not in samples
            samples[trial] = float(row["ns_per_voxel"])
    for methods in results.values():
        for samples in methods.values():
            assert set(samples) == set(range(7))
    return results


def main(root):
    rust = load(root / "trial.csv")
    assert len(rust) == 60
    if (root / "matlab.csv").exists():
        matlab = load(root / "matlab.csv")
        assert set(matlab) == {k for k in rust if not k[0].startswith("wide")}
        for key, methods in matlab.items():
            rust[key].update(methods)
    names = [
        "select",
        "network",
        "faces",
        "compact",
        "col16",
        "col64",
        "col128",
        "matlab",
    ]
    print("case bits border K", *names, "candidate speedup")
    for key, methods in rust.items():
        values = {m: median(s[i] for i in range(2, 7)) for m, s in methods.items()}
        candidate = (
            "network" if key[3] == "3" else "col64" if key[1] == "8" else "faces"
        )
        ratio = values["select"] / values[candidate]
        print(
            *key,
            *(f"{values[m]:.1f}" if m in values else "-" for m in names),
            candidate,
            f"{ratio:.2f}x",
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "m1")
