"""Restrict the historical experiment to the requested cases, retaining its timers and oracles."""

import sys

from run import B, L, measure


def build():
    source = L.parent / "median"
    driver = (source / "float.rs").read_text()
    edits = [
        (
            "mod float_candidates;",
            f'#[path = "{source}/float_candidates.rs"]\nmod float_candidates;',
        ),
        ("../../crates/chunkprocessing/", f"{L.parents[1]}/crates/chunkprocessing/"),
        ('"normal", "smooth", "repeats", ', ""),
        ("for r in [2, 1, 3]", "for r in [2]"),
        ("if w == 128 {", "if false {"),
        ("let methods: Vec<_> = METHODS", "let mut methods: Vec<_> = METHODS"),
        (
            "assert!(!methods.is_empty());",
            """assert!(!methods.is_empty());
    let offset = env::var("CP_OFFSET").unwrap().parse::<usize>().unwrap() % methods.len();
    methods.rotate_left(offset);""",
        ),
    ]
    for before, after in edits:
        assert driver.count(before) == 1, before
        driver = driver.replace(before, after)
    (B / "plane.rs").write_text(driver)


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build()
    else:
        from run import ENV

        for rep in range(1, 6):
            ENV["CP_OFFSET"] = str(rep - 1)
            for w in (128, 1024)[:: 1 if rep % 2 else -1]:
                fields = ["Baseline", "Library"]
                if w == 128:
                    fields += ["Rolling", "Pivot"]
                measure(
                    f"median-{w}-{rep}", [B / "plane", B / "inputs", str(w), *fields]
                )
