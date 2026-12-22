"""Validate a completed candidate and stage exact files. No registry access."""

import argparse
import json
import os
import re
import shutil
from pathlib import Path

from packages import STORAGE, TARGETS, VERSION, nuget, wheel
from verify import verify_files

COMPONENTS = ("core", *STORAGE)


def check_run(run, run_id, repository, sha):
    """Match the GitHub API response to this dispatch on the same revision."""
    if not (
        re.fullmatch(r"[0-9a-f]{40}", sha)
        and str(run["id"]) == run_id
        and run["repository"]["full_name"] == repository
        and run["head_repository"]["full_name"] == repository
        and run["path"] == ".github/workflows/packages.yml"
        and run["event"] in ("push", "workflow_dispatch")
        and run["head_branch"] == "main"
        and run["head_sha"] == sha
        and run["status"] == "completed"
        and run["conclusion"] == "success"
    ):
        raise ValueError(
            "Expected a successful Candidate packages run on this main commit"
        )


def components_for(registry, scope):
    if registry not in ("pypi", "nuget"):
        raise ValueError("Select exactly one registry")
    if scope == "all":
        return COMPONENTS
    if registry == "pypi" and scope in ("core", "storage"):
        return ("core",) if scope == "core" else STORAGE
    raise ValueError("Choose all for NuGet, or all, core or storage for PyPI")


def authorize(registry, confirmation, attempt, scope="all"):
    components_for(registry, scope)
    if not confirmation:
        return False
    selection = registry if scope == "all" else f"{registry} {scope}"
    if attempt != "1" or confirmation != f"PUBLISH {selection} {VERSION}":
        raise ValueError(
            "A live release needs a new dispatch and exact registry/scope/version confirmation"
        )
    return True


def stage(feed, output, sha, registry, scope="all"):
    chosen = components_for(registry, scope)
    wheels = {wheel(c, rid) for c in COMPONENTS for rid in TARGETS}
    packages = {nuget(c) for c in COMPONENTS}
    expected = (
        wheels
        | packages
        | {"REVISION", "SHA256SUMS", f"chunkprocessing-{VERSION}-source.zip"}
    )
    if {p.name for p in feed.iterdir()} != expected:
        raise ValueError("Expected the complete verified four-platform feed")
    verify_files(feed, COMPONENTS, TARGETS, installed=False, revision=sha)
    if registry == "pypi":
        folders = {c: "pypi" if c == "core" else f"pypi-{c}" for c in chosen}
        selected = {wheel(c, rid): folders[c] for c in chosen for rid in TARGETS}
        jobs = list(folders.values())
    else:
        selected = dict.fromkeys(packages, "")
        jobs = ["nuget"]
    output.mkdir()
    for name, folder in sorted(selected.items()):
        destination = output / folder / name
        destination.parent.mkdir(exist_ok=True)
        shutil.copyfile(feed / name, destination)
        print(destination.relative_to(output))
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("feed", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    env = os.environ
    if (
        env["GITHUB_REF"] != "refs/heads/main"
        or env["GITHUB_EVENT_NAME"] != "workflow_dispatch"
    ):
        parser.error("Manual dispatch from main required")
    sha = env["GITHUB_SHA"]
    registry = env["REGISTRY"]
    scope = env["SCOPE"]
    check_run(
        json.loads(args.run.read_bytes()), env["RUN_ID"], env["GITHUB_REPOSITORY"], sha
    )
    live = authorize(registry, env.get("CONFIRM", ""), env["GITHUB_RUN_ATTEMPT"], scope)
    jobs = stage(args.feed, args.output, sha, registry, scope)
    print(
        f"Verified {VERSION} at {sha} for {registry} ({scope}). "
        f"Publication requested: {live}"
    )
    with open(env["GITHUB_OUTPUT"], "a", encoding="utf-8") as outputs:
        print(f"publish={str(live).lower()}", file=outputs)
        print(f"targets={json.dumps(jobs)}", file=outputs)


if __name__ == "__main__":
    main()
