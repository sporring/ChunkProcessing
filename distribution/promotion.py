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


def authorize(registry, confirmation, attempt):
    if registry not in ("pypi", "nuget"):
        raise ValueError("Select exactly one registry")
    if not confirmation:
        return False
    if attempt != "1" or confirmation != f"PUBLISH {registry} {VERSION}":
        raise ValueError(
            "A live release needs a new dispatch and exact registry/version confirmation"
        )
    return True


def stage(feed, output, sha, registry):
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
    selected = {"pypi": wheels, "nuget": packages}[registry]
    output.mkdir()
    for name in sorted(selected):
        shutil.copyfile(feed / name, output / name)
        print(name)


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
    check_run(
        json.loads(args.run.read_bytes()), env["RUN_ID"], env["GITHUB_REPOSITORY"], sha
    )
    live = authorize(registry, env.get("CONFIRM", ""), env["GITHUB_RUN_ATTEMPT"])
    stage(args.feed, args.output, sha, registry)
    print(f"Verified {VERSION} at {sha} for {registry}. Publication requested: {live}")
    with open(env["GITHUB_OUTPUT"], "a", encoding="utf-8") as outputs:
        print(f"publish={str(live).lower()}", file=outputs)


if __name__ == "__main__":
    main()
