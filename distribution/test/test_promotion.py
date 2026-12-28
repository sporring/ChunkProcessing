"""Portable negative cases for Linux repair and the manual promotion boundary."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from packages import PYTHON_VERSION, STORAGE, VERSION, asset, module, wheel
from promotion import authorize, check_run, main


class Release(unittest.TestCase):
    repo = "sporring/ChunkProcessing"
    sha = "a" * 40

    def setUp(self):
        self.run_data = {
            "id": 42,
            "repository": {"full_name": self.repo},
            "head_repository": {"full_name": self.repo},
            "event": "push",
            "head_branch": "main",
            "path": ".github/workflows/packages.yml",
            "head_sha": self.sha,
            "status": "completed",
            "conclusion": "success",
        }

    def test_run_identity(self):
        run, repo, sha = self.run_data, self.repo, self.sha
        check_run(run, "42", repo, sha)
        check_run(dict(run, event="workflow_dispatch"), "42", repo, sha)
        for key, bad in {
            "id": 43,
            "repository": {"full_name": "other/repo"},
            "head_repository": {"full_name": "other/fork"},
            "event": "pull_request",
            "head_branch": "other",
            "path": ".github/workflows/rust.yml",
            "head_sha": "b" * 40,
            "status": "queued",
            "conclusion": "failure",
        }.items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_run(dict(run, **{key: bad}), "42", repo, sha)
        with self.assertRaises(ValueError):
            check_run(
                dict(run, head_sha="local-working-tree"),
                "42",
                repo,
                "local-working-tree",
            )

    def test_explicit_intent(self):
        for registry in ("pypi", "nuget"):
            self.assertFalse(authorize(registry, "", "1"))
            self.assertTrue(authorize(registry, f"PUBLISH {registry} {VERSION}", "1"))
            for bad in ("yes", "PUBLISH", f"PUBLISH {registry} 0.0.0"):
                with self.assertRaises(ValueError):
                    authorize(registry, bad, "1")
            with self.assertRaises(ValueError):
                authorize(registry, f"PUBLISH {registry} {VERSION}", "2")
        with self.assertRaises(ValueError):
            authorize("nuget", f"PUBLISH pypi {VERSION}", "1")
        with self.assertRaises(ValueError):
            authorize("other", "", "1")

    def test_first_release_confirmation(self):
        for scope in ("core", "storage"):
            confirmation = f"PUBLISH pypi {scope} {VERSION}"
            self.assertFalse(authorize("pypi", "", "1", scope))
            self.assertTrue(authorize("pypi", confirmation, "1", scope))
            with self.assertRaises(ValueError):
                authorize("pypi", confirmation, "2", scope)
            with self.assertRaises(ValueError):
                authorize("pypi", confirmation, "1", "all")
            with self.assertRaises(ValueError):
                authorize("pypi", f"PUBLISH pypi {VERSION}", "1", scope)
            with self.assertRaises(ValueError):
                authorize("nuget", "", "1", scope)
        with self.assertRaises(ValueError):
            authorize("pypi", "", "1", "unknown")

    def test_dispatch_defaults_to_no_publication(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "run.json"
            run.write_text(json.dumps(self.run_data), encoding="utf-8")
            output = Path(tmp) / "output"
            env = {
                "GITHUB_EVENT_NAME": "workflow_dispatch",
                "GITHUB_REF": "refs/heads/main",
                "GITHUB_SHA": self.sha,
                "GITHUB_REPOSITORY": self.repo,
                "GITHUB_RUN_ATTEMPT": "1",
                "GITHUB_OUTPUT": str(output),
                "RUN_ID": "42",
                "REGISTRY": "pypi",
            }
            with (
                patch.dict(os.environ, env, clear=True),
                patch.object(
                    sys, "argv", ["promotion.py", str(run), "feed", "selected"]
                ),
                patch("promotion.stage", return_value=["pypi"]) as stage,
            ):
                for key, bad in (
                    ("GITHUB_EVENT_NAME", "push"),
                    ("GITHUB_REF", "refs/heads/other"),
                ):
                    with (
                        patch.dict(os.environ, {key: bad}),
                        self.assertRaises(SystemExit),
                    ):
                        main()
                stage.assert_not_called()
                self.assertFalse(output.exists())
                with patch.dict(os.environ, {"SCOPE": "core"}):
                    main()
                stage.assert_called_once_with(
                    Path("feed"), Path("selected"), self.sha, "pypi", "core"
                )
                self.assertEqual(
                    output.read_text(encoding="utf-8").splitlines(),
                    ["publish=false", 'targets=["pypi"]'],
                )


class Linux(unittest.TestCase):
    def test_repair(self):
        from build import repair_linux

        for c in ("core", *STORAGE):
            with self.subTest(c=c), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                original = root / f"{module(c)}-{PYTHON_VERSION}-py3-none-linux_x86_64.whl"
                dest = root / "dist"
                dest.mkdir()
                expected = dest / wheel(c, "linux-x64")
                self.assertEqual(
                    expected.name,
                    f"{module(c)}-{PYTHON_VERSION}-py3-none-manylinux_2_35_x86_64.whl",
                )

                def fixture(
                    path,
                    native=b"unchanged",
                    extra=False,
                    tag="manylinux_2_35_x86_64",
                    c=c,
                ):
                    with ZipFile(path, "w") as whl:
                        whl.writestr(f"{module(c)}/{asset(c, 'linux-x64')}", native)
                        whl.writestr(
                            f"{module(c)}-{PYTHON_VERSION}.dist-info/WHEEL",
                            f"Tag: py3-none-{tag}\n",
                        )
                        if extra:
                            whl.writestr("grafted.libs/libexample.so.1", b"unreviewed")

                fixture(original, tag="linux_x86_64")
                with patch("build.run") as run:
                    with self.assertRaises(ValueError):
                        repair_linux(c, original, dest)
                    fixture(expected)
                    repair_linux(c, original, dest)
                    self.assertTrue(
                        any(
                            "repair" in call.args
                            and "--only-plat" in call.args
                            and "manylinux_2_35_x86_64" in call.args
                            for call in run.call_args_list
                        )
                    )
                    for invalid in (
                        {"native": b"modified"},
                        {"extra": True},
                        {"tag": "linux_x86_64"},
                    ):
                        fixture(expected, **invalid)
                        with self.assertRaises(ValueError):
                            repair_linux(c, original, dest)
