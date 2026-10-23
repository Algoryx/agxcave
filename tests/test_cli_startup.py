"""Check backend import isolation in fresh processes, independent of test import order."""

import subprocess
import sys
from pathlib import Path
from textwrap import dedent

import pytest


@pytest.mark.parametrize(
    ("entry_point", "arguments", "help_option"),
    [
        ("cli", ["--help"], "list-tasks"),
        ("cli", ["play", "sb3", "--help"], "--deterministic"),
        ("cli", ["play", "lerobot", "--help"], "--task-prompt"),
        ("cli", ["play-async", "--help"], "lerobot"),
        ("cli", ["play-async", "lerobot", "--help"], "server"),
        ("cli", ["play-async", "lerobot", "server", "--help"], "--obs-queue-timeout"),
        ("cli", ["play-async", "lerobot", "client", "--help"], "--server-address"),
        ("lerobot-cli", ["--help"], "--task-prompt"),
        ("saferl", ["--help"], "--algorithm"),
    ],
)
def test_playback_help_does_not_import_lerobot(entry_point: str, arguments: list[str], help_option: str):
    # Other tests import LeRobot themselves, so an in-process sys.modules check
    # would not detect whether CLI registration accidentally loads it again.
    script = dedent(
        """
        import importlib.abc
        import runpy
        import sys

        entry_point = sys.argv[1]

        class RejectLeRobot(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if (
                    fullname == "lerobot"
                    or fullname.startswith("lerobot.")
                    or fullname == "agxcave.agxrl.lerobot"
                    or fullname == "agxcave.cli.play.play_lerobot_impl"
                    or fullname == "agxcave.cli.play_async.play_lerobot_async_impl"
                    or fullname == "agxcave.cli.play_async.serve_lerobot_async_impl"
                ):
                    raise ImportError(f"Unexpected LeRobot startup import: {fullname}")
                if entry_point == "lerobot-cli" and fullname.split(".")[0] in {"numpy", "torch", "agx", "agxSDK", "agxOSG"}:
                    raise ImportError(f"Unexpected playback dependency during parser registration: {fullname}")

        sys.meta_path.insert(0, RejectLeRobot())
        sys.argv = ["agxcave", *sys.argv[2:]]
        try:
            if entry_point == "cli":
                from agxcave.cli.cli import main
                main()
            elif entry_point == "lerobot-cli":
                import argparse
                from agxcave.cli.play.play_lerobot_cli import configure_parser
                parser = argparse.ArgumentParser()
                configure_parser(parser.add_subparsers(dest="source", required=True))
                parser.parse_args(["lerobot", *sys.argv[1:]])
            else:
                runpy.run_path("scripts/reinforcement_learning/saferl/play.py", run_name="__main__")
        except SystemExit as error:
            if error.code not in (None, 0):
                raise
        else:
            raise AssertionError("The help command did not exit")

        unexpected = [
            name for name in sys.modules
            if name.split(".")[0] in {"lerobot", "transformers", "diffusers"}
            or name == "agxcave.agxrl.lerobot"
            or name.startswith("agxcave.agxrl.lerobot.")
            or name == "agxcave.cli.play.play_lerobot_impl"
        ]
        assert not unexpected, f"Unexpected backend dependencies: {unexpected}"
        """
    )
    result = subprocess.run(
        [sys.executable, "-B", "-c", script, entry_point, *arguments],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert help_option in result.stdout
