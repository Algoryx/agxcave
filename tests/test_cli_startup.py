"""Check backend import isolation in fresh processes, independent of test import order."""

import os
import subprocess
import sys
from pathlib import Path
from textwrap import dedent
from types import ModuleType
from unittest.mock import Mock

import pytest


@pytest.mark.parametrize(
    ("entry_point", "arguments", "help_option"),
    [
        ("cli", ["--help"], "list-tasks"),
        ("cli", ["train", "--help"], "--num-envs"),
        ("cli", ["random-agent", "--help"], "--num-episodes"),
        ("cli", ["zero-agent", "--help"], "--num-episodes"),
        ("cli", ["play", "sb3", "--help"], "--deterministic"),
        ("cli", ["play", "lerobot", "--help"], "--task-prompt"),
        ("cli", ["play-async", "--help"], "lerobot"),
        ("cli", ["play-async", "lerobot", "--help"], "server"),
        ("cli", ["play-async", "lerobot", "server", "--help"], "--config"),
        ("cli", ["play-async", "lerobot", "client", "--help"], "--endpoint"),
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
                    or fullname == "agxcave.cli.train_impl"
                    or fullname == "agxcave.cli.agent_impl"
                    or fullname == "agxcave.cli.play.play_sb3_impl"
                ):
                    raise ImportError(f"Unexpected LeRobot startup import: {fullname}")
                if entry_point != "saferl" and (
                    fullname.split(".")[0].startswith("agx") and not fullname.startswith("agxcave")
                    or fullname in {"agxcave.agxtasks", "agxcave.agxenvs"}
                ):
                    raise ImportError(f"Unexpected AGX dependency during parser registration: {fullname}")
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


def test_async_policy_server_starts_without_agx(tmp_path):
    from lerobot.inference import FeatureSpec
    from agxcave.agxrl.lerobot.remote_contract import save_server_config
    from lerobot_remote_helpers import contract, save_act_checkpoint

    model = tmp_path / "model"
    save_act_checkpoint(model)
    config = contract()
    config.model.repo_or_path = str(model)
    config.zenoh.listen_endpoints = ["tcp/127.0.0.1:0"]
    config.features.append(
        FeatureSpec("observation.environment_state", (2,), "float32", names=("object", "target"), semantics="task-v1")
    )
    config_path = tmp_path / "server.yaml"
    save_server_config(config, config_path)
    script = dedent(
        """
        import importlib.abc
        import sys
        from threading import Timer

        class RejectAGX(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if (
                    fullname.split(".")[0].startswith("agx") and not fullname.startswith("agxcave")
                    or fullname in {"agxcave.agxtasks", "agxcave.agxenvs"}
                    or fullname == "agxcave.agxrl.lerobot.agxcave_robot"
                ):
                    raise ImportError(f"Policy server tried to import an AGX dependency: {fullname}")

        sys.meta_path.insert(0, RejectAGX())
        # Let the production server module initialize its dependencies before patching the serve loop.
        import agxcave.cli.play_async.serve_lerobot_async_impl
        from lerobot.remote_inference import PolicyServer
        original_serve = PolicyServer.serve
        started = []
        def bounded_serve(self):
            timer = Timer(1, self.stop)
            timer.start()
            try:
                started.append(self)
                return original_serve(self)
            finally:
                timer.cancel()
        PolicyServer.serve = bounded_serve
        from agxcave.cli.cli import main
        sys.argv = ["agxcave", "play-async", "lerobot", "server", "--config", sys.argv[1]]
        main()
        assert len(started) == 1
        print("Server started without AGX")
        """
    )
    environment = {key: value for key, value in os.environ.items() if not key.startswith("AGX")}
    environment.pop("PYTHONPATH", None)
    environment.pop("LD_LIBRARY_PATH", None)
    environment.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    result = subprocess.run(
        [sys.executable, "-B", "-c", script, str(config_path)],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Server started without AGX" in result.stdout
    assert "Policy server ready" in result.stderr + result.stdout


@pytest.mark.parametrize(
    "arguments, module_name, entry_point",
    [
        (["train", "agxcave/task"], "agxcave.cli.train_impl", "main"),
        (["random-agent", "agxcave/task"], "agxcave.cli.agent_impl", "run_agent"),
        (["zero-agent", "agxcave/task"], "agxcave.cli.agent_impl", "run_agent"),
        (["play", "sb3", "agxcave/task", "model.zip"], "agxcave.cli.play.play_sb3_impl", "run"),
    ],
)
def test_simulation_commands_dispatch_to_deferred_runtime(monkeypatch, arguments, module_name, entry_point):
    from agxcave.cli.cli import main

    runtime = ModuleType(module_name)
    run = Mock()
    monkeypatch.setattr(runtime, entry_point, run, raising=False)
    monkeypatch.setitem(sys.modules, module_name, runtime)
    monkeypatch.setattr(sys, "argv", ["agxcave", *arguments, "--", "--window", "800", "600"])

    main()

    run.assert_called_once()
    args = run.call_args.args[0]
    assert args.task == "agxcave/task"
    assert args.agx_args == ["--window", "800", "600"]
