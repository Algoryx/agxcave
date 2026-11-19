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
    script = dedent(
        """
        import importlib.abc
        import sys

        class RejectAGX(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if (
                    fullname.split(".")[0].startswith("agx") and not fullname.startswith("agxcave")
                    or fullname in {"agxcave.agxtasks", "agxcave.agxenvs"}
                    or fullname == "agxcave.agxrl.lerobot.agxcave_robot"
                ):
                    raise ImportError(f"Policy server tried to import an AGX dependency: {fullname}")

        sys.meta_path.insert(0, RejectAGX())

        import grpc

        original_server = grpc.server
        started = []

        def create_server(*args, **kwargs):
            server = original_server(*args, **kwargs)
            # Bind a free port while exercising the real gRPC service and CLI.
            original_bind = server.add_insecure_port
            server.add_insecure_port = lambda address: original_bind("127.0.0.1:0")
            original_start = server.start

            def start():
                original_start()
                started.append(server)

            def wait_for_termination():
                server.stop(grace=0).wait(timeout=10)

            server.start = start
            server.wait_for_termination = wait_for_termination
            return server

        grpc.server = create_server

        from agxcave.cli.cli import main

        sys.argv = ["agxcave", "play-async", "lerobot", "server", "--host", "127.0.0.1"]
        main()
        assert len(started) == 1
        from lerobot.async_inference import helpers
        from lerobot.async_inference.policy_server import PolicyServer
        from agxcave.agxrl.lerobot.async_inference import prepare_raw_observation
        assert helpers.prepare_raw_observation is prepare_raw_observation
        assert PolicyServer._predict_action_chunk._agxcave_episode_patch
        print("Server started without AGX")
        """
    )
    # Remove both AGX's environment variable and its Python/native library paths.
    environment = {key: value for key, value in os.environ.items() if not key.startswith("AGX")}
    environment.pop("PYTHONPATH", None)
    environment.pop("LD_LIBRARY_PATH", None)
    result = subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "Server started without AGX" in result.stdout
    assert list((tmp_path / "logs").glob("policy_server_*.log"))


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
