"""Async playback routing and server configuration."""

import argparse
import sys
from types import ModuleType
from unittest.mock import Mock

import pytest

from agxcave.cli.play_async import play_async_cli


@pytest.mark.parametrize("arguments", [[], ["lerobot"]])
def test_async_playback_requires_framework_and_role(arguments):
    parser = play_async_cli.configure_parser(argparse.ArgumentParser())
    with pytest.raises(SystemExit):
        parser.parse_args(arguments)


@pytest.mark.parametrize("role", ["server", "client"])
def test_cli_dispatches_async_role_and_forwards_agx_arguments(monkeypatch, role):
    from agxcave.cli import cli

    runtime = ModuleType(f"agxcave.cli.play_async.{role}_lerobot_async_impl")
    run = Mock()
    if role == "server":
        runtime_name = "agxcave.cli.play_async.serve_lerobot_async_impl"
        monkeypatch.setattr(runtime, "run_server", run, raising=False)
        options = ["--host", "0.0.0.0", "--port", "9090"]
    else:
        runtime_name = "agxcave.cli.play_async.play_lerobot_async_impl"
        monkeypatch.setattr(runtime, "run_client", run, raising=False)
        options = ["agxcave/task", "checkpoint", "--server-address", "localhost:9090", "--", "--window", "800", "600"]
    monkeypatch.setitem(sys.modules, runtime_name, runtime)
    monkeypatch.setattr(sys, "argv", ["agxcave", "play-async", "lerobot", role, *options])

    cli.main()

    run.assert_called_once()
    args = run.call_args.args[0]
    assert args.command == "play-async"
    assert args.source == "lerobot"
    assert args.role == role
    if role == "server":
        assert args.host == "0.0.0.0"
        assert args.port == 9090
    else:
        assert args.task == "agxcave/task"
        assert args.server_address == "localhost:9090"
        assert args.agx_args == ["--window", "800", "600"]


@pytest.mark.parametrize(
    "options, expected",
    [
        ([], {"host": "localhost", "port": 8080, "fps": 30, "inference_latency": 1 / 30, "obs_queue_timeout": 2}),
        (
            [
                "--host",
                "0.0.0.0",
                "--port",
                "9090",
                "--fps",
                "50",
                "--inference-latency",
                "0.1",
                "--obs-queue-timeout",
                "3",
            ],
            {"host": "0.0.0.0", "port": 9090, "fps": 50, "inference_latency": 0.1, "obs_queue_timeout": 3},
        ),
    ],
)
def test_async_server_applies_patches_before_serving(monkeypatch, options, expected):
    from agxcave.cli.play_async import serve_lerobot_async_impl as implementation

    calls = Mock()
    monkeypatch.setattr(implementation, "patch_lerobot_async_observation_conversion", calls.observations)
    monkeypatch.setattr(implementation, "patch_lerobot_async_episode_lifecycle", calls.episodes)
    monkeypatch.setattr(implementation, "serve", calls.serve)
    args = play_async_cli.configure_parser(argparse.ArgumentParser()).parse_args(["lerobot", "server", *options])

    args.func(args)

    cfg = calls.serve.call_args.args[0]
    assert vars(cfg) == expected
    assert [call[0] for call in calls.mock_calls] == ["observations", "episodes", "serve"]
