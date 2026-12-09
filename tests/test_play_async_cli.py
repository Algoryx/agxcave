"""Async playback routing and server configuration."""

import argparse
import sys
from types import ModuleType
from pathlib import Path

from lerobot_remote_helpers import contract
from unittest.mock import Mock

import pytest

from agxcave.cli.play_async import play_async_cli


@pytest.mark.parametrize("arguments", [[], ["lerobot"]])
def test_async_playback_requires_framework_and_role(arguments):
    parser = play_async_cli.configure_parser(argparse.ArgumentParser())
    with pytest.raises(SystemExit):
        parser.parse_args(arguments)


@pytest.mark.parametrize("role", ["server", "client"])
@pytest.mark.parametrize("use_default_path", [False, True])
def test_cli_dispatches_async_role_and_forwards_agx_arguments(monkeypatch, role, use_default_path):
    from agxcave.cli import cli

    runtime = ModuleType(f"agxcave.cli.play_async.{role}_lerobot_async_impl")
    run = Mock()
    if role == "server":
        runtime_name = "agxcave.cli.play_async.serve_lerobot_async_impl"
        monkeypatch.setattr(runtime, "run_server", run, raising=False)
        options = ([] if use_default_path else ["--config", "server.yaml"]) + [
            "--model",
            "checkpoint",
            "--device",
            "cpu",
        ]
    else:
        runtime_name = "agxcave.cli.play_async.play_lerobot_async_impl"
        monkeypatch.setattr(runtime, "run_client", run, raising=False)
        options = [
            "agxcave/task",
            "test",
            *([] if use_default_path else ["--contract", "server.yaml"]),
            "--endpoint",
            "tcp/localhost:9090",
            "--",
            "--window",
            "800",
            "600",
        ]
    monkeypatch.setitem(sys.modules, runtime_name, runtime)
    monkeypatch.setattr(sys, "argv", ["agxcave", "play-async", "lerobot", role, *options])

    cli.main()

    run.assert_called_once()
    args = run.call_args.args[0]
    assert args.command == "play-async"
    assert args.source == "lerobot"
    assert args.role == role
    if role == "server":
        assert args.config == Path("deployment.yaml" if use_default_path else "server.yaml")
        assert args.model == "checkpoint" and args.device == "cpu"
    else:
        assert args.task == "agxcave/task"
        assert args.contract == Path("deployment.yaml" if use_default_path else "server.yaml")
        assert args.endpoint == "tcp/localhost:9090" and args.deployment == "test"
        assert args.agx_args == ["--window", "800", "600"]


@pytest.mark.parametrize(
    "options, expected_model", [([], "unused"), (["--model", "server-model", "--device", "cpu"], "server-model")]
)
def test_async_server_applies_patches_before_serving(monkeypatch, options, expected_model):
    # Native remote serving replaces all legacy server monkey patches.
    from agxcave.cli.play_async import serve_lerobot_async_impl as implementation

    register_plugins = Mock()
    monkeypatch.setattr(implementation, "register_third_party_plugins", register_plugins)

    def load_config(path):
        register_plugins.assert_called_once_with()
        return contract()

    monkeypatch.setattr(implementation, "load_server_config", load_config)
    serve = Mock()
    monkeypatch.setattr(implementation, "serve", serve)
    args = play_async_cli.configure_parser(argparse.ArgumentParser()).parse_args(
        [
            "lerobot",
            "server",
            "--config",
            "server.yaml",
            *options,
        ]
    )
    args.func(args)
    cfg = serve.call_args.args[0]
    assert cfg.model.repo_or_path == expected_model
    assert cfg.deployment == "test" and cfg.execution.supported_modes == ["chunk"]
    assert cfg.features == contract().features
