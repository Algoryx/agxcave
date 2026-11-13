"""Tests for SB3 training device precedence."""

from types import SimpleNamespace

import pytest

from agxcave.cli import train_impl
from agxcave.cli.train_cli import configure_parser


class _StopAfterResolvedConfigSaved(RuntimeError):
    """Stops training after capturing its resolved agent configuration."""

    def __init__(self, agent_cfg: dict):
        self.agent_cfg = agent_cfg


@pytest.mark.parametrize(
    ("cli_args", "configured_device", "expected_device"),
    [
        ([], "cuda", "cuda"),
        (["--device", "cpu"], "cuda", "cpu"),
        (["--device", "cuda"], "cpu", "cuda"),
    ],
    ids=["config-default", "cpu-cli-override", "cuda-cli-override"],
)
def test_device_uses_config_unless_overridden(monkeypatch, cli_args, configured_device, expected_device):
    """The CLI leaves device selection to config unless the flag is supplied."""

    def capture_resolved_config(_log_dir, _env_cfg, resolved_agent_cfg):
        raise _StopAfterResolvedConfigSaved(resolved_agent_cfg)

    monkeypatch.setattr(train_impl, "setup_training_directory", lambda: "agxcave_outputs/sb3/device-test")
    monkeypatch.setattr(train_impl, "_save_resolved_configs", capture_resolved_config)

    args_cli = configure_parser().parse_args(["Task-v0", *cli_args])
    env_cfg = SimpleNamespace(sim=SimpleNamespace(headless=False, render_interval=None))
    agent_cfg = {
        "seed": 1,
        "num_envs": 1,
        "device": configured_device,
        "total_timesteps": 1,
        "experiment_name": "device-test",
    }

    with pytest.raises(_StopAfterResolvedConfigSaved) as captured:
        train_impl._run_sb3_training(env_cfg, agent_cfg, args_cli)

    assert captured.value.agent_cfg["device"] == expected_device
