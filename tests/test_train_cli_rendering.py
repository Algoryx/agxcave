"""Training rendering flags must reach the saved environment configuration."""

from types import SimpleNamespace

import pytest

from agxcave.agxenvs.sim import SimulationCfg
from agxcave.cli import train_impl
from agxcave.cli.train_cli import configure_parser


class _StopAfterResolvedConfigSaved(RuntimeError):
    pass


@pytest.mark.parametrize(
    ("cli_args", "configured_headless", "expected_headless", "expected_interval"),
    [
        ([], False, False, 1),
        ([], True, True, 1),
        (["--headless"], False, True, 1),
        (["--headless", "--render-interval", "0"], False, True, 0),
        (["--render-interval", "4"], False, False, 4),
    ],
)
def test_train_rendering_flags_reach_resolved_configuration(
    monkeypatch, cli_args, configured_headless, expected_headless, expected_interval
):
    def capture_resolved_config(_log_dir, env_cfg, _agent_cfg):
        assert env_cfg.sim.headless is expected_headless
        assert env_cfg.sim.render_interval == expected_interval
        raise _StopAfterResolvedConfigSaved

    monkeypatch.setattr(train_impl, "setup_training_directory", lambda: "agxcave_outputs/sb3/rendering-test")
    monkeypatch.setattr(train_impl, "_save_resolved_configs", capture_resolved_config)

    args = configure_parser().parse_args(["Task-v0", *cli_args])
    env_cfg = SimpleNamespace(sim=SimulationCfg(headless=configured_headless, render_interval=8))
    agent_cfg = {
        "seed": 1,
        "num_envs": 1,
        "device": "cpu",
        "total_timesteps": 1,
        "experiment_name": "rendering-test",
    }

    with pytest.raises(_StopAfterResolvedConfigSaved):
        train_impl._run_sb3_training(env_cfg, agent_cfg, args)
