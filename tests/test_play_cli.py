import argparse
from types import SimpleNamespace
from typing import cast
import warnings

import pytest
from stable_baselines3.common.vec_env import DummyVecEnv

from agxcave.cli.play.play_cli import configure_parser
from agxcave.cli.play.play_sb3_cli import _build_vec_normalized_env
from agxcave.agxenvs.utils.parse_cfg import _resolve_entry_point


@pytest.mark.parametrize(
    ("arguments", "command_device"),
    [
        (["agxcave/Task-v0", "run-001"], None),
        (["agxcave/Task-v0", "run-001", "--command-device", "keyboard"], "keyboard"),
    ],
)
def test_play_command_device_is_optional(arguments, command_device):
    args = configure_parser(argparse.ArgumentParser()).parse_args(["sb3", *arguments])

    assert args.command_device == command_device


def test_franka_sb3_config_can_be_loaded_without_saferl():
    config = _resolve_entry_point("agxcave.agxtasks.manipulation.lift.config.franka.agents:sb3_ppo_cfg.yaml")

    assert config["experiment_name"] == "franka_lift"


def test_play_warns_when_vec_normalize_and_agent_config_differ(monkeypatch):
    vec_normalize = SimpleNamespace(norm_obs=True, norm_reward=True, training=True)
    agent_cfg = {"normalize_obs": True, "normalize_rewards": False}

    monkeypatch.setattr(
        "agxcave.cli.play.play_sb3_cli.VecNormalize.load",
        lambda _path, _env: vec_normalize,
    )

    with pytest.warns(RuntimeWarning, match="normalize_rewards is False in agent config but True in VecNormalize"):
        result = _build_vec_normalized_env(
            cast(DummyVecEnv, object()),
            "run/vec_normalize.pkl",
            agent_cfg,
        )

    assert result is vec_normalize
    assert not result.training


def test_play_does_not_warn_when_vec_normalize_matches_agent_config(monkeypatch):
    vec_normalize = SimpleNamespace(norm_obs=True, norm_reward=False, training=True)
    agent_cfg = {"normalize_obs": True, "normalize_rewards": False}

    monkeypatch.setattr(
        "agxcave.cli.play.play_sb3_cli.VecNormalize.load",
        lambda _path, _env: vec_normalize,
    )

    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        _build_vec_normalized_env(
            cast(DummyVecEnv, object()),
            "run/vec_normalize.pkl",
            agent_cfg,
        )

    assert not caught_warnings
