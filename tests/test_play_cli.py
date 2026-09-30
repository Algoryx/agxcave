import argparse
from types import SimpleNamespace
from typing import cast
import warnings

import pytest
import yaml
from stable_baselines3.common.vec_env import DummyVecEnv

from agxcave.cli import train_cli
from agxcave.cli.play.play_cli import configure_parser
from agxcave.cli.play import play_sb3_cli
from agxcave.cli.play.play_sb3_cli import _build_vec_normalized_env, _load_play_agent_cfg, _resolve_model_path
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


@pytest.mark.parametrize(
    ("arguments", "deterministic"),
    [
        (["agxcave/Task-v0", "run-001"], True),
        (["agxcave/Task-v0", "run-001", "--deterministic"], True),
        (["agxcave/Task-v0", "run-001", "--no-deterministic"], False),
    ],
)
def test_play_deterministic_option_can_be_enabled_or_disabled(arguments, deterministic):
    args = configure_parser(argparse.ArgumentParser()).parse_args(["sb3", *arguments])

    assert args.deterministic is deterministic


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


def test_play_reports_missing_model_path(tmp_path):
    missing_model_path = tmp_path / "missing-model.zip"

    with pytest.raises(FileNotFoundError, match="Model file not found"):
        _resolve_model_path(str(missing_model_path))


def test_play_loads_agent_config_saved_with_model(tmp_path, capsys):
    model_path = tmp_path / "final_model.zip"
    saved_agent_cfg = {"normalize_obs": True, "seed": 7}
    with open(tmp_path / "agent.yaml", "w", encoding="utf-8") as handle:
        yaml.safe_dump(saved_agent_cfg, handle)

    agent_cfg = _load_play_agent_cfg(str(model_path), {"normalize_obs": False}, "agxcave/Task-v0")

    assert agent_cfg == saved_agent_cfg
    assert f"Using agent config: {tmp_path / 'agent.yaml'}" in capsys.readouterr().out


def test_play_falls_back_to_registered_agent_config_without_saved_agent_config(tmp_path, capsys):
    registered_agent_cfg = {"normalize_obs": False}

    agent_cfg = _load_play_agent_cfg(str(tmp_path / "final_model.zip"), registered_agent_cfg, "agxcave/Task-v0")

    assert agent_cfg is registered_agent_cfg
    assert "Using registered task agent config for agxcave/Task-v0" in capsys.readouterr().out


class _FinishedPlayEnv:
    def __init__(self):
        self.closed = False

    def reset(self):
        return object()

    def step(self, _action):
        return object(), 0.0, True, {}

    def close(self):
        self.closed = True


class _FinishedPolicy:
    def predict(self, _observation, deterministic):
        assert deterministic
        return object(), None


@pytest.mark.parametrize("normalize_obs", [True, False])
def test_play_loads_vec_normalize_only_when_configured(monkeypatch, tmp_path, normalize_obs):
    """Playback uses saved normalization statistics only when the agent requires them."""
    model_path = tmp_path / "final_model.zip"
    model_path.touch()
    env = _FinishedPlayEnv()
    loaded_vec_normalize_paths = []

    monkeypatch.setattr(play_sb3_cli, "build_agx_args", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(play_sb3_cli, "_resolve_model_path", lambda _path: str(model_path))
    monkeypatch.setattr(play_sb3_cli, "_load_play_agent_cfg", lambda *_args: {"normalize_obs": normalize_obs})
    monkeypatch.setattr(play_sb3_cli.gym, "make", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(play_sb3_cli, "EpisodeStatsWrapper", lambda wrapped_env: wrapped_env)
    monkeypatch.setattr(play_sb3_cli, "KeyBoardListenerWrapper", lambda wrapped_env: wrapped_env)
    monkeypatch.setattr(play_sb3_cli, "optional_realtime_wrapper", lambda wrapped_env, **_kwargs: wrapped_env)
    monkeypatch.setattr(play_sb3_cli, "realtime_from_args", lambda _args: False)
    monkeypatch.setattr(play_sb3_cli, "DummyVecEnv", lambda _env_fns: env)
    monkeypatch.setattr(play_sb3_cli.PPO, "load", lambda _path, **_kwargs: _FinishedPolicy())

    def build_vec_normalized_env(wrapped_env, path, _agent_cfg):
        assert wrapped_env is env
        loaded_vec_normalize_paths.append(path)
        return env

    monkeypatch.setattr(play_sb3_cli, "_build_vec_normalized_env", build_vec_normalized_env)
    if normalize_obs:
        expected_path = str(tmp_path / "vec_normalize.pkl")
        monkeypatch.setattr(play_sb3_cli, "_required_vec_normalize_path", lambda _path: expected_path)
    else:
        monkeypatch.setattr(
            play_sb3_cli,
            "_required_vec_normalize_path",
            lambda _path: pytest.fail("VecNormalize must not load when normalize_obs is false."),
        )

    env_cfg = SimpleNamespace(sim=SimpleNamespace(headless=True))
    args_cli = SimpleNamespace(
        task="agxcave/Task-v0",
        command_device=None,
        agx_args=[],
        rcs=False,
        model_path=str(model_path),
        video=False,
        num_episodes=1,
        device="cpu",
        deterministic=True,
    )

    play_sb3_cli._run_play(env_cfg, {"normalize_obs": normalize_obs}, args_cli)

    assert loaded_vec_normalize_paths == ([str(tmp_path / "vec_normalize.pkl")] if normalize_obs else [])
    assert env.closed


def test_training_saves_agent_and_environment_configs(tmp_path):
    env_cfg = SimpleNamespace(to_dict=lambda: {"sim": {"headless": True}})
    agent_cfg = {"normalize_obs": False, "seed": 7}

    train_cli._save_resolved_configs(str(tmp_path), env_cfg, agent_cfg)

    with open(tmp_path / "agent.yaml", encoding="utf-8") as handle:
        assert yaml.safe_load(handle) == agent_cfg
    with open(tmp_path / "env.yaml", encoding="utf-8") as handle:
        assert yaml.safe_load(handle) == {"sim": {"headless": True}}
