"""Regression test for resuming an observation-normalized SB3 checkpoint."""

from types import SimpleNamespace

import pytest

from agxcave.cli import train_impl


class _RawVecEnv:
    """A raw vector environment: it does not normalize observations."""

    def normalize(self, observation: float) -> float:
        return observation


class _Normalizer:
    """Small numeric stand-in for the observation part of VecNormalize."""

    def __init__(self, mean: float, standard_deviation: float):
        self.mean = mean
        self.standard_deviation = standard_deviation

    def normalize(self, observation: float) -> float:
        return (observation - self.mean) / self.standard_deviation


class _StopAfterVecNormalizeLoad(RuntimeError):
    """Stops training once the test has captured VecNormalize.load's input."""

    def __init__(self, path, vec_env):
        self.path = path
        self.vec_env = vec_env


def test_resume_loads_vec_normalize_onto_the_raw_vec_env(monkeypatch):
    """``_run_sb3_training`` must pass raw observations to the restored stats.

    Saved checkpoint statistics have mean 10 and standard deviation 2, so raw
    observation 14 must reach the policy as (14 - 10) / 2 = 2. If a fresh
    normalizer with mean 20 and standard deviation 5 is inserted first, the
    policy receives ((14 - 20) / 5 - 10) / 2 = -5.6 instead.
    """

    # Setup: the raw environment and the two possible normalization states.
    raw_vec_env = _RawVecEnv()
    fresh_vec_normalize = _Normalizer(mean=20, standard_deviation=5)
    saved_vec_normalize = _Normalizer(mean=10, standard_deviation=2)
    raw_observation = 14.0
    create_calls = []

    # Mock only external boundaries: AGX environment creation, SB3's subprocess
    # vector environment, filesystem access, and the load call where execution
    # stops.
    def create_vec_env(env_fns, agent_cfg, normalize_obs):
        create_calls.append(normalize_obs)
        return fresh_vec_normalize if normalize_obs else raw_vec_env

    def capture_vec_normalize_load(path, vec_env):
        raise _StopAfterVecNormalizeLoad(path, vec_env)

    monkeypatch.setattr(train_impl, "create_sb3_env", lambda *args, **kwargs: object())
    monkeypatch.setattr(train_impl.Sb3VecEnvWrapper, "create_vec_env", create_vec_env)
    monkeypatch.setattr(train_impl.VecNormalize, "load", capture_vec_normalize_load)
    monkeypatch.setattr(train_impl, "setup_training_directory", lambda: "agxcave_outputs/sb3/resume-test")
    monkeypatch.setattr(train_impl, "_save_resolved_configs", lambda *args: None)
    monkeypatch.setattr(train_impl, "expected_vec_normalize_path", lambda _checkpoint: "vec_normalize_1_steps.pkl")
    monkeypatch.setattr(train_impl.os.path, "isfile", lambda path: str(path).endswith("vec_normalize_1_steps.pkl"))

    # Setup: a normalized checkpoint is present, without creating any files.
    env_cfg = SimpleNamespace(
        sim=SimpleNamespace(headless=False, render_interval=None),
        to_dict=lambda: {},
    )
    agent_cfg = {
        "seed": 1,
        "num_envs": 1,
        "device": "cpu",
        "total_timesteps": 1,
        "experiment_name": "resume-test",
        "normalize_obs": True,
    }
    args_cli = SimpleNamespace(
        task="Task-v0",
        headless=True,
        render_interval=0,
        num_envs=None,
        device="cpu",
        save_freq=None,
        total_timesteps=None,
        agx_args=[],
        profile_envs=False,
        checkpoint="model_checkpoint_1_steps.zip",
        logger="tensorboard",
        video_freq=0,
        video_episodes=1,
    )

    # Action: run the real training setup until it calls VecNormalize.load.
    with pytest.raises(_StopAfterVecNormalizeLoad) as load_call:
        train_impl._run_sb3_training(env_cfg, agent_cfg, args_cli)

    # Assertions: with a correct resume setup the captured env is raw, so the
    # saved statistics produce 2.0. Current code captures the fresh normalizer
    # and this assertion therefore reports -5.6 instead.
    policy_observation = saved_vec_normalize.normalize(load_call.value.vec_env.normalize(raw_observation))
    assert policy_observation == pytest.approx(2.0)
    assert create_calls == [False]
    assert load_call.value.path == "vec_normalize_1_steps.pkl"
