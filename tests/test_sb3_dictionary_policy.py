from types import SimpleNamespace
from typing import cast

import gymnasium as gym
import numpy as np
import pytest
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from agxcave.agxrl.sb3.vecenv_wrapper import Sb3VecEnvWrapper
from agxcave.cli.train_impl import _configure_observation_policy


def dictionary_space():
    return gym.spaces.Dict(
        {
            "state": gym.spaces.Box(-np.inf, np.inf, (2,), dtype=np.float32),
            "image": gym.spaces.Box(0, 1, (3, 40, 40), dtype=np.float32),
        }
    )


def test_configures_normalized_dictionary_image():
    kwargs: dict[str, object] = {"policy": "MultiInputPolicy"}
    _configure_observation_policy(kwargs, SimpleNamespace(observation_space=dictionary_space()))
    assert cast(dict[str, object], kwargs["policy_kwargs"])["normalize_images"] is False
    with pytest.raises(ValueError, match="MultiInputPolicy"):
        _configure_observation_policy({"policy": "MlpPolicy"}, SimpleNamespace(observation_space=dictionary_space()))


def test_non_image_3d_space_is_not_subject_to_image_validation():
    space = gym.spaces.Dict({"grid": gym.spaces.Box(-np.inf, np.inf, (5, 40, 40), dtype=np.float32)})
    kwargs = {"policy": "MultiInputPolicy"}
    _configure_observation_policy(kwargs, SimpleNamespace(observation_space=space))
    assert "policy_kwargs" not in kwargs


def test_vecnormalize_only_normalizes_vectors(monkeypatch):
    class Env(gym.Env):
        observation_space = dictionary_space()
        action_space = gym.spaces.Box(-1, 1, (1,), dtype=np.float32)

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            return {"state": np.ones(2, dtype=np.float32), "image": np.ones((3, 40, 40), dtype=np.float32)}, {}

    monkeypatch.setattr("agxcave.agxrl.sb3.vecenv_wrapper.SubprocVecEnv", lambda fns, start_method: DummyVecEnv(fns))
    env = cast(VecNormalize, Sb3VecEnvWrapper.create_vec_env([Env], {"normalize_obs": True, "gamma": 0.99}))
    assert env.norm_obs_keys == ["state"]
    obs = cast(dict[str, np.ndarray], env.reset())
    assert np.all(obs["image"] == 1)
    assert not np.all(obs["state"] == 1)
    env.close()


def test_single_image_policy_preprocessing_and_vecnormalize(monkeypatch):
    class Env(gym.Env):
        observation_space = gym.spaces.Box(0, 1, (1, 40, 40), dtype=np.float32)
        action_space = gym.spaces.Discrete(2)

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            return np.ones((1, 40, 40), dtype=np.float32), {}

    cfg = {"policy": "CnnPolicy", "normalize_obs": True, "normalize_rewards": True, "gamma": 0.99}
    kwargs = {"policy": "CnnPolicy"}
    _configure_observation_policy(kwargs, SimpleNamespace(observation_space=Env.observation_space))
    assert kwargs["policy_kwargs"] == {"normalize_images": False}
    with pytest.raises(ValueError, match="normalize_images"):
        _configure_observation_policy(
            {"policy": "CnnPolicy", "policy_kwargs": {"normalize_images": True}},
            SimpleNamespace(observation_space=Env.observation_space),
        )
    monkeypatch.setattr("agxcave.agxrl.sb3.vecenv_wrapper.SubprocVecEnv", lambda fns, start_method: DummyVecEnv(fns))
    env = cast(VecNormalize, Sb3VecEnvWrapper.create_vec_env([Env], cfg))
    assert not env.norm_obs and env.norm_reward
    assert np.all(env.reset() == 1)
    env.close()
