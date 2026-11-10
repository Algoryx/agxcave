from types import SimpleNamespace
from typing import cast

import gymnasium as gym
import numpy as np
import pytest
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from agxcave.agxenvs.managers.observation_manager import ObservationManager
from agxcave.agxrl.lerobot.policy_control_utils import _PolicyObsWrapper, load_sb3_policy_model


def test_collection_loads_channel_last_image_policy(tmp_path):
    class ImageEnv(gym.Env):
        observation_space = gym.spaces.Box(0, 255, (40, 40, 3), dtype=np.uint8)
        action_space = gym.spaces.Discrete(2)

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            return np.zeros((40, 40, 3), dtype=np.uint8), {}

        def step(self, action):
            return self.reset()[0], 0.0, False, False, {}

    vec = DummyVecEnv([ImageEnv])
    PPO("CnnPolicy", vec, n_steps=2, batch_size=2, device="cpu").save(tmp_path / "final_model")
    manager = cast(ObservationManager, SimpleNamespace(space=gym.spaces.Dict({"policy": ImageEnv.observation_space})))
    wrapper = _PolicyObsWrapper(ImageEnv(), manager, policy="CnnPolicy")
    model, _ = load_sb3_policy_model(str(tmp_path), None, "cpu", wrapper, {})
    model.predict(np.zeros((40, 40, 3), dtype=np.uint8))
    vec.close()


def test_collection_loads_channel_last_dictionary_image_policy(tmp_path):
    class DictEnv(gym.Env):
        observation_space = gym.spaces.Dict(
            {
                "image": gym.spaces.Box(0, 255, (40, 40, 3), dtype=np.uint8),
                "vector": gym.spaces.Box(-1, 1, (2,), dtype=np.float32),
            }
        )
        action_space = gym.spaces.Discrete(2)

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            return {"image": np.zeros((40, 40, 3), dtype=np.uint8), "vector": np.zeros(2, dtype=np.float32)}, {}

        def step(self, action):
            return self.reset()[0], 0.0, False, False, {}

    manager = cast(ObservationManager, SimpleNamespace(space=gym.spaces.Dict({"policy": DictEnv.observation_space})))
    wrapper = _PolicyObsWrapper(DictEnv(), manager, policy="MultiInputPolicy")
    wrapped_vec = DummyVecEnv([lambda: wrapper])
    PPO("MultiInputPolicy", wrapped_vec, n_steps=2, batch_size=2, device="cpu").save(tmp_path / "final_model")
    model, _ = load_sb3_policy_model(str(tmp_path), None, "cpu", wrapper, {})
    obs = cast(dict[str, np.ndarray], wrapper.observation({"policy": DictEnv().reset()[0]}))
    action, _ = model.predict(obs)
    assert wrapper.action_space.contains(action.item())

    assert isinstance(wrapper.observation_space, gym.spaces.Dict)
    wrapper.observation_space.spaces["policy__vector"] = gym.spaces.Box(-1, 1, (3,), dtype=np.float32)
    with pytest.raises(ValueError, match="observation space does not match"):
        load_sb3_policy_model(str(tmp_path), None, "cpu", wrapper, {})
    wrapped_vec.close()
