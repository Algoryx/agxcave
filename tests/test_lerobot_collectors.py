from typing import cast

import gymnasium as gym
import numpy as np
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from agxcave.agxrl.lerobot.collectors import LeRobotCollector

FEATURES = {
    "observation.state": {
        "dtype": "float32",
        "shape": (2,),
        "names": ["position", "last_action"],
    },
    "action": {
        "dtype": "float32",
        "shape": (1,),
        "names": ["target_action"],
    },
}


class FakeDataset:
    def __init__(self):
        self.frames = []

    def add_frame(self, frame):
        self.frames.append(frame)

    def save_episode(self):
        return None

    def finalize(self):
        return None


class FakeActionManager:
    action = torch.zeros(1)


class FakeEnv:
    def __init__(self):
        self.unwrapped = self
        self.action_manager = FakeActionManager()
        self.teleoperation_manager = None
        self.observation_manager = None
        self._obs = {"state": torch.tensor([[10.0, 0.0]])}
        self._steps = 0

    def reset(self):
        return self._obs, {}

    def step(self, action):
        self._steps += 1
        action_value = float(np.asarray(action).reshape(-1)[0])
        self.action_manager.action = torch.tensor([action_value])
        self._obs = {"state": torch.tensor([[20.0, action_value]])}
        return self._obs, 0.0, True, False, {}

    @property
    def action_space(self):
        raise AssertionError("policy-controlled test should not sample random actions")


def test_collect_episode_records_observation_before_action_step():
    env = FakeEnv()
    dataset = FakeDataset()
    collector = LeRobotCollector(
        cast(gym.Env, env),
        cast(LeRobotDataset, dataset),
        FEATURES,
        task_name="lift cube",
        control="policy",
        policy=lambda obs: np.array([3.0], dtype=np.float32),
    )

    steps = collector.collect_episode()

    assert steps == 1
    assert len(dataset.frames) == 1
    frame = dataset.frames[0]
    np.testing.assert_array_equal(frame["observation.state"], np.array([10.0, 0.0], dtype=np.float32))
    np.testing.assert_array_equal(frame["action"], np.array([3.0], dtype=np.float32))
