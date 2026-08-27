import os
from types import SimpleNamespace

import numpy as np
import pytest

if "AGX_DIR" not in os.environ:
    pytest.skip(
        "AGX Dynamics environment is not sourced; set AGX_DIR before running AgxCaveRobot tests.",
        allow_module_level=True,
    )

from agxcave.agxrl.lerobot import agxcave_robot, convert_spaces


class FakeLeRobotDatasetMetadata:
    def __init__(self, repo_id, root):
        self.repo_id = repo_id
        self.root = root
        self.features = {
            "observation.images.first_person_view": {
                "dtype": "image",
                "shape": (3, 96, 96),
                "names": ["channels", "height", "width"],
            },
            "observation.images.over_the_shoulder_view": {
                "dtype": "image",
                "shape": (3, 96, 96),
                "names": ["channels", "height", "width"],
            },
            "observation.state": {
                "dtype": "float32",
                "shape": (2,),
                "names": ["joint_0", "joint_1"],
            },
            "action": {
                "dtype": "float32",
                "shape": (2,),
                "names": ["x", "y"],
            },
        }


def test_agxcave_robot_filters_input_and_output_features(monkeypatch):
    monkeypatch.setattr(agxcave_robot, "LeRobotDatasetMetadata", FakeLeRobotDatasetMetadata)

    robot = agxcave_robot.AgxCaveRobot(
        agxcave_robot.AgxCaveRobotConfig(
            id="agx_test",
            task="agxcave/test",
            dataset_id="agx/test",
            input_features=["observation.images.first_person_view", "observation.state"],
            output_features=["action"],
        )
    )

    assert set(robot.features) == {
        "observation.images.first_person_view",
        "observation.state",
        "action",
    }
    assert robot.action_names == ["x", "y"]


def test_agxcave_robot_observation_features_exclude_action_names(monkeypatch):
    monkeypatch.setattr(agxcave_robot, "LeRobotDatasetMetadata", FakeLeRobotDatasetMetadata)

    robot = agxcave_robot.AgxCaveRobot(
        agxcave_robot.AgxCaveRobotConfig(
            id="agx_test",
            task="agxcave/test",
            dataset_id="agx/test",
            input_features=["observation.state"],
            output_features=["action"],
        )
    )

    assert robot.observation_features == {"joint_0": float, "joint_1": float}
    assert robot.action_features == {"x": float, "y": float}


def test_agxcave_robot_config_defaults_to_arm_action_term():
    cfg = agxcave_robot.AgxCaveRobotConfig(
        id="agx_test",
        task="agxcave/test",
        dataset_id="agx/test",
    )

    assert cfg.action_term_to_convert == "arm_action"


def test_convert_spaces_inverts_scalar_action_transform():
    result = convert_spaces._invert_new_action_term_transform([1.0, 2.0], scale=0.5, offset=1.0)

    np.testing.assert_allclose(result, [0.0, 2.0])


def test_convert_spaces_inverts_per_dimension_action_transform():
    scale = np.array([0.5, 2.0], dtype=np.float32)
    offset = np.array([1.0, -2.0], dtype=np.float32)

    result = convert_spaces._invert_new_action_term_transform([2.0, 4.0], scale=scale, offset=offset)

    np.testing.assert_allclose(result, [2.0, 3.0])


def test_send_action_exposes_episode_end_without_resetting_environment():
    terminal_observation = {"state": np.array([1.0], dtype=np.float32)}

    class FakeEnv:
        def __init__(self):
            self.reset_calls = 0

        def step(self, action):
            np.testing.assert_allclose(action, [0.25])
            return terminal_observation, 2.0, True, False, {"terminal": True}

        def reset(self, *, seed=None):
            self.reset_calls += 1
            return {"state": np.array([0.0], dtype=np.float32)}, {}

    env = FakeEnv()
    robot = object.__new__(agxcave_robot.AgxCaveRobot)
    robot._is_connected = True
    robot._env = env
    robot._episode_index = 0
    robot.action_names = ["action"]
    robot.config = SimpleNamespace(seed=10)

    robot.send_action({"action": 0.25})

    assert env.reset_calls == 0
    assert robot.episode_index == 1
    assert robot.obs is terminal_observation
    assert robot.info == {"terminal": True}
    assert robot.last_reward == 2.0
    assert robot.last_terminated is True
    assert robot.last_truncated is False
