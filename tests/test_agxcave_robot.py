import os

import pytest

if "AGX_DIR" not in os.environ:
    pytest.skip(
        "AGX Dynamics environment is not sourced; set AGX_DIR before running AgxCaveRobot tests.",
        allow_module_level=True,
    )

from agxcave.agxrl.lerobot import agxcave_robot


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
